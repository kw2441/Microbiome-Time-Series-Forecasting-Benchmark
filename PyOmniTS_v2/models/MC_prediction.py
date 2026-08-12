# PyTorch port of the graph-based dilated TCN from MC-prediction/main.py.
#
# Key mapping from the original find_best_graph / create_graph_model:
#
#   mc_cluster_mode=None + individual=False (default):
#       Single model over all enc_in features jointly.
#       Graph matrix (loaded from mc_graph_matrix_path) encodes inter-feature
#       relationships learned via GraphicalLasso.
#
#   mc_cluster_mode=None + individual=True:
#       Mirrors the original per-cluster training where each cluster had exactly
#       one feature and a 1×1 identity graph.  Achieved by reshaping x to
#       (B*V, T, 1) so the shared-weight model processes every feature
#       independently, then unfolding back to (B, pred_len, V).
#       Graph = identity(1), i.e. no cross-feature coupling.
#
#   mc_cluster_mode='abund':
#       Replicates the original 'abund' clustering (the mode used to produce
#       MC-prediction/results_test/figures/graph_abund_cluster_*.png).
#       Groups enc_in features into n_per_group-feature clusters by sequential
#       abundance rank (features already sorted by abundance in abundances.csv).
#       Each cluster gets its own independent _ClusterTCN sub-model with a
#       fully-connected within-cluster adjacency.  Outputs are concatenated
#       back to (B, pred_len, V) in the original feature order.
#
# Changes from the original:
#   - Framework: TensorFlow/Keras → PyTorch
#   - Loss: BrayCurtis, same as original (set --loss BrayCurtisLoss; the masked
#       PyTorch port in loss_fns/BrayCurtisLoss.py is algebraically equivalent to
#       MC-prediction/bray_curtis.py for non-negative inputs).
#   - Per-cluster loop removed; individual mode replaces it inside the model
#   - abund mode: nn.ModuleList of _ClusterTCN replaces per-cluster training loop
#   - Causal padding: TF built-in → manual F.pad left-pad before each conv
#   - Inverse transform: handled by MC_Microbiome dataset (CLR or raw),
#       not inside the model.  Use compute_graph_matrix() offline to prepare
#       the adjacency matrix for joint mode.
#
# Irregular prediction timepoints (mc_use_y_mark=1):
#   When enabled, end_conv2 (fixed pred_len output channels) is replaced by a
#   learnable time-embedding decoder that accepts y_mark as query timestamps,
#   following the same encoder→TE→MLP decoder pattern as APN (AAAI 2026).
#   The TCN encoder is unchanged; only the output head differs.

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from layers.RevIN.RevIN import MaskedRevIN, MaskedDivMean
from utils.ExpConfigs import ExpConfigs
from utils.globals import logger


# ---------------------------------------------------------------------------
# Graph / channel-projection building blocks
# ---------------------------------------------------------------------------

class nconv(nn.Module):
    """Graph convolution via einsum.
    x: (B, C, V, T)  |  A: (V, V)  →  (B, C, V, T)"""
    def forward(self, x: Tensor, A: Tensor) -> Tensor:
        return torch.einsum('bcvt,vw->bcwt', x, A)


class linear(nn.Module):
    """1×1 Conv2d channel-projection (channels-first layout)."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


class gcn(nn.Module):
    """Multi-hop graph conv block.
    Concatenates [x, A·x, A²·x] along channels → 1×1 proj + dropout.
    order=1  →  c_in_mlp = (1+1)*c_in = 2*c_in  (matches original TF gcn order=1).
    order=2  →  c_in_mlp = (2+1)*c_in = 3*c_in."""
    def __init__(self, c_in: int, c_out: int, dropout: float, order: int = 1):
        super().__init__()
        self.mlp     = linear((order + 1) * c_in, c_out)
        self.dropout = nn.Dropout(p=dropout)
        self.order   = order
        self._nconv  = nconv()

    def forward(self, x: Tensor, A: Tensor) -> Tensor:
        out = [x]
        ax  = x
        for _ in range(self.order):
            ax = self._nconv(ax, A)
            out.append(ax)
        return self.dropout(self.mlp(torch.cat(out, dim=1)))


# ---------------------------------------------------------------------------
# Independent TCN sub-model for one abundance cluster (abund mode)
# ---------------------------------------------------------------------------

class _ClusterTCN(nn.Module):
    """Full dilated TCN for a single abundance cluster of n_features features.

    Used by Model when mc_cluster_mode='abund'.  Each cluster gets its own
    independent weight set, replicating the original per-cluster training loop
    in MC-prediction/main.py::find_best_graph().

    Adjacency: fully-connected within-cluster (ones matrix), approximating the
    per-cluster GraphicalLasso graphs computed in the original.

    When mc_use_y_mark=True the fixed end_conv2 output head is replaced by a
    learnable TE + MLP decoder that queries arbitrary future timestamps from
    y_mark, following APN's encoder→TE→MLP pattern.
    """

    def __init__(
        self,
        n_features       : int,
        in_ch            : int,
        rc               : int,
        skip_ch          : int,
        kernel_size      : int,
        n_blocks         : int,
        n_layers         : int,
        dropout          : float,
        gcn_order        : int,
        receptive_field  : int,
        pred_len         : int,
        mc_use_timestamps: bool,
        mc_use_y_mark    : bool = False,
        te_dim           : int  = 16,
        adj_matrix       : np.ndarray | None = None,
    ):
        super().__init__()
        self.mc_use_timestamps = mc_use_timestamps
        self.mc_use_y_mark     = mc_use_y_mark
        self.te_dim            = te_dim
        self.receptive_field   = receptive_field
        self.n_blocks          = n_blocks
        self.n_layers          = n_layers
        self.kernel_size       = kernel_size

        # Within-cluster adjacency: use pre-computed GraphicalLasso matrix if provided
        # (matches MC-prediction/main.py find_best_graph lines 199–217), else fall back
        # to fully-connected (ones) for backwards compatibility.
        if adj_matrix is not None:
            self.register_buffer('A', torch.tensor(adj_matrix, dtype=torch.float32))
        else:
            self.register_buffer('A', torch.ones(n_features, n_features, dtype=torch.float32))

        self.start_conv   = linear(in_ch, rc)
        self.filter_convs = nn.ModuleList()
        self.gate_convs   = nn.ModuleList()
        self.skip_convs   = nn.ModuleList()
        self.gcn_blocks   = nn.ModuleList()
        self.bn           = nn.ModuleList()

        for _ in range(n_blocks):
            dil = 1
            for _ in range(n_layers):
                self.filter_convs.append(
                    nn.Conv2d(rc, rc, (1, kernel_size), dilation=(1, dil), bias=True))
                self.gate_convs.append(
                    nn.Conv2d(rc, rc, (1, kernel_size), dilation=(1, dil), bias=True))
                self.skip_convs.append(linear(rc, skip_ch))
                self.gcn_blocks.append(gcn(rc, rc, dropout, order=gcn_order))
                self.bn.append(nn.BatchNorm2d(rc))
                dil *= 2

        self.end_conv1 = linear(skip_ch, skip_ch)

        if mc_use_y_mark:
            # Learnable time embedding + MLP decoder (same pattern as APN).
            # Replaces the fixed end_conv2 (pred_len output channels).
            self.te_scale    = nn.Linear(1, 1)
            self.te_periodic = nn.Linear(1, te_dim - 1)
            self.decoder_mlp = nn.Sequential(
                nn.Linear(skip_ch + te_dim, skip_ch * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(skip_ch * 2, 1),
            )
        else:
            self.end_conv2 = linear(skip_ch, pred_len)

    def _learnable_te(self, t: Tensor) -> Tensor:
        """Learnable time embedding matching APN/tPatchGNN LearnableTE."""
        return torch.cat([self.te_scale(t), torch.sin(self.te_periodic(t))], dim=-1)

    def forward(self, x: Tensor, x_mark: Tensor | None, y_mark: Tensor | None = None) -> Tensor:
        """x: (B, T, V_cluster) → (B, L_pred, V_cluster)"""
        B, T, V = x.shape

        inp = x.permute(0, 2, 1).unsqueeze(1)           # (B, 1, V, T)
        if self.mc_use_timestamps and x_mark is not None:
            t = x_mark[:, :, 0].unsqueeze(1).unsqueeze(2).expand(-1, 1, V, -1)
            inp = torch.cat([inp, t], dim=1)             # (B, 2, V, T)

        # NOTE: no initial receptive-field padding here.
        # With per-layer causal left-padding (F.pad before each dilated conv), T is
        # preserved through all layers, so out[..., -1:] selects the last time step
        # which has the widest receptive field — equivalent to the TF reduce_mean over
        # the single remaining position after valid convolutions shrink T to 1.

        xc   = self.start_conv(inp)
        skip : Tensor | None = None
        idx  = 0
        for _ in range(self.n_blocks):
            dil = 1
            for _ in range(self.n_layers):
                residual = xc
                pad_len  = (self.kernel_size - 1) * dil
                x_pad    = F.pad(xc, (pad_len, 0))

                f = torch.tanh(self.filter_convs[idx](x_pad))
                g = torch.sigmoid(self.gate_convs[idx](x_pad))
                h = f * g

                s    = self.skip_convs[idx](h)
                skip = s if skip is None else (skip[:, :, :, -s.size(-1):] + s)

                h  = self.gcn_blocks[idx](h, self.A)
                xc = h + residual[:, :, :, -h.size(-1):]
                xc = self.bn[idx](xc)

                dil *= 2
                idx += 1

        out = F.relu(skip)
        out = out.mean(dim=-1, keepdim=True)              # (B, skip_ch, V, 1)  ≡ TF reduce_mean(axis=-2)
        out = F.relu(self.end_conv1(out))                 # (B, skip_ch, V, 1)

        if self.mc_use_y_mark and y_mark is not None:
            # ctx: (B, V, skip_ch)
            ctx    = out.squeeze(-1).permute(0, 2, 1)
            t_q    = y_mark[:, :, [0]]                   # (B, L_pred, 1)
            L_pred = t_q.shape[1]
            te_q   = self._learnable_te(t_q)             # (B, L_pred, te_dim)
            # broadcast context over L_pred and TE over V
            ctx_exp = ctx.unsqueeze(2).expand(-1, -1, L_pred, -1)   # (B, V, L_pred, skip_ch)
            te_exp  = te_q.unsqueeze(1).expand(-1, V, -1, -1)       # (B, V, L_pred, te_dim)
            dec_in  = torch.cat([ctx_exp, te_exp], dim=-1)          # (B, V, L_pred, skip_ch+te_dim)
            out     = self.decoder_mlp(dec_in).squeeze(-1)          # (B, V, L_pred)
            out     = out.permute(0, 2, 1)                          # (B, L_pred, V)
        else:
            out = self.end_conv2(out)                               # (B, pred_len, V, 1)
            out = out.squeeze(-1)                                   # (B, pred_len, V)

        return out


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class Model(nn.Module):
    """
    Graph-based dilated TCN for multi-variate microbiome time series.

    individual=False  (joint mode):
        One model processes all enc_in features simultaneously.
        A precomputed (V×V) adjacency matrix couples features via GCN.
        Supply via --mc_graph_matrix_path  (see compute_graph_matrix()).

    individual=True  (per-feature mode, mirrors original per-cluster training):
        Each feature is processed by an independent single-feature TCN.
        Internally reshapes x from (B, T, V) → (B*V, T, 1), runs the
        shared-weight model, then reshapes back to (B, pred_len, V).
        Graph = [[1]] (identity, no cross-feature coupling).

    Relevant configs (all map to existing ExpConfigs fields):
        seq_len, pred_len, enc_in, d_model (residual_channels),
        kernel_size, e_layers (blocks), n_layers (layers/block),
        dropout, features ('M' or 'MS'), individual.

    MC-prediction specific (optional, graceful fallback):
        mc_graph_matrix_path : str | None  — path to .npy adjacency (joint mode only)
        mc_use_timestamps    : int (0/1)   — append x_mark[:,0] as 2nd input channel
        mc_use_y_mark        : int (0/1)   — use y_mark as query timestamps in decoder
        mc_gcn_order         : int         — GCN hop order (1=original [x,Ax], 2=[x,Ax,A²x]; default 1)
        mc_cluster_mode      : str | None  — 'abund' for abundance clustering; None uses individual/joint
        n_per_group          : int         — taxa per cluster when mc_cluster_mode='abund' (default 5)
        tpatchgnn_te_dim     : int         — time-embedding dimension when mc_use_y_mark=1 (default 16)
    """

    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.configs         = configs
        self.task_name       = configs.task_name
        self.seq_len         = configs.seq_len_max_irr or configs.seq_len
        self.pred_len        = configs.pred_len_max_irr or configs.pred_len
        self.enc_in          = configs.enc_in
        self.individual      = getattr(configs, 'individual', 0)
        self.mc_cluster_mode = getattr(configs, 'mc_cluster_mode', None)

        rc          = configs.d_model
        skip_ch     = rc * 4
        kernel_size = configs.kernel_size
        n_blocks    = configs.e_layers
        n_layers    = configs.n_layers
        dropout     = configs.dropout
        gcn_order   = getattr(configs, 'mc_gcn_order', 1)

        self.rc      = rc
        self.skip_ch = skip_ch
        self.n_blocks= n_blocks
        self.n_layers= n_layers

        self.mc_use_timestamps = getattr(configs, 'mc_use_timestamps', 0)
        self.mc_use_y_mark     = bool(getattr(configs, 'mc_use_y_mark', 0))
        # tpatchgnn_te_dim may not be set in MC configs; default to 16
        self.te_dim            = getattr(configs, 'tpatchgnn_te_dim', 16)
        mc_graph_path          = getattr(configs, 'mc_graph_matrix_path', None)

        in_ch = 2 if self.mc_use_timestamps else 1

        # ---- receptive field -----------------------------------------
        # Matches MC-prediction/main.py create_graph_model(): additional_scope resets
        # to kernel_size-1 at the start of each block, giving RF=13 for 2 blocks × 2
        # layers with kernel_size=3 (not 31 as would result from no-reset).
        rf = 1
        for _ in range(n_blocks):
            add_scope = kernel_size - 1   # reset per block — matches original
            for _ in range(n_layers):
                rf        += add_scope
                add_scope *= 2
        self.receptive_field = rf

        # ---- build layers per mode -----------------------------------
        if self.mc_cluster_mode == 'abund':
            # Abundance clustering: groups of n_per_group features, each with an
            # independent _ClusterTCN, replicating the original find_best_graph loop.
            n_per_group   = getattr(configs, 'n_per_group', 5)
            n_full        = self.enc_in // n_per_group
            remainder     = self.enc_in % n_per_group
            cluster_sizes = [n_per_group] * n_full
            if remainder > 0:
                cluster_sizes.append(remainder)

            self.cluster_indices: list[list[int]] = []
            start = 0
            for sz in cluster_sizes:
                self.cluster_indices.append(list(range(start, start + sz)))
                start += sz

            # Per-cluster GraphicalLasso adjacency matrices computed by MC_Microbiome
            # dataset (stored in configs.mc_cluster_adj_matrices by _compute_cluster_adjacency).
            # Matches MC-prediction/main.py find_best_graph() per-cluster Lasso graphs.
            adj_matrices = getattr(configs, 'mc_cluster_adj_matrices', None)

            self.cluster_tcns = nn.ModuleList([
                _ClusterTCN(
                    sz, in_ch, rc, skip_ch, kernel_size, n_blocks, n_layers,
                    dropout, gcn_order, rf, self.pred_len,
                    mc_use_timestamps=bool(self.mc_use_timestamps),
                    mc_use_y_mark=self.mc_use_y_mark,
                    te_dim=self.te_dim,
                    adj_matrix=adj_matrices[i] if adj_matrices is not None else None,
                )
                for i, sz in enumerate(cluster_sizes)
            ])
            mode_str = f"abund ({len(cluster_sizes)} clusters of ~{n_per_group})"

        else:
            # individual or joint mode (original behaviour)
            if self.individual:
                A = torch.ones(1, 1, dtype=torch.float32)   # 1×1 identity graph
            elif mc_graph_path is not None:
                logger.info(f"MC_prediction: loading graph from {mc_graph_path}")
                A = torch.tensor(np.load(mc_graph_path), dtype=torch.float32)
                assert A.shape == (self.enc_in, self.enc_in), (
                    f"Graph shape {A.shape} != ({self.enc_in},{self.enc_in})"
                )
            else:
                logger.info("MC_prediction: no graph path, using identity")
                A = torch.eye(self.enc_in, dtype=torch.float32)
            self.register_buffer('A', A)

            self.start_conv  = linear(in_ch, rc)
            self.filter_convs= nn.ModuleList()
            self.gate_convs  = nn.ModuleList()
            self.skip_convs  = nn.ModuleList()
            self.gcn_blocks  = nn.ModuleList()
            self.bn          = nn.ModuleList()

            for _ in range(n_blocks):
                dil = 1
                for _ in range(n_layers):
                    self.filter_convs.append(
                        nn.Conv2d(rc, rc, (1, kernel_size), dilation=(1, dil), bias=True))
                    self.gate_convs.append(
                        nn.Conv2d(rc, rc, (1, kernel_size), dilation=(1, dil), bias=True))
                    self.skip_convs.append(linear(rc, skip_ch))
                    self.gcn_blocks.append(gcn(rc, rc, dropout, order=gcn_order))
                    self.bn.append(nn.BatchNorm2d(rc))
                    dil *= 2

            self.end_conv1 = linear(skip_ch, skip_ch)

            if self.mc_use_y_mark:
                # Learnable time embedding + MLP decoder.
                # Replaces the fixed end_conv2 (pred_len output channels).
                self.te_scale    = nn.Linear(1, 1)
                self.te_periodic = nn.Linear(1, self.te_dim - 1)
                self.decoder_mlp = nn.Sequential(
                    nn.Linear(skip_ch + self.te_dim, skip_ch * 2),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=dropout),
                    nn.Linear(skip_ch * 2, 1),
                )
            else:
                self.end_conv2 = linear(skip_ch, self.pred_len)

            mode_str = "individual (per-feature)" if self.individual else f"joint (enc_in={self.enc_in})"

        self.use_norm   = bool(configs.use_norm)
        self.norm_layer = MaskedRevIN(num_features=self.enc_in)
        self.divmean_layer = MaskedDivMean(num_features=self.norm_layer.num_features)
        self.use_divmean = bool(getattr(configs, 'use_divmean', 0))

        y_mark_str = "TE+MLP decoder" if self.mc_use_y_mark else f"fixed pred_len={self.pred_len}"
        logger.info(
            f"MC_prediction [{mode_str}]: d_model={rc}, blocks={n_blocks}, layers={n_layers}, "
            f"kernel={kernel_size}, receptive_field={self.receptive_field}, "
            f"gcn_order={gcn_order}, in_ch={in_ch}, output={y_mark_str}"
        )

    # ------------------------------------------------------------------
    def _learnable_te(self, t: Tensor) -> Tensor:
        """Learnable time embedding matching APN/tPatchGNN LearnableTE."""
        return torch.cat([self.te_scale(t), torch.sin(self.te_periodic(t))], dim=-1)

    # ------------------------------------------------------------------
    def forward(
        self,
        x       : Tensor,
        y       : Tensor         = None,
        x_mask  : Tensor | None  = None,
        y_mask  : Tensor         = None,
        x_mark  : Tensor | None  = None,
        y_mark  : Tensor | None  = None,
        exp_stage: str           = None,
        **kwargs,
    ) -> dict[str, Tensor]:

        B, T, V = x.shape

        # guard defaults (DLinear pattern)
        if y is None:
            y = torch.ones(B, self.pred_len, V, dtype=x.dtype, device=x.device)
        if y_mask is None:
            y_mask = torch.ones_like(y)

        if self.task_name not in ('long_term_forecast', 'short_term_forecast'):
            raise NotImplementedError(
                f"MC_prediction supports forecasting tasks only, got {self.task_name}"
            )

        if self.use_norm:
            x = self.norm_layer(x, "norm", x_mask)
        if self.use_divmean:
            x = self.divmean_layer(x, "norm", x_mask)

        if self.mc_cluster_mode == 'abund':
            pred = self._forecast_abund(x, x_mark, y_mark)   # (B, L_pred, V)
        elif self.individual:
            # reshape (B, T, V) → (B*V, T, 1), run model, reshape back
            x_in = x.permute(0, 2, 1).reshape(B * V, T, 1)
            if x_mark is not None:
                xm_in = x_mark[:, :, :1].unsqueeze(1).expand(-1, V, -1, -1).reshape(B * V, T, 1)
            else:
                xm_in = None
            # expand y_mark to match the (B*V) virtual batch
            if y_mark is not None:
                L_pred = y_mark.shape[1]
                ym_in = y_mark.unsqueeze(1).expand(-1, V, -1, -1).reshape(B * V, L_pred, y_mark.shape[2])
            else:
                ym_in = None
            pred = self._forecast(x_in, xm_in, ym_in)        # (B*V, L_pred, 1)
            actual_L = pred.shape[1]
            pred = pred.reshape(B, V, actual_L).permute(0, 2, 1)  # (B, L_pred, V)
        else:
            pred = self._forecast(x, x_mark, y_mark)          # (B, L_pred, V)

        if self.use_norm:
            pred = self.norm_layer(pred, "denorm")

        f_dim    = -1 if self.configs.features == 'MS' else 0
        PRED_LEN = y.shape[1]
        _ret = {
            "pred": pred[:, :PRED_LEN, f_dim:],
            "true": y[:, :, f_dim:],
            "mask": y_mask[:, :, f_dim:],
        }
        if self.use_divmean:
            _ret["pred"] = _ret["pred"] * self.divmean_layer.mean[:, :, f_dim:]
        return _ret

    # ------------------------------------------------------------------
    def _forecast(self, x: Tensor, x_mark: Tensor | None, y_mark: Tensor | None = None) -> Tensor:
        """Core graph-TCN pass. Returns (B, L_pred, V)."""
        B, T, V = x.shape

        # build input (B, in_ch, V, T)
        inp = x.permute(0, 2, 1).unsqueeze(1)          # (B, 1, V, T)
        if self.mc_use_timestamps and x_mark is not None:
            t = x_mark[:, :, 0].unsqueeze(1).unsqueeze(2).expand(-1, 1, V, -1)
            inp = torch.cat([inp, t], dim=1)            # (B, 2, V, T)

        # No initial receptive-field pad — causal per-layer padding preserves T.
        x = self.start_conv(inp)    # (B, rc, V, T)
        skip: Tensor | None = None
        kernel_size = self.filter_convs[0].kernel_size[1]

        idx = 0
        for _ in range(self.n_blocks):
            dil = 1
            for _ in range(self.n_layers):
                residual = x
                pad_len  = (kernel_size - 1) * dil
                x_pad    = F.pad(x, (pad_len, 0))       # causal left-pad

                f = torch.tanh(self.filter_convs[idx](x_pad))
                g = torch.sigmoid(self.gate_convs[idx](x_pad))
                h = f * g                               # (B, rc, V, T)

                s = self.skip_convs[idx](h)             # (B, skip_ch, V, T)
                skip = s if skip is None else (skip[:, :, :, -s.size(-1):] + s)

                # graph conv + direct residual (no 1×1 on residual branch)
                h = self.gcn_blocks[idx](h, self.A)
                x = h + residual[:, :, :, -h.size(-1):]
                x = self.bn[idx](x)

                dil *= 2
                idx += 1

        # output head  (mirrors TF lines 164-169 of main.py)
        # TF: relu(skip) → reduce_mean(axis=-2, keepdims) → relu(conv1) → conv2 → reshape → permute
        # axis=-2 of (N,V,T,skip_ch) is T; the original averages over the surviving time axis.
        # We replicate that head exactly with a mean over the (causally-padded) time axis rather
        # than selecting only the last step, so behaviour matches the TF reduce_mean for any seq_len.
        out = F.relu(skip)                              # (B, skip_ch, V, T)
        out = out.mean(dim=-1, keepdim=True)            # (B, skip_ch, V, 1)  ≡ TF reduce_mean(axis=-2)
        out = F.relu(self.end_conv1(out))               # (B, skip_ch, V, 1)

        if self.mc_use_y_mark and y_mark is not None:
            # Decode at arbitrary query timestamps (following APN's pattern).
            # ctx: (B, V, skip_ch)
            ctx    = out.squeeze(-1).permute(0, 2, 1)
            t_q    = y_mark[:, :, [0]]                  # (B, L_pred, 1)
            L_pred = t_q.shape[1]
            te_q   = self._learnable_te(t_q)            # (B, L_pred, te_dim)
            # broadcast context over L_pred and TE over V
            ctx_exp = ctx.unsqueeze(2).expand(-1, -1, L_pred, -1)    # (B, V, L_pred, skip_ch)
            te_exp  = te_q.unsqueeze(1).expand(-1, V, -1, -1)        # (B, V, L_pred, te_dim)
            dec_in  = torch.cat([ctx_exp, te_exp], dim=-1)           # (B, V, L_pred, skip_ch+te_dim)
            out     = self.decoder_mlp(dec_in).squeeze(-1)           # (B, V, L_pred)
            out     = out.permute(0, 2, 1)                           # (B, L_pred, V)
        else:
            out = self.end_conv2(out)                   # (B, pred_len, V, 1)
            out = out.squeeze(-1)                       # (B, pred_len, V)

        return out

    # ------------------------------------------------------------------
    def _forecast_abund(self, x: Tensor, x_mark: Tensor | None, y_mark: Tensor | None = None) -> Tensor:
        """Abundance-cluster mode: run each cluster's TCN, concat results.

        Features are grouped sequentially (matching MC-prediction
        data_handler.py _make_abundance_clusters), so cluster 0 = features
        0..n_per_group-1, cluster 1 = features n_per_group..2*n_per_group-1, etc.
        """
        preds = []
        for tcn, idx in zip(self.cluster_tcns, self.cluster_indices):
            x_c    = x[:, :, idx]                    # (B, T, n_per_group)
            pred_c = tcn(x_c, x_mark, y_mark)        # (B, L_pred, n_per_group)
            preds.append(pred_c)
        return torch.cat(preds, dim=-1)              # (B, L_pred, V)


# ---------------------------------------------------------------------------
# Graph precomputation utility (for joint / individual=False mode)
# ---------------------------------------------------------------------------

def compute_graph_matrix(data: np.ndarray, sparsity: float = 0.01) -> np.ndarray:
    """Compute a normalised adjacency from GraphicalLasso precision matrix.

    Replicates the per-cluster graph computation in find_best_graph
    (MC-prediction/main.py lines ~200-217).

    Args:
        data:     (T, V) training observations.
        sparsity: GraphicalLasso alpha (default 0.01).

    Returns:
        (V, V) float32 normalised adjacency. Save with np.save().

    Example::

        from models.MC_prediction import compute_graph_matrix
        import numpy as np, pandas as pd
        train = pd.read_csv('results/data_reformatted/abundances.csv',
                            index_col=0).values
        A = compute_graph_matrix(train)
        np.save('graph.npy', A)
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.covariance import GraphicalLasso, EmpiricalCovariance

    scaler   = StandardScaler()
    data_std = np.nan_to_num(scaler.fit_transform(data), nan=0.0)

    try:
        cov = GraphicalLasso(
            alpha=sparsity, mode='cd', max_iter=500, assume_centered=True
        ).fit(data_std)
    except Exception:
        logger.warning("compute_graph_matrix: GraphicalLasso failed, using EmpiricalCovariance")
        cov = EmpiricalCovariance(store_precision=True, assume_centered=True).fit(data_std)

    # normalization from find_best_graph (lines 210-217 of main.py)
    adj   = cov.precision_
    d_add = np.diag(np.diag(adj)) * 2
    adj   = adj + d_add
    d     = np.array(adj.sum(1))
    d_inv = np.power(d, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    D_inv = np.diag(d_inv)
    return (D_inv @ adj @ D_inv).astype(np.float32)


# ---------------------------------------------------------------------------
# Prediction plotting utility
# ---------------------------------------------------------------------------

def plot_prediction_pyomnits(
    true           : np.ndarray,
    pred           : np.ndarray,
    feature_names  : list[str] | None = None,
    dates          = None,
    highlight_dates= None,
    save_filename  : str | None = None,
    fig_dir        : str = './',
):
    """Plot ground-truth vs. prediction for up to 4 features (2×2 grid).

    Adapted from MC-prediction/plotting.py::plot_prediction.
    No dependency on DataHandler or _fig_dir global.

    Args:
        true:            (T, V) ground truth.
        pred:            (T, V) predictions.
        feature_names:   V feature names (optional).
        dates:           T date labels (optional).
        highlight_dates: dates to mark with a red vertical line.
        save_filename:   if given, figure saved to fig_dir/save_filename.
        fig_dir:         output directory.
    """
    V     = true.shape[1] if true.ndim == 2 else 1
    n_plot= min(V, 4)
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(V)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes      = axes.flatten()
    T         = true.shape[0]
    step      = max(1, T // 20)
    x_ticks   = list(range(0, T, step))
    x_labels  = [str(dates[i]) if dates is not None else str(i) for i in x_ticks]

    for p in range(n_plot):
        ax = axes[p]
        ax.plot(true[:, p],            label='Truth',      color='steelblue')
        ax.plot(pred[:, p], alpha=0.8, label='Prediction', color='darkorange')
        ax.set_title(feature_names[p], fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('Abundance')
        ax.legend(fontsize=8)
        if highlight_dates is not None and dates is not None:
            for hd in highlight_dates:
                for i, d in enumerate(dates):
                    if str(d) == str(hd):
                        ax.axvline(x=i, color='red', linestyle='--', linewidth=0.8)

    for p in range(n_plot, 4):
        axes[p].set_visible(False)

    plt.tight_layout()
    if save_filename is not None:
        os.makedirs(fig_dir, exist_ok=True)
        path = os.path.join(fig_dir, save_filename)
        plt.savefig(path, dpi=100, bbox_inches='tight')
        logger.info(f"Saved plot to {path}")
    plt.close()
