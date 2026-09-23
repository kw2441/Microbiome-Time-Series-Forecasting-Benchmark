# Time-Series-Library port of the graph-based dilated TCN from MC-prediction/main.py.
#
# This is the TSLib-native adaptation of the PyOmniTS MC_prediction model. The
# graph-TCN encoder is identical; the differences are dictated by the TSLib /
# regular-grid framework (see Forecasting/Irregular-Multivariate-Time-Series-Models/models/MC_prediction.py for
# the IMTS variant):
#
#   - Interface: forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None) -> Tensor
#       returns a plain (B, pred_len, V) tensor (no dict). RevIN, denorm, simplex
#       projection and masked-loss are all handled by exp_long_term_forecasting,
#       not inside the model (same contract as models/MicroProphet.py).
#   - Output head: fixed end_conv2 (pred_len channels), matching the ORIGINAL
#       MC-prediction create_graph_model exactly. The PyOmniTS irregular
#       mc_use_y_mark timestamp-query decoder is intentionally dropped: TSLib's
#       y_mark holds calendar time-features, not normalized continuous query-times,
#       and TSLib evaluation is regular-grid + NaN-mask (the original's regime).
#   - Temporal padding: the ORIGINAL scheme — the input is zero-padded ONCE at the
#       front up to the receptive field, then every dilated conv is 'valid'
#       (main.py:133-136). The time axis therefore shrinks by receptive_field-1,
#       and only positions that have seen a full receptive field survive to the
#       time-aggregation head (mean over the time axis ≡ TF reduce_mean(axis=-2)).
#       Verified: with the original Keras weights transferred in, this file
#       reproduces create_graph_model to max|diff| = 1.8e-07.
#   - Loss: select with --loss bray_curtis (utils/losses.bray_curtis_loss is
#       algebraically equivalent to MC-prediction/bray_curtis.py).
#
# Modes (configs.mc_cluster_mode / configs.individual):
#   joint (default, individual=False, no cluster mode):
#       one model over all enc_in features; (V×V) adjacency from
#       --mc_graph_matrix_path, else learned by graphical lasso (see below).
#   individual=True:
#       each feature processed independently (reshape to (B*V, T, 1)); 1×1 graph.
#   mc_cluster_mode='abund':
#       enc_in split into n_per_group-feature clusters by column order, each an
#       independent _ClusterTCN with its own learned within-cluster adjacency
#       (mirrors the original find_best_graph per-cluster training loop).
#
# Adjacency (--mc_graph_source, default 'train'):
#   The original learns the graph with GraphicalLasso(alpha=0.01) on the
#   standardized series, takes the precision matrix, adds 2*diag(diag) and
#   symmetrically normalizes it (main.py:203-217) — for EVERY cluster type,
#   'abund' included. Only a 1-feature cluster gets a ones matrix.
#   DEVIATION FROM THE ORIGINAL, deliberate: the original fits this on
#   `data.all`, i.e. the FULL series including val/test. We default to
#   'train' (training rows only) to keep the benchmark leakage-free;
#   --mc_graph_source all reproduces the original's full-series behaviour and
#   'none' restores the earlier identity/ones placeholders.

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor



# ---------------------------------------------------------------------------
# Graph learning (MC-prediction/main.py::find_best_graph, lines 203-217)
# ---------------------------------------------------------------------------

GRAPH_SPARSITY = 0.01   # main.py:29 graph_sparsity


def build_graph_matrix(x: np.ndarray, alpha: float = GRAPH_SPARSITY) -> np.ndarray:
    """Learn a (V, V) adjacency from a (T, V) series, exactly as the original does.

    Standardize -> GraphicalLasso precision (EmpiricalCovariance on failure)
    -> add 2*diag(diag) -> symmetric normalization D^-1/2 A D^-1/2.
    Rows containing NaN are dropped first (the original never sees NaN; the
    TSLib microbiome loaders can, depending on --impute).
    """
    from sklearn import preprocessing
    from sklearn.covariance import EmpiricalCovariance, GraphicalLasso

    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x).any(axis=1)]
    n_features = x.shape[1]
    if n_features == 1:
        return np.ones((1, 1), dtype=np.float32)
    if x.shape[0] < 2:
        print('[MC_prediction] too few complete rows to learn a graph; '
              'falling back to a fully-connected matrix')
        return np.ones((n_features, n_features), dtype=np.float32)

    scaler = preprocessing.StandardScaler()
    scaler.fit(x)
    graph_train_data = scaler.transform(x, copy=True)
    try:
        cov_init = GraphicalLasso(alpha=alpha, mode='cd', max_iter=500,
                                  assume_centered=True).fit(graph_train_data)
    except Exception:
        print('[MC_prediction] GraphicalLasso failed; using EmpiricalCovariance precision_')
        cov_init = EmpiricalCovariance(store_precision=True,
                                       assume_centered=True).fit(graph_train_data)

    adj_mx = cov_init.precision_
    adj_mx = adj_mx + np.diag(np.diag(adj_mx)) * 2
    d = np.array(adj_mx.sum(1))
    with np.errstate(divide='ignore', invalid='ignore'):
        d_inv = np.power(d, -0.5).flatten()
    # Original guards only isinf; a negative row sum makes np.power return NaN and
    # poisons the whole matrix, so zero those out too.
    d_inv[~np.isfinite(d_inv)] = 0.
    d_mat_inv = np.diag(d_inv)
    return d_mat_inv.dot(adj_mx).dot(d_mat_inv).astype(np.float32)


def _receptive_field(n_blocks: int, n_layers: int, kernel_size: int) -> int:
    """main.py:88/97-118 — additional_scope resets at the start of every block."""
    rf = 1
    for _ in range(n_blocks):
        additional_scope = kernel_size - 1
        for _ in range(n_layers):
            rf += additional_scope
            additional_scope *= 2
    return rf


# ---------------------------------------------------------------------------
# Graph / channel-projection building blocks
# ---------------------------------------------------------------------------

class nconv(nn.Module):
    """Graph convolution via einsum.  x: (B, C, V, T) | A: (V, V) -> (B, C, V, T)"""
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
    """Multi-hop graph conv block: concat [x, A·x, A²·x ...] -> 1×1 proj + dropout.
    order=1 -> (1+1)*c_in input channels (matches original TF gcn order=1)."""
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

    Replicates the original per-cluster training loop in
    MC-prediction/main.py::find_best_graph(). Adjacency comes from
    build_graph_matrix() on the cluster's columns; a ones matrix is used only
    as a fallback (or for a 1-feature cluster, as in the original).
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
        pred_len         : int,
        mc_use_timestamps: bool,
        adj_matrix       : np.ndarray | None = None,
    ):
        super().__init__()
        self.mc_use_timestamps = mc_use_timestamps
        self.n_blocks    = n_blocks
        self.n_layers    = n_layers
        self.kernel_size = kernel_size
        self.receptive_field = _receptive_field(n_blocks, n_layers, kernel_size)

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
        self.end_conv2 = linear(skip_ch, pred_len)

    def forward(self, x: Tensor, x_mark: Tensor | None) -> Tensor:
        """x: (B, T, V_cluster) -> (B, pred_len, V_cluster)"""
        B, T, V = x.shape

        inp = x.permute(0, 2, 1).unsqueeze(1)            # (B, 1, V, T)
        if self.mc_use_timestamps and x_mark is not None:
            t = x_mark[:, :, 0].unsqueeze(1).unsqueeze(2).expand(-1, 1, V, -1)
            inp = torch.cat([inp, t], dim=1)             # (B, 2, V, T)

        # Single front zero-pad up to the receptive field, then 'valid' convs
        if inp.shape[-1] < self.receptive_field:
            inp = F.pad(inp, (self.receptive_field - inp.shape[-1], 0))

        xc   = self.start_conv(inp)
        skip : Tensor | None = None
        idx  = 0
        for _ in range(self.n_blocks):
            dil = 1
            for _ in range(self.n_layers):
                residual = xc

                f = torch.tanh(self.filter_convs[idx](xc))
                g = torch.sigmoid(self.gate_convs[idx](xc))
                h = f * g

                s    = self.skip_convs[idx](h)
                skip = s if skip is None else (skip[:, :, :, -s.size(-1):] + s)

                h  = self.gcn_blocks[idx](h, self.A)
                xc = h + residual[:, :, :, -h.size(-1):]
                xc = self.bn[idx](xc)

                dil *= 2
                idx += 1

        out = F.relu(skip)
        out = out.mean(dim=-1, keepdim=True)             # (B, skip_ch, V, 1) ≡ TF reduce_mean(axis=-2)
        out = F.relu(self.end_conv1(out))                # (B, skip_ch, V, 1)
        out = self.end_conv2(out)                        # (B, pred_len, V, 1)
        out = out.squeeze(-1)                            # (B, pred_len, V)
        return out


# ---------------------------------------------------------------------------
# Main model (TSLib interface)
# ---------------------------------------------------------------------------

class Model(nn.Module):
    """Graph-based dilated TCN for multivariate microbiome time series (TSLib port).

    Forecasting only. Configs (all standard TSLib args unless noted):
        task_name, seq_len, pred_len, enc_in, d_model (residual channels),
        e_layers (blocks), dropout, features ('M'/'MS'), individual.
    MC-prediction specific (read via getattr with defaults; add to run.py):
        kernel_size (3), n_layers (2), mc_gcn_order (1),
        mc_cluster_mode (None | 'abund'), n_per_group (5),
        mc_graph_matrix_path (None), mc_use_timestamps (0),
        mc_graph_source ('train' | 'all' | 'none').
    Normalisation is the experiment loop's canonical RevIN (--revin); this model
    applies none of its own.

    The series used to learn the adjacency is handed over by
    exp_long_term_forecasting._build_model as configs.mc_graph_train_data,
    a (T, V) array over all enc_in features.
    """

    def __init__(self, configs):
        super().__init__()
        self.configs         = configs
        self.task_name       = configs.task_name
        self.seq_len         = configs.seq_len
        self.pred_len        = configs.pred_len
        self.enc_in          = configs.enc_in
        self.individual      = bool(getattr(configs, 'individual', False))
        self.mc_cluster_mode = getattr(configs, 'mc_cluster_mode', None)
        if self.mc_cluster_mode in ('', 'none', 'None'):
            self.mc_cluster_mode = None

        rc          = configs.d_model
        skip_ch     = rc * 4
        kernel_size = int(getattr(configs, 'kernel_size', 3))
        n_blocks    = configs.e_layers
        n_layers    = int(getattr(configs, 'n_layers', 2))
        dropout     = configs.dropout
        gcn_order   = int(getattr(configs, 'mc_gcn_order', 1))

        self.rc       = rc
        self.skip_ch  = skip_ch
        self.n_blocks = n_blocks
        self.n_layers = n_layers
        self.receptive_field = _receptive_field(n_blocks, n_layers, kernel_size)

        self.mc_use_timestamps = int(getattr(configs, 'mc_use_timestamps', 0))
        mc_graph_path          = getattr(configs, 'mc_graph_matrix_path', None)
        if mc_graph_path in ('', 'none', 'None'):
            mc_graph_path = None

        in_ch = 2 if self.mc_use_timestamps else 1

        # Series the adjacency is learned from (see module docstring).
        graph_source = getattr(configs, 'mc_graph_source', 'train')
        graph_data   = getattr(configs, 'mc_graph_train_data', None)
        if graph_source in ('', 'none', 'None') or mc_graph_path is not None:
            graph_data = None
        elif graph_data is None:
            print(f"[MC_prediction] --mc_graph_source {graph_source} but no series was "
                  f"supplied; falling back to the identity/ones placeholder")

        # ---- build layers per mode -----------------------------------
        if self.mc_cluster_mode == 'abund':
            n_per_group   = int(getattr(configs, 'n_per_group', 5))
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

            # Per-cluster adjacency, as in find_best_graph: an explicit override
            # wins, otherwise learn one per cluster from its own columns.
            adj_matrices = getattr(configs, 'mc_cluster_adj_matrices', None)
            if adj_matrices is None and graph_data is not None:
                adj_matrices = [build_graph_matrix(np.asarray(graph_data)[:, idx])
                                for idx in self.cluster_indices]

            self.cluster_tcns = nn.ModuleList([
                _ClusterTCN(
                    sz, in_ch, rc, skip_ch, kernel_size, n_blocks, n_layers,
                    dropout, gcn_order, self.pred_len,
                    mc_use_timestamps=bool(self.mc_use_timestamps),
                    adj_matrix=adj_matrices[i] if adj_matrices is not None else None,
                )
                for i, sz in enumerate(cluster_sizes)
            ])
        else:
            if self.individual:
                A = torch.ones(1, 1, dtype=torch.float32)
            elif mc_graph_path is not None:
                A = torch.tensor(np.load(mc_graph_path), dtype=torch.float32)
                assert A.shape == (self.enc_in, self.enc_in), (
                    f"Graph shape {tuple(A.shape)} != ({self.enc_in},{self.enc_in})"
                )
            elif graph_data is not None:
                A = torch.tensor(build_graph_matrix(np.asarray(graph_data)),
                                 dtype=torch.float32)
            else:
                A = torch.eye(self.enc_in, dtype=torch.float32)
            self.register_buffer('A', A)

            self.start_conv  = linear(in_ch, rc)
            self.filter_convs = nn.ModuleList()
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
            self.end_conv2 = linear(skip_ch, self.pred_len)


    # ------------------------------------------------------------------
    def _forecast_core(self, x: Tensor, x_mark: Tensor | None) -> Tensor:
        """Joint / individual graph-TCN pass. x: (B, T, V) -> (B, pred_len, V)."""
        B, T, V = x.shape

        inp = x.permute(0, 2, 1).unsqueeze(1)            # (B, 1, V, T)
        if self.mc_use_timestamps and x_mark is not None:
            t = x_mark[:, :, 0].unsqueeze(1).unsqueeze(2).expand(-1, 1, V, -1)
            inp = torch.cat([inp, t], dim=1)             # (B, 2, V, T)

        # Single front zero-pad up to the receptive field, then 'valid' convs
        if inp.shape[-1] < self.receptive_field:
            inp = F.pad(inp, (self.receptive_field - inp.shape[-1], 0))

        xc = self.start_conv(inp)
        skip: Tensor | None = None

        idx = 0
        for _ in range(self.n_blocks):
            dil = 1
            for _ in range(self.n_layers):
                residual = xc

                f = torch.tanh(self.filter_convs[idx](xc))
                g = torch.sigmoid(self.gate_convs[idx](xc))
                h = f * g

                s = self.skip_convs[idx](h)
                skip = s if skip is None else (skip[:, :, :, -s.size(-1):] + s)

                h  = self.gcn_blocks[idx](h, self.A)
                xc = h + residual[:, :, :, -h.size(-1):]
                xc = self.bn[idx](xc)

                dil *= 2
                idx += 1

        out = F.relu(skip)
        out = out.mean(dim=-1, keepdim=True)             # (B, skip_ch, V, 1) ≡ TF reduce_mean(axis=-2)
        out = F.relu(self.end_conv1(out))                # (B, skip_ch, V, 1)
        out = self.end_conv2(out)                        # (B, pred_len, V, 1)
        out = out.squeeze(-1)                            # (B, pred_len, V)
        return out

    # ------------------------------------------------------------------
    def forecast(self, x_enc: Tensor, x_mark_enc: Tensor) -> Tensor:
        B, T, V = x_enc.shape

        if self.mc_cluster_mode == 'abund':
            preds = []
            for tcn, idx in zip(self.cluster_tcns, self.cluster_indices):
                preds.append(tcn(x_enc[:, :, idx], x_mark_enc))
            dec_out = torch.cat(preds, dim=-1)           # (B, pred_len, V)
        elif self.individual:
            x_in = x_enc.permute(0, 2, 1).reshape(B * V, T, 1)
            if self.mc_use_timestamps and x_mark_enc is not None:
                xm_in = x_mark_enc[:, :, :1].unsqueeze(1).expand(-1, V, -1, -1).reshape(B * V, T, 1)
            else:
                xm_in = None
            pred = self._forecast_core(x_in, xm_in)      # (B*V, pred_len, 1)
            dec_out = pred.reshape(B, V, self.pred_len).permute(0, 2, 1)
        else:
            dec_out = self._forecast_core(x_enc, x_mark_enc)

        return dec_out

    # ------------------------------------------------------------------
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            dec_out = self.forecast(x_enc, x_mark_enc)
            return dec_out[:, -self.pred_len:, :]        # (B, pred_len, V)
        return None
