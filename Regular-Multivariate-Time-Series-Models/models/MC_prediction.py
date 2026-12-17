# Time-Series-Library port of the graph-based dilated TCN from MC-prediction (main.py).
#
# Returns a (B, pred_len, V) tensor; RevIN, simplex projection and the loss are handled
# by exp_long_term_forecasting. The output head and padding follow the original
# create_graph_model. Modes: joint (default), individual=True, or mc_cluster_mode='abund',
# which groups taxa ranked by mean training abundance into clusters of n_per_group.
# The adjacency is learned by graphical lasso on the training rows only
# (--mc_graph_source train); 'all' reproduces the original's full-series fit.

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from layers.TargetTime import TargetTimeHead, target_time_enabled, require_target_time



# Graph learning (MC-prediction/main.py::find_best_graph)

GRAPH_SPARSITY = 0.01   # main.py:29 graph_sparsity


def build_graph_matrix(x: np.ndarray, alpha: float = GRAPH_SPARSITY) -> np.ndarray:
    """Learn a (V, V) adjacency from a (T, V) series as the original does (NaN rows dropped).

    Standardise -> GraphicalLasso precision -> + 2*diag -> D^-1/2 A D^-1/2.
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
    # Zero non-finite entries too (a negative row sum gives NaN).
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


# Graph / channel-projection building blocks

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
    """Multi-hop graph conv: concat [x, A x, A^2 x, ...] -> 1x1 projection + dropout."""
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


# Independent TCN for one abundance cluster (abund mode)

class _ClusterTCN(nn.Module):
    """Dilated TCN for one abundance cluster, with its own learned adjacency."""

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
        target_time      : bool = False,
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
        # --target_time 1 (layers/TargetTime.py): the 1x1 output head also takes tau.
        if target_time:
            self.tt_head = TargetTimeHead(skip_ch, pred_len)

    def forward(self, x: Tensor, x_mark: Tensor | None, tau: Tensor | None = None) -> Tensor:
        """x: (B, T, V_cluster) -> (B, pred_len, V_cluster); tau (B, pred_len) or None"""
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
        z = out
        out = self.end_conv2(z)                          # (B, pred_len, V, 1)
        if tau is not None:                              # --target_time 1: + tau_j (U_j z + v_j)
            out = self.tt_head(z.permute(0, 2, 3, 1), out.permute(0, 2, 3, 1),
                               tau[:, None, None, :]).permute(0, 3, 1, 2)
        out = out.squeeze(-1)                            # (B, pred_len, V)
        return out


# Main model (TSLib interface)

class Model(nn.Module):
    """Graph-based dilated TCN for microbiome forecasting (TSLib port).

    MC-prediction options (getattr defaults): kernel_size, n_layers, mc_gcn_order,
    mc_cluster_mode, n_per_group, mc_graph_matrix_path, mc_use_timestamps,
    mc_graph_source. The adjacency is learned from configs.mc_graph_train_data (T, V).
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

        self.target_time = target_time_enabled(configs)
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

            order = np.arange(self.enc_in)
            if graph_data is not None:
                mean_abundance = np.nanmean(np.asarray(graph_data, dtype=np.float64), axis=0)
                order = np.argsort(-mean_abundance, kind='stable')
                print('[MC_prediction] taxa ranked by mean training abundance; first cluster:',
                      dict(zip(order[:n_per_group].tolist(), mean_abundance[order[:n_per_group]].round(4).tolist())))
            else:
                print('[MC_prediction] no series supplied: clusters follow the column order')
            self.cluster_indices: list[list[int]] = []
            start = 0
            for sz in cluster_sizes:
                self.cluster_indices.append(order[start:start + sz].tolist())
                start += sz
            self.register_buffer('column_rank', torch.as_tensor(np.argsort(order), dtype=torch.long), persistent=False)

            # Per-cluster adjacency: explicit override, else learned from the cluster's columns.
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
                    target_time=self.target_time,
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
            if self.target_time:
                self.tt_head = TargetTimeHead(skip_ch, self.pred_len)


    # ------------------------------------------------------------------
    def _forecast_core(self, x: Tensor, x_mark: Tensor | None, tau: Tensor | None = None) -> Tensor:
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
        z = out
        out = self.end_conv2(z)                          # (B, pred_len, V, 1)
        if tau is not None:                              # --target_time 1: + tau_j (U_j z + v_j)
            out = self.tt_head(z.permute(0, 2, 3, 1), out.permute(0, 2, 3, 1),
                               tau[:, None, None, :]).permute(0, 3, 1, 2)
        out = out.squeeze(-1)                            # (B, pred_len, V)
        return out

    # ------------------------------------------------------------------
    def forecast(self, x_enc: Tensor, x_mark_enc: Tensor, tau: Tensor | None = None) -> Tensor:
        B, T, V = x_enc.shape

        if self.mc_cluster_mode == 'abund':
            preds = []
            for tcn, idx in zip(self.cluster_tcns, self.cluster_indices):
                preds.append(tcn(x_enc[:, :, idx], x_mark_enc, tau))
            dec_out = torch.cat(preds, dim=-1)[:, :, self.column_rank]   # (B, pred_len, V), original column order
        elif self.individual:
            x_in = x_enc.permute(0, 2, 1).reshape(B * V, T, 1)
            if self.mc_use_timestamps and x_mark_enc is not None:
                xm_in = x_mark_enc[:, :, :1].unsqueeze(1).expand(-1, V, -1, -1).reshape(B * V, T, 1)
            else:
                xm_in = None
            tau_in = tau.repeat_interleave(V, dim=0) if tau is not None else None  # rows b*V + v
            pred = self._forecast_core(x_in, xm_in, tau_in)  # (B*V, pred_len, 1)
            dec_out = pred.reshape(B, V, self.pred_len).permute(0, 2, 1)
        else:
            dec_out = self._forecast_core(x_enc, x_mark_enc, tau)

        return dec_out

    # ------------------------------------------------------------------
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, target_time=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            tau = target_time if require_target_time(self, target_time) else None
            dec_out = self.forecast(x_enc, x_mark_enc, tau)
            return dec_out[:, -self.pred_len:, :]        # (B, pred_len, V)
        return None
