"""Self-supervised pretraining of PrimeNet, as in the authors' code
(https://github.com/ranakroychowdhury/PrimeNet: collator.py, pretrain.py with the settings of pretrain.sh).

Every input window is split into two complementary views by sampling density (time-sensitive
contrastive learning, TimeCL), three short time segments per taxon are hidden in each view
(time-sensitive data reconstruction, TimeReco), and TimeBERTForPretrainingV2 is trained on the sum of
the contrastive and the reconstruction loss. The TimeBERT weights of the epoch with the best
contrastive accuracy on the validation windows are handed to the forecasting model, whose head starts
from scratch; exp_main then fine-tunes the whole model on the benchmark loss. Only input rows are used.

The authors sample with Python loops over windows and variables; here the same sampling runs on
tensors for all windows and taxa at once.
"""
import copy

import torch

from layers.PrimeNet.models import TimeBERTForPretrainingV2
from utils.globals import accelerator, logger

LEN_BOUND = (0.3, 0.7)       # CLDataCollator.len_sampling_bound
DENSE_BOUND = (0.4, 0.6)     # CLDataCollator.dense_sampling_bound
SEGMENT_NUM = 3              # --segment_num
MASK_RATIO = 0.05            # --mask_ratio_per_seg
PATIENCE = 20                # --patience; pretrain.py stops once it is exceeded


def _uniform(bound, n, device):
    return bound[0] + (bound[1] - bound[0]) * torch.rand(n, device=device, dtype=torch.float64)


def _rank(key):
    """Rank of every entry of key (B, T) within its row."""
    order = torch.argsort(key, dim=1, stable=True)
    position = torch.arange(key.shape[1], device=key.device).expand_as(order)
    return torch.empty_like(order).scatter_(1, order, position)


def _pack(row, *tensors):
    """Move the selected rows of every window to the front, in time order; zeros behind them."""
    order = torch.argsort((~row).long(), dim=1, stable=True)
    kept = torch.gather(row, 1, order)
    out = []
    for z in tensors:
        index, keep = (order, kept) if z.ndim == 2 else (order.unsqueeze(-1).expand_as(z), kept.unsqueeze(-1))
        out.append(torch.gather(z, 1, index) * keep)
    return out


def split_by_density(t, row):
    """CLDataCollator._time_sensitive_cl. t (B, T): times, row (B, T): observed rows, at the front and
    in time order, at least two per window. Returns the rows of the first view (the second has the rest)."""
    B, T = t.shape
    n = row.sum(dim=1)                                                    # (B,)
    position = torch.arange(T, device=t.device).expand(B, T)
    previous = torch.gather(t, 1, (position - 1).clamp(min=0))
    following = torch.gather(t, 1, torch.minimum(position + 1, (n - 1).unsqueeze(1)))
    inner = (position > 0) & (position < (n - 1).unsqueeze(1))
    interval = torch.where(inner, ((t - previous) + (following - t)) / 2, following - previous)
    rank = _rank(torch.where(row, interval, torch.full_like(interval, float("inf"))))
    half = (n // 2).unsqueeze(1)
    dense, sparse = rank < half, (rank >= half) & (rank < n.unsqueeze(1))
    length = (_uniform(LEN_BOUND, B, t.device) * n).long().clamp(min=1)
    n_dense = (_uniform(DENSE_BOUND, B, t.device) * length).long().clamp(min=1)
    n_sparse = length - n_dense
    u = torch.rand(B, T, device=t.device)
    pick_dense = dense & (_rank(u + 2.0 * (~dense)) < n_dense.unsqueeze(1))
    pick_sparse = sparse & (_rank(u + 2.0 * (~sparse)) < n_sparse.unsqueeze(1))
    return pick_dense | pick_sparse


def hide_segments(mask, t):
    """CLDataCollator._seg_masking and _time_sensitive_sampling. mask (N, T, D): observed values of a
    view, t (N, T). For every taxon, SEGMENT_NUM segments that each last MASK_RATIO of the taxon's
    observed time span are hidden. Returns (mask without the hidden values, hidden values)."""
    observed = mask.transpose(1, 2) > 0                                    # (N, D, T)
    t = t.unsqueeze(1).expand_as(observed)
    inf = torch.full_like(t, float("inf"))
    start = torch.where(observed, t, inf).amin(dim=-1, keepdim=True)
    end = torch.where(observed, t, -inf).amax(dim=-1, keepdim=True)
    span = torch.where(observed.any(dim=-1, keepdim=True), (end - start) * MASK_RATIO, torch.zeros_like(end))
    available = observed & (t < end - span)
    hidden = torch.zeros_like(observed)
    alive = available.any(dim=-1, keepdim=True)
    for _ in range(SEGMENT_NUM):
        u = torch.where(available, torch.rand(t.shape, device=t.device), torch.full_like(t, -1.0))
        chosen = u.argmax(dim=-1, keepdim=True)                            # uniform over the available times
        t0 = torch.gather(t, -1, chosen)
        is_chosen = torch.zeros_like(observed).scatter_(-1, chosen, True)
        segment = observed & (is_chosen | ((t > t0) & (t <= t0 + span)))
        hidden |= segment & alive
        available &= ~(segment | ((t < t0) & (t > t0 - span)))
        # authors: `return []`, i.e. nothing is hidden for a taxon that runs out of start times,
        # checked after every segment including the last one
        alive = alive & available.any(dim=-1, keepdim=True)
    hidden = (hidden & alive).transpose(1, 2).to(mask.dtype)
    return mask * (1 - hidden), hidden


def two_views(x, t, mask):
    """CLDataCollator.__call__ for pretrain_tasks = full2. x, mask (B, T, D), t (B, T), unobserved rows 0.
    Returns the inputs of TimeBERTForPretrainingV2: (B', 2, T, 3D) and (B', 2, T)."""
    row = mask.sum(dim=-1) > 0
    keep = row.sum(dim=1) >= 2                                             # TimeDataset: at least two time points
    x, t, mask, row = x[keep], t[keep], mask[keep], row[keep]
    if x.shape[0] == 0:
        return None, None
    n = row.sum(dim=1, keepdim=True)
    x, t, mask = _pack(row, x, t, mask)
    row = torch.arange(row.shape[1], device=row.device).unsqueeze(0) < n
    first = split_by_density(t, row)
    xs, ts = [], []
    for view in (first, row & ~first):
        v, s, m = _pack(view, x, t, mask)
        m, hidden = hide_segments(m, s)
        xs.append(torch.cat([v, m, hidden], dim=-1))
        ts.append(s)
    return torch.stack(xs, dim=1), torch.stack(ts, dim=1)


def pretrain(exp, model, train_loader, vali_loader):
    net = accelerator.unwrap_model(model)
    network = TimeBERTForPretrainingV2(net.config).to(exp.device)
    optimizer = torch.optim.Adam(network.parameters(), lr=exp.configs.learning_rate)
    use_revin = exp.configs.revin and exp.configs.task_name != "classification"

    def forward(batch):
        batch = {k: v.to(exp.device) for k, v in batch.items()}
        batch = exp._revin_norm_batch(batch) if use_revin else batch
        x, t = two_views(batch["x"], batch["x_mark"][:, :, 0], batch["x_mask"])
        return None if x is None else network(x, t)

    best_accuracy, best_state, best_epoch, waiting = 0.0, None, 0, 0
    for epoch in range(exp.configs.train_epochs):
        network.train()
        contrastive, reconstruction = [], []
        for batch in train_loader:
            out = forward(batch)
            if out is None:
                continue
            optimizer.zero_grad()
            out["loss"].backward()
            optimizer.step()
            contrastive.append(out["cl_loss"].item())
            reconstruction.append(out["mse_loss"].item())
        network.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in vali_loader:
                out = forward(batch)
                if out is not None:
                    correct, total = correct + out["correct_num"], total + out["total_num"]
        accuracy = correct / max(total, 1)
        logger.debug(f"PrimeNet pretraining epoch {epoch}: contrastive loss {sum(contrastive) / max(len(contrastive), 1):.3f}, "
                     f"reconstruction loss {sum(reconstruction) / max(len(reconstruction), 1):.3f}, validation accuracy {accuracy:.3f}")
        if accuracy > best_accuracy:        # strict, as in the authors' pretrain.py
            best_accuracy, best_state, best_epoch, waiting = accuracy, copy.deepcopy(network.bert.state_dict()), epoch, 0
        else:
            waiting += 1
            if waiting > PATIENCE:
                break
    net.model.bert.load_state_dict(best_state if best_state is not None else network.bert.state_dict())
    logger.info(f"PrimeNet pretraining done after {epoch + 1} epochs; weights of epoch {best_epoch + 1} "
                f"(validation contrastive accuracy {best_accuracy:.3f}) go into the forecasting model")
