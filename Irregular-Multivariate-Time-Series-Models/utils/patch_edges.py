"""Patch edges of one input window, in that window's own rescaled time.

t-PatchGNN and TimeCHEAT cut the input window [0, T_in) into patches of equal real duration
(the sources' patch_variable_time_collate_fn). The microbiome loaders rescale each window by the span
to its last target, and the edges are rescaled by the same span.
"""
import pandas as pd
import torch


def patch_edges(seq_len_td, seq_len, patch_len, span_td):
    """Upper edges of the seq_len // patch_len patches; the last one is the end of the window."""
    n = max(int(seq_len // patch_len), 0)
    step = seq_len_td / seq_len     # one day or hour; divided first, since pandas 2 overflows beyond 106,751 days
    return torch.tensor([step * (i * patch_len) / span_td for i in range(1, n + 1)],
                        dtype=torch.float64).float()


def patch_edges_months(start_time, seq_len, patch_len, span_td):
    """The same for windows counted in calendar months (SPOT)."""
    n = max(int(seq_len // patch_len), 0)
    return torch.tensor([((start_time + pd.DateOffset(months=i * patch_len)) - start_time) / span_td
                         for i in range(1, n + 1)], dtype=torch.float64).float()


def split_rows(x_mark, edges):
    """Row slices of x (sorted by time), one per patch; the last patch takes every remaining row."""
    out, prev = [], 0
    for i in range(len(edges)):
        end = len(x_mark) if i == len(edges) - 1 else int((x_mark < edges[i]).sum())
        out.append(slice(prev, end))
        prev = end
    return out


def padding_at_last_observation(x_mark, x_mask):
    """Times (B, L) with every all-missing row set to the time of the last observed row before it."""
    observed = x_mask.sum(dim=-1) > 0
    index = torch.arange(x_mark.shape[1], device=x_mark.device).unsqueeze(0).expand(x_mark.shape[0], -1)
    last = torch.cummax(torch.where(observed, index, torch.zeros_like(index)), dim=1)[0]
    return torch.gather(x_mark, 1, last)
