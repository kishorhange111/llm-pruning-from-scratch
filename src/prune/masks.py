"""Pruning masks from a score (higher = keep). ``True`` in a mask means *pruned*.

Three shapes of sparsity:
- **per layer:** the lowest ``sparsity`` fraction of the whole matrix;
- **per output row:** the same fraction removed from every row (Wanda's comparison group);
- **N:M:** in every group of M consecutive input weights, the N lowest go. 2:4 is the
  pattern that Ampere-and-later sparse tensor cores execute at up to 2× the dense rate.
"""

from __future__ import annotations

import torch


def layer_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    k = int(score.numel() * sparsity)
    mask = torch.zeros_like(score, dtype=torch.bool)
    if k:
        idx = torch.topk(score.flatten(), k, largest=False).indices
        mask.view(-1)[idx] = True
    return mask


def row_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    k = int(score.shape[1] * sparsity)
    mask = torch.zeros_like(score, dtype=torch.bool)
    if k:
        mask.scatter_(1, torch.topk(score, k, dim=1, largest=False).indices, True)
    return mask


def nm_mask(score: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """Prune the n lowest of every m consecutive columns (input features)."""
    rows, cols = score.shape
    if cols % m:
        raise ValueError(f"{cols} input features are not a multiple of {m}")
    g = score.reshape(rows, cols // m, m)
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask.scatter_(2, torch.topk(g, n, dim=2, largest=False).indices, True)
    return mask.reshape(rows, cols)
