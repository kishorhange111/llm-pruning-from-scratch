"""Prune a stack of transformer blocks one block at a time (as in SparseGPT and Wanda).

Block i is calibrated on the outputs of blocks 0..i−1 *after* those were pruned. Each
block therefore learns to work with the errors already made upstream. One forward pass
over the calibration set collects H for every linear layer in the block. The block's
layers are pruned, and a second pass computes the inputs for the next block.
"""

from __future__ import annotations

import torch
from torch import nn

from .solvers import SOLVERS, LayerStats, output_error


def _out(y):
    return y[0] if isinstance(y, tuple) else y


@torch.no_grad()
def prune_blocks(blocks, inputs, method="sparsegpt", sparsity=0.5, nm=None, kwargs=None,
                 skip=(), log=print):  # fmt: skip
    """Prune every nn.Linear inside ``blocks`` in place.

    ``inputs`` is a list of hidden-state tensors (one per calibration sample). ``kwargs``
    are passed to every block call (attention mask, rotary embeddings, ...). Returns
    one row per layer with its relative output error on the calibration data."""
    kwargs = kwargs or {}
    solve = SOLVERS[method]
    report = []
    xs = list(inputs)
    for bi, block in enumerate(blocks):
        lins = {n: m for n, m in block.named_modules()
                if isinstance(m, nn.Linear) and not any(s in n for s in skip)}  # fmt: skip
        stats = {n: LayerStats(m.in_features, m.weight.device) for n, m in lins.items()}
        hooks = [m.register_forward_hook(lambda mod, a, o, s=stats[n]: s.add(a[0]))
                 for n, m in lins.items()]  # fmt: skip
        for x in xs:
            block(x, **kwargs)
        for h in hooks:
            h.remove()
        for n, m in lins.items():
            W, H = m.weight.data, stats[n].H
            W_hat = (solve(W, sparsity=sparsity, nm=nm) if method == "magnitude"
                     else solve(W, H, sparsity=sparsity, nm=nm))  # fmt: skip
            err = output_error(W, W_hat, H)
            m.weight.data = W_hat.to(W.dtype)
            report.append({"block": bi, "layer": n, "rel_out_err": err,
                           "sparsity": float((m.weight == 0).float().mean())})  # fmt: skip
        xs = [_out(block(x, **kwargs)) for x in xs]
        if log:
            errs = [r["rel_out_err"] for r in report if r["block"] == bi]
            log(f"block {bi}: mean rel. output error {sum(errs) / len(errs):.4f}")
    return report


def sparsity_of(model, skip=("lm_head", "embed")):
    z = t = 0
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and not any(s in n for s in skip):
            z += int((m.weight == 0).sum())
            t += m.weight.numel()
    return z / t
