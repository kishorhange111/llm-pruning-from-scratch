"""One linear layer at a time: choose what to prune, and (SparseGPT) repair what is left.

The layer computes y = W x with W of shape (rows, cols). The calibration inputs X (tokens ×
cols) enter only through H = Xᵀ X, so :class:`LayerStats` accumulates H and nothing else.

**Magnitude** keeps the largest |W_ij|. It ignores the data.

**Wanda** (Sun et al. 2023) keeps the largest |W_ij| · ‖X_j‖₂ within each output row. The
score is the size of the weight's contribution to the output, and ‖X_j‖₂² is H_jj. LLM
activations have a few feature dimensions 100× larger than the rest (Dettmers et al.
2022). A small weight on one of those matters more than a large weight elsewhere. Wanda
needs no weight update and no inverse.

**SparseGPT** (Frantar & Alistarh 2023) is Optimal Brain Surgeon done column by column.
The layer-wise objective ‖W X − Ŵ X‖² is a quadratic with Hessian 2H, shared by every row.
Removing weight w_q from a row costs w_q² / [H⁻¹]_qq. The other weights then move by
δ = −(w_q / [H⁻¹]_qq) · H⁻¹_{:,q}, which is the least-squares repair. Sweeping columns
left to right lets every row share one Cholesky factor of H⁻¹:
- column i's error is propagated only into the columns to its right;
- the mask for each block of 128 columns is chosen adaptively, from the weights as
  updated so far.
"""

from __future__ import annotations

import torch

from .masks import layer_mask, nm_mask, row_mask


class LayerStats:
    """Running H = Σ xxᵀ (float32 accumulator) over every calibration token of a layer."""

    def __init__(self, cols: int, device):
        self.H = torch.zeros(cols, cols, device=device, dtype=torch.float32)
        self.tokens = 0

    def add(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        self.H.addmm_(x.t(), x)
        self.tokens += x.shape[0]


def _mask(score, sparsity, nm, per_row):
    if nm is not None:
        return nm_mask(score, *nm)
    return row_mask(score, sparsity) if per_row else layer_mask(score, sparsity)


@torch.no_grad()
def magnitude(W, sparsity=0.5, nm=None, H=None):
    W = W.float()
    return W.masked_fill(_mask(W.abs(), sparsity, nm, per_row=False), 0)


@torch.no_grad()
def wanda(W, H, sparsity=0.5, nm=None):
    W = W.float()
    score = W.abs() * H.diagonal().clamp(min=0).sqrt()[None, :]
    return W.masked_fill(_mask(score, sparsity, nm, per_row=True), 0)


@torch.no_grad()
def sparsegpt(W, H, sparsity=0.5, nm=None, blocksize=128, damp=0.01):
    """Prune W (rows, cols) against H = Σ xxᵀ, updating the kept weights to compensate."""
    W = W.float().clone()
    H = H.float().clone()
    cols = W.shape[1]
    dead = H.diagonal() == 0  # inputs that never fire: the weight is irrelevant
    H[dead, dead] = 1
    W[:, dead] = 0
    H.diagonal().add_(damp * H.diagonal().mean())
    # upper Cholesky factor of H⁻¹: row i holds the update coefficients for column i
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    if nm is not None and blocksize % nm[1]:
        raise ValueError("blocksize must be a multiple of m")
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        d = Hinv1.diagonal()
        if nm is None:  # adaptive mask: OBS saliency w² / [H⁻¹]_qq² over the block
            mask1 = layer_mask(W1**2 / d[None, :] ** 2, sparsity)
        else:
            mask1 = torch.zeros_like(W1, dtype=torch.bool)
        for i in range(i2 - i1):
            if nm is not None and i % nm[1] == 0:
                sal = W1[:, i : i + nm[1]] ** 2 / d[None, i : i + nm[1]] ** 2
                mask1[:, i : i + nm[1]] = nm_mask(sal, *nm)
            w = W1[:, i]
            q = w.masked_fill(mask1[:, i], 0)
            err = (w - q) / d[i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            W1[:, i] = q  # exact zero, and the kept weights carry the update
            Err1[:, i] = err
        W[:, i1:i2] = W1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W


def output_error(W, W_hat, H):
    """‖(W − Ŵ) Xᵀ‖² / ‖W Xᵀ‖², computed from H alone."""
    D = (W.float() - W_hat.float()) @ H
    num = (D * (W.float() - W_hat.float())).sum()
    den = ((W.float() @ H) * W.float()).sum()
    return float(num / den)


SOLVERS = {"magnitude": magnitude, "wanda": wanda, "sparsegpt": sparsegpt}
