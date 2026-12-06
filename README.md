# llm-pruning-from-scratch

[![CI](https://github.com/kishorhange111/llm-pruning-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/llm-pruning-from-scratch/actions/workflows/ci.yml)

This repo prunes LLMs after training, with no retraining. It implements three methods from scratch in PyTorch: magnitude pruning, Wanda and SparseGPT. Each supports unstructured and N:M sparsity. The 2:4 models then run on the sparse tensor cores of Ampere and later GPUs.

## The problem

A linear layer computes y = W x. Pruning sets a fraction of W to zero. The goal is to keep the layer's *output* on real inputs, not to keep the weights. With calibration inputs X, the layer-wise objective is

    min over Ŵ with the sparsity pattern of  ‖W Xᵀ − Ŵ Xᵀ‖²,

and X enters only through H = Xᵀ X. That is the Hessian of the objective, and every output row shares it.

| method | what it keeps | update to the kept weights | uses |
|---|---|---|---|
| magnitude | largest \|W_ij\| in the layer | none | W |
| Wanda (Sun et al. 2023) | largest \|W_ij\| · ‖X_j‖₂ in each output row | none | W, diag(H) |
| SparseGPT (Frantar & Alistarh 2023) | lowest OBS saliency w² / [H⁻¹]_qq², chosen adaptively per 128-column block | Optimal Brain Surgeon repair | W, H⁻¹ |

**Why activations matter.** A few hidden dimensions of LLM activations are 100× larger than the rest (Dettmers et al. 2022). A small weight that reads one of them contributes more to the output than a large weight elsewhere. Magnitude pruning cannot see this; Wanda's ‖X_j‖ factor can.

**What SparseGPT adds.** Removing weight q from a row costs w_q² / [H⁻¹]_qq. The optimal fix moves the rest of the row by −(w_q / [H⁻¹]_qq) · H⁻¹_{:,q}. Done one column at a time from left to right, each column's error goes only to the columns on its right. That lets every row share a single upper Cholesky factor of H⁻¹. The cost is one Cholesky per layer instead of one inverse per row ([`solvers.py`](src/prune/solvers.py)).

**Sequential calibration** ([`sequential.py`](src/prune/sequential.py)). Blocks are pruned in order. Block i is calibrated on the outputs of blocks 0 to i−1 *after* those were pruned, so each block compensates for the error already made upstream.

## Tests

`pytest -q` runs 13 CPU tests. They check:
- N:M masks remove exactly the N smallest of every M, and row masks hit the target sparsity in every row;
- every solver hits the target sparsity, unstructured and 2:4;
- SparseGPT with nothing pruned returns W unchanged;
- on correlated inputs with outlier features, output error orders SparseGPT < Wanda < magnitude, both unstructured and 2:4;
- the error computed from H agrees with the error computed directly on X;
- **SparseGPT's sequential update lands within 1.5× of the exact least-squares optimum for its own mask**, solved row by row;
- sequential pruning feeds block i the outputs of the already-pruned blocks before it.

```
pip install -e ".[dev]" && pytest -q
pip install -e ".[gpu]"
python -m prune.experiment --model Qwen/Qwen2.5-0.5B --out results/qwen0.5b --sweep 0.3 0.4 0.6 0.7 0.8
python -m prune.experiment --speed-only --out results/speed     # 2:4 kernels; Ampere or newer
```
