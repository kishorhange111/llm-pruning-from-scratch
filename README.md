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

## Results

Qwen2.5 base models, pruned once with no retraining. Calibration uses 128 random 2048-token windows from the WikiText-2 train split. The tables report perplexity on the full WikiText-2 test set (2048-token windows). Every linear layer inside the transformer blocks is pruned; embeddings and the LM head are not. The run used one NVIDIA L4. Raw rows, including per-layer relative output error, are in `results/*/results.jsonl`.

**50% sparsity, three patterns, three model sizes** (WikiText-2 perplexity, lower is better):

| model (dense ppl) | pattern | magnitude | Wanda | SparseGPT |
|---|---|---|---|---|
| Qwen2.5-0.5B (13.07) | unstructured | 468.8 | 22.93 | **17.46** |
| | 4:8 | 2866 | 37.61 | **20.60** |
| | 2:4 | 6154 | 74.97 | **26.08** |
| Qwen2.5-1.5B (9.26) | unstructured | 275.1 | 13.40 | **11.65** |
| | 4:8 | 389.2 | 19.39 | **13.85** |
| | 2:4 | 3314 | 36.55 | **16.91** |
| Qwen2.5-3B (8.03) | unstructured | 100.8 | 10.83 | **9.67** |
| | 4:8 | 38333 | 14.20 | **10.89** |
| | 2:4 | 25933 | 21.44 | **12.62** |

The 2:4-kernel speed check ran out of memory at 3B, so kernel timings are reported for 0.5B and 1.5B only.

**Unstructured sparsity sweep, Qwen2.5-0.5B** (dense 13.07):

| sparsity | 30% | 40% | 50% | 60% | 70% | 80% |
|---|---|---|---|---|---|---|
| magnitude | 21.75 | 64.44 | 468.8 | 11145 | 283802 | 147221 |
| Wanda | 14.08 | 15.99 | 22.93 | 72.63 | 374.1 | 3599 |
| SparseGPT | **13.74** | **14.88** | **17.46** | **29.50** | **100.1** | **446.2** |

**What the numbers show**

- **SparseGPT < Wanda < magnitude in every cell.** This is the same order the CPU unit test checks on synthetic outlier data. Magnitude pruning is unusable at 50% on Qwen2.5: the activation-outlier argument above in practice.
- **Larger models prune better.** SparseGPT at 50% unstructured costs 1.34× dense perplexity at 0.5B, 1.26× at 1.5B and 1.20× at 3B. For Wanda the costs are 1.75×, 1.45× and 1.35×.
- **Structure costs accuracy:** unstructured < 4:8 < 2:4 for Wanda and SparseGPT at every size. Magnitude is too broken for the order to mean anything: at 3B its 4:8 perplexity, 38333, is worse than its 2:4 one. The OBS weight update matters most under the tightest pattern. At 2:4, SparseGPT beats Wanda by roughly 2× at every size: 26.08 vs 74.97 (0.5B), 16.91 vs 36.55 (1.5B), 12.62 vs 21.44 (3B).
- **The curve breaks after 50–60%.** SparseGPT stays within 14% of dense up to 40% sparsity, then degrades quickly.
- Pruning time on the L4: SparseGPT takes 1.5–1.9× as long as Wanda (78 s vs 42 s at 0.5B, 437 s vs 298 s at 3B), almost all of it in the Cholesky solves and column sweeps.

**2:4 sparse kernels on an L4: no speedup.** The test is `torch.sparse.to_sparse_semi_structured`, fp16, PyTorch 2.14, on 7B- and 70B-shaped layers (`results/speed/gemm.json`). The 2:4 GEMM is *slower* than dense cuBLAS in 23 of 24 shapes. The ratio is 0.06–0.92× and reaches 1.01× only once (7B qkv, 8192 tokens). End to end, the 2:4 Qwen2.5-0.5B prefills 2 × 2048 tokens in 204 ms vs 126 ms dense. The 1.5B model gets 300 ms vs 323 ms (1.08×). Perplexity with the compressed kernels matches the masked dense model to four digits (16.9109 vs 16.9113 at 1.5B), so the compression is exact. The speedups reported for 2:4 come from A100/H100 with cuSPARSELt. On this Ada GPU and this backend, 2:4 saves memory, not time.
