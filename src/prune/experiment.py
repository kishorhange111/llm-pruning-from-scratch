"""Prune real LLMs and measure perplexity, layer errors and 2:4 kernel speed (GPU).

    python -m prune.experiment --model Qwen/Qwen2.5-0.5B --out results/qwen0.5b
    python -m prune.experiment --speed-only --out results/speed

Calibration uses 128 random windows of 2,048 tokens from WikiText-2 *train*.
Perplexity uses WikiText-2 *test*, in non-overlapping 2,048-token windows, the protocol
of the SparseGPT and Wanda papers. The papers calibrate on C4; this uses WikiText-2
train to avoid a large download, so the numbers here are comparable with each other,
not digit for digit with theirs. Every pruned row reloads the dense weights first.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torch import nn

from .sequential import prune_blocks, sparsity_of


def wikitext(tok, split):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids


@torch.no_grad()
def perplexity(model, ids, seqlen=2048, bs=1):
    n = ids.shape[1] // seqlen
    ids = ids[:, : n * seqlen].reshape(n, seqlen)
    nll, count = 0.0, 0
    for i in range(0, n, bs):
        x = ids[i : i + bs].to(model.device)
        logits = model(x).logits[:, :-1].float()
        nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                     reduction="sum"))  # fmt: skip
        count += x[:, 1:].numel()
    return float(torch.exp(torch.tensor(nll / count)))


class _Stop(Exception):
    pass


@torch.no_grad()
def block_inputs(model, calib):
    """Hidden states and keyword arguments that reach decoder layer 0."""
    layers = model.model.layers
    xs, kw = [], {}

    class Catcher(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            if hasattr(inner, "attention_type"):  # read by newer transformers' layer loop
                self.attention_type = inner.attention_type

        def forward(self, x, *args, **kwargs):
            xs.append(x)
            kw.update(kwargs)
            raise _Stop

    layers[0] = Catcher(layers[0])
    for c in calib:
        try:
            model(c[None].to(model.device), use_cache=False)
        except _Stop:
            pass
    layers[0] = layers[0].inner
    kw.pop("past_key_value", None)
    kw.pop("past_key_values", None)
    kw["use_cache"] = False
    return xs, kw


def run_prune(model, calib, method, sparsity, nm):
    xs, kw = block_inputs(model, calib)
    t = time.time()
    rep = prune_blocks(model.model.layers, xs, method, sparsity, nm, kwargs=kw, log=None)
    return rep, time.time() - t


@torch.no_grad()
def to_semi_structured(model):
    """Swap every 2:4-pruned decoder linear for the sparse tensor-core format."""
    from torch.sparse import to_sparse_semi_structured

    for m in model.model.layers.modules():
        if isinstance(m, nn.Linear):
            m.weight = nn.Parameter(to_sparse_semi_structured(m.weight.data), requires_grad=False)


def bench(f, *args, iters=20):
    for _ in range(3):
        f(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        f(*args)
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


@torch.no_grad()
def gemm_speed():
    """Dense fp16 against 2:4 semi-structured fp16 for LLM linear shapes."""
    from torch.sparse import to_sparse_semi_structured

    shapes = {"7B qkv": (3584, 4608), "7B o": (3584, 3584), "7B up": (18944, 3584),
              "7B down": (3584, 18944), "70B up": (28672, 8192),
              "70B down": (8192, 28672)}  # fmt: skip
    rows = []
    for name, (out_f, in_f) in shapes.items():
        W = torch.randn(out_f, in_f, device="cuda", dtype=torch.float16)
        W = W.masked_fill(torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.bool)
                          .repeat(out_f, in_f // 4), 0)  # fmt: skip
        Ws = to_sparse_semi_structured(W)
        for tokens in (16, 256, 2048, 8192):
            x = torch.randn(tokens, in_f, device="cuda", dtype=torch.float16)
            ys, yd = F.linear(x, Ws).float(), F.linear(x, W).float()
            rel = float((ys - yd).norm() / yd.norm())  # fp16 accumulation-order noise only
            assert rel < 1e-2, rel
            d, s = bench(F.linear, x, W), bench(F.linear, x, Ws)
            rows.append({"layer": name, "out": out_f, "in": in_f, "tokens": tokens, "rel_err": rel,
                         "dense_ms": d, "sparse_ms": s, "speedup": d / s})  # fmt: skip
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default="results/qwen0.5b")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--methods", nargs="+", default=["magnitude", "wanda", "sparsegpt"])
    ap.add_argument("--patterns", nargs="+", default=["0.5", "2:4", "4:8"])
    ap.add_argument("--sweep", nargs="*", default=[], help="extra unstructured sparsities")
    ap.add_argument("--eval-windows", type=int, default=0, help="0 = whole test set")
    ap.add_argument("--speed-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["method"], r["pattern"]) for r in map(json.loads, open(path))}

    def emit(row):
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "layers"}), flush=True)

    if a.speed_only:
        res = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "gemm": gemm_speed(),
        }
        json.dump(res, open(os.path.join(a.out, "gemm.json"), "w"), indent=1)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    # a CPU copy: on the GPU it costs as much as the layers themselves and OOMs 3B on 24 GB
    dense = {k: v.detach().cpu().clone() for k, v in model.model.layers.state_dict().items()}
    test = wikitext(tok, "test")
    if a.eval_windows:
        test = test[:, : a.eval_windows * a.seqlen]
    train = wikitext(tok, "train")
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(0, train.shape[1] - a.seqlen, (a.nsamples,), generator=g)
    calib = [train[0, s : s + a.seqlen] for s in starts.tolist()]

    if ("dense", "-") not in done:
        emit({"model": a.model, "method": "dense", "pattern": "-", "sparsity": 0.0,
              "ppl": perplexity(model, test, a.seqlen)})  # fmt: skip
    jobs = [(m, p) for p in a.patterns for m in a.methods]
    jobs += [(m, s) for s in a.sweep for m in a.methods]
    for method, pat in jobs:
        if (method, pat) in done:
            continue
        model.model.layers.load_state_dict(dense)
        nm = tuple(map(int, pat.split(":"))) if ":" in pat else None
        sp = 0.5 if nm else float(pat)
        rep, secs = run_prune(model, calib, method, sp, nm)
        row = {"model": a.model, "method": method, "pattern": pat,
               "sparsity": sparsity_of(model), "ppl": perplexity(model, test, a.seqlen),
               "prune_s": secs, "layers": rep}  # fmt: skip
        if pat == "2:4" and method == "sparsegpt":  # real sparse kernels, end to end
            x = (
                test[:, : 2 * a.seqlen].reshape(2, a.seqlen).cuda()
            )  # logits of 8 x 2048 OOM a 24 GB L4
            try:
                row["prefill_dense_ms"] = bench(model, x, iters=10)
                to_semi_structured(model)
                row["prefill_2:4_ms"] = bench(model, x, iters=10)
                row["ppl_2:4_kernels"] = perplexity(model, test, a.seqlen)
            except Exception as e:  # kernel or shape support varies by GPU and torch
                row["kernels_error"] = repr(e)[:300]
            model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16)
            model = model.cuda().eval()
        emit(row)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
