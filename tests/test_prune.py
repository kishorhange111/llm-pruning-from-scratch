import pytest
import torch
from torch import nn

from prune import LayerStats, magnitude, nm_mask, prune_blocks, row_mask, sparsegpt, wanda
from prune.sequential import sparsity_of
from prune.solvers import output_error


def _data(rows=64, cols=128, tokens=2048, seed=0):
    """Correlated inputs with a few outlier features, like LLM activations."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols**0.5 + torch.eye(cols)
    X = torch.randn(tokens, cols, generator=g) @ mix
    X[:, :4] *= 20  # outlier feature dims
    W = torch.randn(rows, cols, generator=g)
    st = LayerStats(cols, "cpu")
    st.add(X)
    return W, X, st.H


def test_nm_mask_prunes_exactly_n_of_every_m():
    s = torch.randn(16, 64)
    for n, m in [(2, 4), (4, 8), (1, 4)]:
        mask = nm_mask(s, n, m).reshape(16, -1, m)
        assert (mask.sum(-1) == n).all()
        # the pruned entries are the n smallest of their group
        g = s.reshape(16, -1, m)
        assert (
            g[mask].reshape(16, -1, n).amax(-1) <= g[~mask].reshape(16, -1, m - n).amin(-1)
        ).all()
    with pytest.raises(ValueError):
        nm_mask(torch.randn(4, 6), 2, 4)


def test_row_mask_hits_the_sparsity_in_every_row():
    mask = row_mask(torch.randn(10, 100), 0.3)
    assert (mask.sum(1) == 30).all()


def test_layer_stats_accumulates_xtx():
    X = torch.randn(3, 50, 8)
    st = LayerStats(8, "cpu")
    for x in X:
        st.add(x)
    Xf = X.reshape(-1, 8)
    assert torch.allclose(st.H, Xf.t() @ Xf, atol=1e-4) and st.tokens == 150


@pytest.mark.parametrize("nm", [None, (2, 4)])
def test_every_solver_reaches_the_target_sparsity(nm):
    W, _, H = _data()
    for f in (lambda: magnitude(W, 0.5, nm), lambda: wanda(W, H, 0.5, nm),
              lambda: sparsegpt(W, H, 0.5, nm)):  # fmt: skip
        Wp = f()
        assert abs(float((Wp == 0).float().mean()) - 0.5) < 1e-6
        if nm:
            assert ((Wp.reshape(64, -1, 4) == 0).sum(-1) == 2).all()


def test_sparsegpt_with_nothing_pruned_leaves_w_unchanged():
    W, _, H = _data()
    assert torch.allclose(sparsegpt(W, H, 0.0), W, atol=1e-5)


@pytest.mark.parametrize("nm", [None, (2, 4)])
def test_output_error_orders_sparsegpt_wanda_magnitude(nm):
    W, X, H = _data()
    errs = {name: output_error(W, f(), H) for name, f in [
        ("magnitude", lambda: magnitude(W, 0.5, nm)),
        ("wanda", lambda: wanda(W, H, 0.5, nm)),
        ("sparsegpt", lambda: sparsegpt(W, H, 0.5, nm))]}  # fmt: skip
    assert errs["sparsegpt"] < errs["wanda"] < errs["magnitude"]
    # output_error agrees with the direct computation on X
    Wp = wanda(W, H, 0.5, nm)
    direct = float(((X @ (W - Wp).t()) ** 2).sum() / ((X @ W.t()) ** 2).sum())
    assert abs(errs["wanda"] - direct) / direct < 1e-3


def test_sparsegpt_update_is_the_least_squares_repair_on_its_mask():
    """With the mask fixed, the best kept weights solve a least-squares problem per row.
    SparseGPT's sequential OBS update must land close to that optimum."""
    W, X, H = _data(rows=8, cols=32, tokens=4096)
    Wp = sparsegpt(W, H, 0.5, blocksize=32, damp=1e-6)
    best = torch.zeros_like(W)
    for r in range(W.shape[0]):
        keep = Wp[r] != 0
        sol = torch.linalg.lstsq(X[:, keep].double(), (X @ W[r]).double()[:, None]).solution
        best[r, keep] = sol[:, 0].float()
    e_sgpt, e_best = output_error(W, Wp, H), output_error(W, best, H)
    assert e_best <= e_sgpt <= 1.5 * e_best


class Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, scale=1.0):
        return x + scale * self.fc2(torch.relu(self.fc1(self.ln(x)))), None


@pytest.mark.parametrize("method", ["magnitude", "wanda", "sparsegpt"])
def test_prune_blocks_sequentially(method):
    torch.manual_seed(0)
    blocks = nn.ModuleList(Block() for _ in range(3))
    xs = [torch.randn(2, 16, 32) for _ in range(4)]
    rep = prune_blocks(blocks, xs, method, nm=(2, 4), kwargs={"scale": 0.5}, log=None)
    assert len(rep) == 6 and all(r["sparsity"] == 0.5 for r in rep)
    assert sparsity_of(blocks) == 0.5
    assert all(torch.isfinite(blocks[0](x)[0]).all() for x in xs)


def test_sequential_calibration_uses_pruned_upstream_outputs():
    """Block 1's statistics must come from block 0 *after* pruning."""
    torch.manual_seed(0)
    blocks = nn.ModuleList(Block() for _ in range(2))
    xs = [torch.randn(1, 8, 32)]
    seen = []
    blocks[1].ln.register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
    prune_blocks(blocks, xs, "magnitude", sparsity=0.9, log=None)
    after = blocks[0](xs[0])[0]
    assert torch.allclose(seen[0], after, atol=1e-6)
