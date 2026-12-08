import pytest
import numpy as np
from types import SimpleNamespace

from project.boolean_reservoir.code.kqgr_probe import dedupe, freeze, frozen_positions, placement_rng, trim_to_n


def create_free_data(m=10, s=1, f=2, b=10):
    return np.random.randint(0, 2, (m, s, f, b), dtype=np.uint8)


@pytest.mark.parametrize("evaluation", ['first', 'last', 'random'])
def test_freeze_shape_unchanged(evaluation):
    """freeze() overwrites in place — never grows the array."""
    tau, b = 3, 10
    rng = np.random.default_rng(0)
    x = create_free_data(b=b)
    out = freeze(x, tau, axis='resolution', evaluation=evaluation, rng=rng)
    assert out.shape == x.shape


@pytest.mark.parametrize("evaluation", ['first', 'last', 'random'])
def test_freeze_identical_bits_across_samples(evaluation):
    """The tau frozen positions must be identical for all m samples."""
    tau, f, b = 3, 2, 10
    rng = np.random.default_rng(0)
    x = create_free_data(f=f, b=b)
    out = freeze(x, tau, axis='resolution', evaluation=evaluation, rng=rng)

    identical_mask = (out == out[0:1]).all(axis=0)  # (s, f, b)
    n_identical = identical_mask.sum().item()
    assert n_identical >= tau * f


def test_freeze_last_positions_identical():
    """'last' mode: last tau bits of each feature identical across samples."""
    tau, f, b = 3, 2, 10
    rng = np.random.default_rng(0)
    x = create_free_data(f=f, b=b)
    out = freeze(x, tau, axis='resolution', evaluation='last', rng=rng)

    for feat in range(f):
        tail = out[:, :, feat, -tau:]
        assert (tail == tail[0:1]).all(), f"Feature {feat}: last {tau} bits must be identical"


def test_freeze_first_positions_identical():
    """'first' mode: first tau bits of each feature identical across samples."""
    tau, f, b = 3, 2, 10
    rng = np.random.default_rng(0)
    x = create_free_data(f=f, b=b)
    out = freeze(x, tau, axis='resolution', evaluation='first', rng=rng)

    for feat in range(f):
        head = out[:, :, feat, :tau]
        assert (head == head[0:1]).all(), f"Feature {feat}: first {tau} bits must be identical"


def test_freeze_steps_axis_last_positions_identical():
    """'steps' axis: last tau steps identical across samples, earlier steps untouched."""
    tau, s, b = 2, 5, 10
    rng = np.random.default_rng(0)
    x = create_free_data(s=s, b=b)
    out = freeze(x, tau, axis='steps', evaluation='last', rng=rng)

    assert np.array_equal(out[:, :s - tau], x[:, :s - tau]), "earlier steps must be untouched"
    tail = out[:, s - tau:]
    assert (tail == tail[0:1]).all(), f"last {tau} steps must be identical across samples"


def test_freeze_zero_is_noop():
    """tau=0 must return x unchanged."""
    rng = np.random.default_rng(0)
    x = create_free_data(b=10)
    out = freeze(x, tau=0, axis='resolution', evaluation='last', rng=rng)
    assert (out == x).all(), "tau=0 should not modify any bits"


def test_freeze_explicit_ref_idx():
    """An explicit ref_idx picks a deterministic, fixed reference row."""
    tau, m, b = 3, 10, 10
    rng = np.random.default_rng(0)
    x = create_free_data(m=m, b=b)
    out = freeze(x, tau, axis='resolution', evaluation='last', rng=rng, ref_idx=0)
    assert (out[:, :, :, -tau:] == x[0:1, :, :, -tau:]).all()


def test_dedupe_removes_freeze_induced_duplicates():
    """Exhaustive bits=10 pool, tau=3: freeze+dedupe collapses to exactly 2**(10-3)=128
    distinct rows — the equivalence this whole design relies on (see kqgr_probe.py
    module docstring)."""
    b, tau = 10, 3
    mask = (1 << np.arange(b - 1, -1, -1))
    ints = np.arange(2 ** b)
    x = ((ints[:, None] & mask[None, :]) != 0).reshape(2 ** b, 1, 1, b).astype(np.uint8)
    rng = np.random.default_rng(0)

    out = freeze(x, tau, axis='resolution', evaluation='last', rng=rng)
    unique, index = dedupe(out)
    assert unique.shape[0] == 2 ** (b - tau)
    assert index.shape[0] == 2 ** (b - tau)


def test_dedupe_packed_keys_match_row_unique():
    """dedupe packs bit rows into one key each; the result must be np.unique's row-wise one
    (first occurrences, original order) for narrow and wide rows, and non-bit data must take
    the row-wise path unchanged."""
    rng = np.random.default_rng(1)

    def reference(x):
        _, first = np.unique(x.reshape(len(x), -1), axis=0, return_index=True)
        index = np.sort(first)
        return x[index], index

    for shape in [(500, 1, 1, 6), (500, 2, 3, 5), (800, 1, 1, 70), (300, 4, 2, 40)]:
        x = rng.integers(0, 2, shape).astype(np.uint8)
        x[100:200] = x[:100]                             # duplicates
        for arr in (x, x.astype(bool), x.astype(np.float64)):
            rows, index = dedupe(arr)
            ref_rows, ref_index = reference(arr)
            assert np.array_equal(index, ref_index) and np.array_equal(rows, ref_rows), (shape, arr.dtype)
    x = rng.integers(0, 3, (400, 1, 1, 5))
    rows, index = dedupe(x)
    assert np.array_equal(index, reference(x)[1])


def test_trim_to_n_warns_when_short():
    x = create_free_data(m=10)
    index = np.arange(10)
    rng = np.random.default_rng(0)
    with pytest.warns(UserWarning, match="Only 10 distinct patterns"):
        trimmed, trimmed_idx = trim_to_n(x, index, n=20, rng=rng)
    assert trimmed.shape[0] == 10


def test_trim_to_n_subsamples_when_over():
    x = create_free_data(m=50)
    index = np.arange(50)
    rng = np.random.default_rng(0)
    trimmed, trimmed_idx = trim_to_n(x, index, n=10, rng=rng)
    assert trimmed.shape[0] == 10
    assert trimmed_idx.shape[0] == 10
    # index must stay aligned with the trimmed rows
    assert (x[trimmed_idx] == trimmed).all()


def _reservoir(seed, data_seed=0):
    return SimpleNamespace(D=SimpleNamespace(seed=data_seed), M=SimpleNamespace(R=SimpleNamespace(seed=seed)))


def test_random_placement_is_drawn_per_reservoir():
    """'random' draws its positions from the reservoir's own seed: they vary between reservoirs, repeat for one, and
    cover the whole freezable span; first and last ignore the draw."""
    draw = lambda seed: tuple(frozen_positions(8, 3, 'random', placement_rng(_reservoir(seed)), start=1))
    draws = [draw(seed) for seed in range(40)]
    assert len(set(draws)) > 10 and draw(7) == draw(7)
    assert set().union(*draws) == set(range(1, 8)) and all(list(d) == sorted(d) for d in draws)
    for seed in (1, 2):
        assert frozen_positions(8, 3, 'last', placement_rng(_reservoir(seed))).tolist() == [5, 6, 7]
        assert frozen_positions(8, 3, 'first', placement_rng(_reservoir(seed)), start=1).tolist() == [1, 2, 3]


def test_freeze_takes_random_positions_from_the_placement_and_shares_them_across_samples():
    """The placement rng sets which steps are frozen; every sample has the reference's values there."""
    x = create_free_data(m=50, s=8, f=1, b=1)
    want = frozen_positions(8, 3, 'random', placement_rng(_reservoir(5)))
    out = freeze(x, 3, axis='steps', evaluation='random', rng=np.random.default_rng(0), ref_idx=0,
                 placement=placement_rng(_reservoir(5)))
    assert (out[:, want] == x[0:1, want]).all()
    others = np.setdiff1d(np.arange(8), want)
    assert (out[:, others] == x[:, others]).all()
