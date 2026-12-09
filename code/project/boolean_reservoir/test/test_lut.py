"""The compact LUT (lut.Lut, lut.lut_random): drawn without the unused entries, yet entry for
entry the tables of the column-major layout it defines, so a node's table never depends
on any other node's degree."""
import numpy as np
import pytest

from project.boolean_reservoir.code.lut import (Lut, lut_ncf, lut_random, lut_sensitivity,
                                                lut_taylor_error, lut_threshold)
from project.boolean_reservoir.code.utils.utils import make_rng


def _column_major(n, max_k, p, rng):
    """The layout lut_random's docstring defines, drawn whole: entry (i, c) = double c*n + i."""
    return np.ascontiguousarray(rng.random((2 ** max_k, n)).T < p, dtype=np.uint8)


@pytest.mark.parametrize('trial', range(40))
def test_draws_exactly_the_layout(trial):
    r = np.random.default_rng(trial)
    n, K = int(r.integers(1, 40)), int(r.integers(0, 9))
    deg = r.integers(0, K + 1, n)
    deg[r.integers(0, n)] = K
    p = float(r.random())
    dense = _column_major(n, K, p, make_rng(trial, 'lut'))
    lut = lut_random(deg, p=p, rng=make_rng(trial, 'lut'), chunk_doubles=int(r.integers(1, 200)))
    for i in range(n):
        assert np.array_equal(lut.row(i), dense[i, :2 ** deg[i]])


def test_wider_table_keeps_the_narrower_as_its_first_half():
    """One more input (e.g. a query edge, the new MSB) leaves the node's old table and
    every other node's table as they were."""
    deg = np.array([2, 0, 3, 1, 2])
    more = deg.copy(); more[2] += 2
    a, b = (lut_random(d, rng=make_rng(0, 'lut')) for d in (deg, more))
    for i in range(len(deg)):
        assert np.array_equal(b.row(i)[:len(a.row(i))], a.row(i))


def test_from_rows_and_coerce():
    rows = np.array([[1, 0, 1, 1], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=np.uint8)
    mask = np.array([[1, 1], [0, 0], [1, 0]], dtype=bool)
    lut = Lut.from_rows(rows, mask)
    assert [r.tolist() for r in map(lut.row, range(3))] == [[1, 0, 1, 1], [0], [1, 1]]
    assert Lut.coerce({'flat': lut.flat, 'offsets': lut.offsets}, mask) == lut == Lut.coerce(rows, mask)


def test_legacy_padded_checkpoint_loads(tmp_path):
    """A checkpoint saved before the compact LUT holds lut.npy, one padded row per node."""
    from project.boolean_reservoir.code.parameter import load_yaml_config
    from project.boolean_reservoir.code.reservoir import BooleanReservoir
    P = load_yaml_config('config/test/boolean_reservoir/networkx_wiring.yaml')
    P.L.out_path = str(tmp_path)
    P.L.history.record = False
    P.M.R.seed = 0
    model = BooleanReservoir(P)
    model.save()
    ckpt = model.L.last_checkpoint
    width = 2 ** model.adj_list.shape[1]
    padded = np.zeros((len(model.lut), width), dtype=np.uint8)
    for n in range(len(model.lut)):
        padded[n, :len(model.lut.row(n))] = model.lut.row(n)
    (ckpt / 'lut.npz').unlink()
    np.save(ckpt / 'lut.npy', padded)
    assert BooleanReservoir(load_path=ckpt).lut == model.lut


def test_sensitivity_of_known_functions():
    """Constant, copy of the first input (MSB), XOR and AND: per-position flip rates, MSB-first."""
    rows = np.array([
        [0, 0, 0, 0],   # constant: insensitive to both inputs
        [0, 0, 1, 1],   # copy of the MSB (first input): 1 on it, 0 on the other
        [0, 1, 1, 0],   # XOR: parity, flips on every input
        [0, 0, 0, 1],   # AND: each input matters half the time
    ], dtype=np.uint8)
    s = lut_sensitivity(Lut.from_rows(rows, np.ones((4, 2), dtype=bool)))
    assert np.allclose(s, [[0, 0], [1, 0], [1, 1], [0.5, 0.5]])


def test_sensitivity_pads_past_a_nodes_degree():
    lut = Lut.from_rows(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8),
                        np.array([[True, False], [True, True]]))   # degrees 1 and 2
    s = lut_sensitivity(lut)
    assert s[0, 0] == 1 and np.isnan(s[0, 1]) and np.allclose(s[1], [0.5, 0.5])


def _order1_by_hand(lut, k):
    """lut_taylor_error at order 1, written out from the gradient E[f|x_i=1] - E[f|x_i=0]."""
    x = np.arange(2 ** k)
    errs = []
    for n in range(len(lut)):
        t = lut.row(n).astype(float)
        g = [t[(x >> i) & 1 == 1].mean() - t[(x >> i) & 1 == 0].mean() for i in range(k)]
        approx = t.mean() + sum(g[i] * (((x >> i) & 1) - 0.5) for i in range(k))
        errs.append(np.abs(np.clip(approx, 0, 1) - t).mean())
    return np.array(errs)


def test_taylor_error_of_known_functions():
    rows = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=np.uint8)
    lut = Lut.from_rows(rows, np.ones((4, 2), dtype=bool))
    # constant and copy are linear; XOR has no order-1 part; AND: 0, 1/4, 1/4, 3/4 against 0, 0, 0, 1
    assert lut_taylor_error(lut).tolist() == pytest.approx([0, 0, 0.5, 3 / 16])
    assert lut_taylor_error(lut, order=2).tolist() == pytest.approx([0, 0, 0, 0])


@pytest.mark.parametrize('k', [1, 3, 6])
def test_taylor_error_matches_the_gradient_form(k):
    lut = lut_random(np.full(20, k), rng=make_rng(k, 'lut'))
    assert lut_taylor_error(lut) == pytest.approx(_order1_by_hand(lut, k))


def test_mixed_degrees_keep_their_own_tables():
    deg = np.array([3, 0, 2, 5, 2, 0])
    for lut in (lut_threshold(deg, rng=make_rng(0, 'lut')), lut_ncf(deg, rng=make_rng(0, 'lut'))):
        assert [len(lut.row(n)) for n in range(len(deg))] == [8, 1, 4, 32, 4, 1]
        assert lut_taylor_error(lut)[[1, 5]].tolist() == [0, 0]


@pytest.mark.parametrize('make', [lut_threshold, lut_ncf])
def test_constructors_are_seeded(make):
    deg = np.array([4, 2, 0, 4])
    assert make(deg, rng=make_rng(1, 'lut')) == make(deg, rng=make_rng(1, 'lut'))
    assert make(deg, rng=make_rng(1, 'lut')) != make(deg, rng=make_rng(2, 'lut'))


def test_threshold_tables_are_threshold_functions():
    """Every table is linearly separable: unate in each input, the necessary condition checked
    directly, i.e. raising one input moves the output one way only."""
    k = 5
    x = np.arange(2 ** k)
    lut = lut_threshold(np.full(50, k), rng=make_rng(3, 'lut'))
    for n in range(50):
        t = lut.row(n).astype(int)
        for i in range(k):
            lo = x[(x >> i) & 1 == 0]
            diff = t[lo | (1 << i)] - t[lo]
            assert (diff >= 0).all() or (diff <= 0).all()


def test_threshold_meets_a_sensitivity_target():
    deg = np.full(400, 9)
    free = lut_sensitivity(lut_threshold(deg, rng=make_rng(4, 'lut'))).sum(axis=1).mean()
    tuned = lut_threshold(deg, sensitivity=1.0, rng=make_rng(4, 'lut'))
    assert free > 1.5
    assert lut_sensitivity(tuned).sum(axis=1).mean() == pytest.approx(1.0, abs=0.05)
    assert tuned.flat.mean() == pytest.approx(0.5, abs=0.05)


def test_ncf_is_nested_canalizing():
    """Strip inputs one at a time: some input on some value must fix the output, down to the end."""
    k = 5

    def nested(t, inputs):
        if len(inputs) == 0:
            return True
        x = np.arange(len(t))
        for pos in range(len(inputs)):
            for val in (0, 1):
                on = ((x >> pos) & 1) == val
                if len(set(t[on].tolist())) == 1 and len(set(t[~on].tolist())) > 1 or len(inputs) == 1:
                    return nested(t[~on], inputs[:pos] + inputs[pos + 1:])
        return False

    lut = lut_ncf(np.full(50, k), rng=make_rng(5, 'lut'))
    assert all(nested(lut.row(n), list(range(k))) for n in range(50))


@pytest.mark.parametrize('k', [5, 9])
def test_approximable_families_stay_ordered_and_approximable(k):
    """The reason for these families: at high fan-in G(n,1/2) is chaotic and flat, they are not."""
    deg = np.full(300, k)
    rand, ncf = lut_random(deg, rng=make_rng(6, 'lut')), lut_ncf(deg, rng=make_rng(6, 'lut'))
    thresh = lut_threshold(deg, sensitivity=1.0, rng=make_rng(6, 'lut'))
    assert lut_sensitivity(ncf).sum(axis=1).mean() == pytest.approx(1.0, abs=0.1)
    assert lut_sensitivity(rand).sum(axis=1).mean() == pytest.approx(k / 2, abs=0.2)
    for q in (ncf, thresh):
        assert lut_taylor_error(q).mean() < 0.22 < 0.38 < lut_taylor_error(rand).mean()
