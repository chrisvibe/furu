from dataclasses import dataclass

import numpy as np
from project.boolean_reservoir.code.utils.utils import make_rng


@dataclass(frozen=True, eq=False)
class Lut:
    """Every node's truth table, back to back: node n's is flat[offsets[n]:offsets[n+1]],
    2**k_n entries for its k_n inputs, indexed MSB-first over them (lut_index). This is
    the form the engine runs on; there is no padded per-node row."""
    flat: np.ndarray     # uint8
    offsets: np.ndarray  # int64, n_nodes + 1

    def row(self, n: int) -> np.ndarray:
        return self.flat[self.offsets[n]:self.offsets[n + 1]]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __eq__(self, other) -> bool:
        return (isinstance(other, Lut) and np.array_equal(self.flat, other.flat)
                and np.array_equal(self.offsets, other.offsets))

    @staticmethod
    def from_rows(rows: np.ndarray, mask: np.ndarray) -> 'Lut':
        """From per-node rows (a CA rule's tables, or an older checkpoint's padded
        lut.npy): node n keeps rows[n, :2**k_n], k_n its number of inputs in mask."""
        sizes = np.int64(1) << np.asarray(mask, dtype=np.bool_).sum(axis=1)
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        rows = np.asarray(rows, dtype=np.uint8)
        flat = np.concatenate([rows[n, :s] for n, s in enumerate(sizes.tolist())]) if len(sizes) else np.zeros(0, np.uint8)
        return Lut(flat, offsets)

    @staticmethod
    def concat(parts: list['Lut']) -> 'Lut':
        flat = np.concatenate([q.flat for q in parts])
        sizes = np.concatenate([np.diff(q.offsets) for q in parts])
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        return Lut(flat, offsets)

    @staticmethod
    def coerce(obj, mask: np.ndarray) -> 'Lut':
        """A LUT as stored or handed over: a Lut, {'flat', 'offsets'} (lut.npz), or padded rows."""
        if isinstance(obj, Lut):
            return obj
        if isinstance(obj, dict):
            return Lut(np.asarray(obj['flat'], dtype=np.uint8), np.asarray(obj['offsets'], dtype=np.int64))
        return Lut.from_rows(obj, mask)


def calc_lut_p(lut: Lut) -> float:
    """Realized fraction of 1-entries over the entries the nodes read."""
    return float(lut.flat.mean())


def lut_sensitivity(lut: Lut) -> np.ndarray:
    """Per node and input position (MSB-first, as lut_index): the fraction of the node's
    input patterns for which flipping that one input flips the output. (n_nodes, max_k),
    NaN past a node's own degree. A row's sum is the node's (average) sensitivity, the
    quantity whose network mean is 1 at the order/chaos boundary of random Boolean
    networks (Shmulevich & Kauffman 2004): 0 for a constant, 1 for a copy, k for parity."""
    degrees = np.round(np.log2(np.diff(lut.offsets))).astype(np.int64)
    max_k = int(degrees.max()) if len(degrees) else 0
    out = np.full((len(lut), max_k), np.nan)
    for k in np.unique(degrees[degrees > 0]):
        nodes = np.where(degrees == k)[0]
        T = lut.flat[lut.offsets[nodes][:, None] + np.arange(2 ** k)]       # (nodes, 2**k)
        x = np.arange(2 ** k)
        for pos in range(k):                                                 # MSB-first position
            out[nodes, pos] = (T != T[:, x ^ (1 << (k - 1 - pos))]).mean(axis=1)
    return out


def lut_random(degrees: np.ndarray, p=0.5, rng=None, chunk_doubles=1 << 20) -> Lut:
    """One random truth table per node, node i's of size 2**degrees[i].

    Stream layout: entry (i, c) — node i, input pattern c — is the double at position
    c * n + i of rng's stream (a column-major n x 2**max_k table). So an entry never
    depends on any node's degree: a wider table (one more input, e.g. a query edge as
    the new MSB) keeps the narrower one as its first half, and the same seed gives the
    same tables whatever else the graph holds. Callers draw each layer from its own
    stream (BooleanReservoir.draw_lut), so the tables do not depend on the input width
    either. numpy RNG, so identical across CPU and GPU.

    Only the entries read are drawn. Column c is read by the nodes with 2**k > c;
    walking the columns in order, the stream is drawn over the span of those nodes and
    skipped elsewhere (bit_generator.advance: one step per double), so the cost is the
    entries read, not n * 2**max_k."""
    assert 0 <= p <= 1
    if rng is None:
        rng = make_rng()
    degrees = np.asarray(degrees, dtype=np.int64)
    n = len(degrees)
    sizes = np.int64(1) << degrees
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(sizes)
    flat = np.empty(int(offsets[-1]), dtype=np.uint8)
    pos = 0  # stream position drawn up to

    def skip_to(target):
        nonlocal pos
        if target > pos:
            rng.bit_generator.advance(target - pos)
            pos = target

    # Columns in bands [lo, hi) between consecutive table sizes: within a band the
    # set of nodes reading each column is the same.
    edges = np.unique(np.concatenate([[0], sizes]))
    for lo, hi in zip(edges[:-1].tolist(), edges[1:].tolist()):
        readers = np.nonzero(sizes >= hi)[0]
        a0, a1 = int(readers[0]), int(readers[-1]) + 1
        if (a1 - a0) * 4 >= n:   # most of each column is read: draw whole columns
            step = max(1, chunk_doubles // n)
            for c0 in range(lo, hi, step):
                c1 = min(hi, c0 + step)
                skip_to(c0 * n)
                block = rng.random((c1 - c0, n))
                pos = c1 * n
                flat[offsets[readers][None, :] + np.arange(c0, c1)[:, None]] = block[:, readers] < p
        else:                    # a few wide nodes: draw just their span of each column
            span, at, sel = a1 - a0, offsets[readers], readers - a0
            advance, draw = rng.bit_generator.advance, rng.random
            step = max(1, chunk_doubles // span)
            buf = np.empty((min(step, hi - lo), span))
            for c0 in range(lo, hi, step):
                c1 = min(hi, c0 + step)
                for j in range(c1 - c0):  # the hot loop: one skip + one draw per column
                    skip_to((c0 + j) * n + a0) if j == 0 else advance(n - span)
                    draw(out=buf[j])
                pos = (c1 - 1) * n + a1
                flat[at[None, :] + np.arange(c0, c1)[:, None]] = buf[:c1 - c0, sel] < p
    return Lut(flat, offsets)


def lut_index(pred_states: list) -> int:
    """MSB-first binary index from predecessor states: the first predecessor is the
    most-significant bit (2^(k-1)), matching the Julia engine's per-node shifts."""
    k = len(pred_states)
    return sum(int(pred_states[i]) << (k - 1 - i) for i in range(k))


def lut_lookup(lut: Lut, node: int, pred_states: list) -> int:
    """Return the LUT output for a node given its predecessor states."""
    return int(lut.row(node)[lut_index(pred_states)])


# TODO add alternative with exactly pxN entries like the graphs atm which generate E edges then shuffle them, not like flipping a coin for each edge


def lut_taylor_error(lut: Lut, order: int = 1) -> np.ndarray:
    """Per node: mean absolute error, over the node's input patterns, of its table's Taylor
    expansion at p=1/2 cut at `order` and clipped to [0, 1] (Kadelka & Murrugarra 2024). Low =
    approximable. The expansion in (x_i - 1/2) is the Walsh expansion rescaled, so cutting it
    is keeping the Walsh terms of at most `order` inputs. Order 1 holds the table's bias and
    its gradient, E[f | x_i=1] - E[f | x_i=0]. 0 for order >= k; about 1/2 at order 1 for
    wide random tables, whose gradient vanishes."""
    degrees = np.round(np.log2(np.diff(lut.offsets))).astype(np.int64)
    out = np.zeros(len(lut))
    for k in np.unique(degrees[degrees > 0]):
        nodes = np.where(degrees == k)[0]
        T = lut.flat[lut.offsets[nodes][:, None] + np.arange(2 ** k)].astype(np.float64)

        def walsh(c):
            c = c.copy()
            for bit in range(k):
                lo = np.nonzero(((np.arange(2 ** k) >> bit) & 1) == 0)[0]
                hi = lo | (1 << bit)
                c[:, lo], c[:, hi] = c[:, lo] + c[:, hi], c[:, lo] - c[:, hi]
            return c

        n_inputs = sum((np.arange(2 ** k) >> bit) & 1 for bit in range(k))
        approx = walsh(walsh(T) / 2 ** k * (n_inputs <= order))
        out[nodes] = np.abs(np.clip(approx, 0, 1) - T).mean(axis=1)
    return out


def _bits(k: int) -> np.ndarray:
    """(k, 2**k): input i's value in each pattern."""
    return (np.arange(2 ** k)[None, :] >> np.arange(k)[:, None]) & 1


def _groups(degrees: np.ndarray):
    """Empty tables for `degrees`, and a Lut sharing them, for constructors that fill them by degree."""
    degrees = np.asarray(degrees, dtype=np.int64)
    offsets = np.zeros(len(degrees) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.int64(1) << degrees)
    return degrees, Lut(np.zeros(int(offsets[-1]), dtype=np.uint8), offsets)


def _fill(lut: Lut, nodes: np.ndarray, k: int, T: np.ndarray) -> None:
    lut.flat[lut.offsets[nodes][:, None] + np.arange(2 ** k)] = T


def lut_threshold(degrees: np.ndarray, sensitivity: float | None = None, rng=None) -> Lut:
    """Linear threshold tables: f(x) = sum w_i (x_i - 1/2) > tau |w|_1, w ~ N(0, 1) per node.
    Approximable at order 1 by construction, whatever the degree.

    sensitivity=None: tau = 0, bias 1/2. Otherwise tau is set per degree so that the mean
    sensitivity of those nodes meets the target. tau only lowers sensitivity, so a target
    above the tau = 0 value stays there. Half the nodes, drawn at random, take the dual
    1 - f(~x), which keeps the mean bias at 1/2 for any tau.

    Unlike lut_random, a wider table does not keep the narrower as its first half: a silent
    extra input shifts the sum, so a noop channel changes the node."""
    if rng is None:
        rng = make_rng()
    degrees, lut = _groups(degrees)
    for k in np.unique(degrees):
        nodes = np.where(degrees == k)[0]
        if k == 0:
            _fill(lut, nodes, 0, rng.integers(0, 2, (len(nodes), 1)))
            continue
        w = rng.standard_normal((len(nodes), k))
        norm = np.abs(w).sum(axis=1, keepdims=True)
        score = w @ (_bits(k) - 0.5)                                         # (nodes, 2**k)

        def table(tau):
            return (score > tau * norm).astype(np.uint8)

        tau = 0.0
        if sensitivity is not None:
            lo, hi = 0.0, 1.0
            for _ in range(30):
                tau = (lo + hi) / 2
                T = table(tau)
                mean = sum((T != T[:, np.arange(2 ** k) ^ (1 << i)]).mean() for i in range(k))
                lo, hi = (tau, hi) if mean > sensitivity else (lo, tau)
        T = table(tau)
        dual = rng.random(len(nodes)) < 0.5
        T[dual] = 1 - T[dual, ::-1]
        _fill(lut, nodes, k, T)
    return lut


def lut_ncf(degrees: np.ndarray, rng=None) -> Lut:
    """Random nested canalizing tables: the inputs in a random order; input j, on its canalizing
    value a_j, fixes the output to b_j, else the next input decides; all fall through to the
    complement of the last b_j, so every input matters. Mean sensitivity is near 1 at any
    degree, which is what lets high fan-in stay ordered. The canalization Kadelka & Murrugarra
    2024 find explains the approximability of biological networks.

    A wider table does not keep the narrower as its first half (see lut_threshold)."""
    if rng is None:
        rng = make_rng()
    degrees, lut = _groups(degrees)
    for k in np.unique(degrees):
        nodes = np.where(degrees == k)[0]
        if k == 0:
            _fill(lut, nodes, 0, rng.integers(0, 2, (len(nodes), 1)))
            continue
        order = rng.permuted(np.tile(np.arange(k), (len(nodes), 1)), axis=1)
        a, b = rng.integers(0, 2, (len(nodes), k)), rng.integers(0, 2, (len(nodes), k))
        X = _bits(k)
        T = np.repeat(1 - b[:, -1:], 2 ** k, axis=1)
        for j in range(k - 1, -1, -1):                                       # first input wins, so last written
            T = np.where(X[order[:, j]] == a[:, j, None], b[:, j, None], T)
        _fill(lut, nodes, k, T)
    return lut
