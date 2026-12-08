"""
Input ports (input_layer.ports, PortParams), their schedule (InputParams.substeps) and composition (encoding.compose_ports).

  1. Config: the ports' bits side by side; every size derived (n_nodes dumped as None when it is one per bit);
     a dump round-trips; the old one-port fields are gone; port fields grid-expand in field order.
  2. Schedule: sub-step k writes every port's k-th group (serial: None, 'feature', 'bit'); no ports: one empty
     sub-step; ticks give one count or one per sub-step.
  3. Accessors: port is the one port, port_slice a port's bits.
  4. Composition: ports side by side, phase by phase; silent before their steps and held after, in every
     perturbation mode; a phase lasts as long as its longest part.
  5. Params: the layer's ports are the dataset's input_ports (named), or its one port (unnamed).
  6. Wiring: a later port's edge is a node's more significant input, so a silent later port leaves the
     reservoir as it is without that port.
"""
from pathlib import Path

import numpy as np
import pytest

from project.boolean_reservoir.code.encoding import BooleanEncoder, compose_ports, noop_input
from project.boolean_reservoir.code.parameter import InputParams

A = dict(encoding='base2', features=2, resolution=3, redundancy=2)          # 12 bits
B = dict(encoding='tally', resolution=4, redundancy=3, phase=1)             # 12 bits
C = dict(encoding='base2', resolution=2)                                    # 2 bits, phase 0
CODE = Path(__file__).resolve().parents[3]
needs_pi = pytest.mark.skipif(not (CODE / 'project/path_integration').is_dir(),
                              reason='path_integration is not in this tree (furu export)')


def _layer(perturbation='override', ports=None, **layer):
    return InputParams(perturbation=perturbation, ports=ports or {'a': A, 'b': B}, **layer)


# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------

def test_port_bits_side_by_side():
    I = _layer()
    assert [p.bits for p in I.ports.values()] == [12, 12] and I.bits == I.n_nodes == 24
    assert I.model_dump()['n_nodes'] is None, 'the one-per-bit default is not stored'
    assert InputParams.model_validate(I.model_dump()) == I, 'idempotent round trip'
    d = I.model_dump()
    d['ports']['a']['redundancy'] = 4
    assert InputParams.model_validate(d).n_nodes == 36, 'an edited dump follows its ports'
    wide = _layer(n_nodes=30)
    assert wide.n_nodes == 30 and InputParams.model_validate(wide.model_dump()).n_nodes == 30


@pytest.mark.parametrize('bad', [
    dict(ports={'a': A}, encoding='tally'),                       # the one-port fields are gone
    dict(ports={'a': A}, chunks=2),
    dict(ports={'a': A}, bits=12),
    dict(ports={'a': {**A, 'redundancy': 0}}),
    dict(ports={'a': {**A, 'phase': -1}}),
    dict(ports={'a': {**A, 'encoding': 'no_such_code'}}),
    dict(ports={'a': {'encoding': 'base2'}}),                     # resolution is required
    dict(ports={'a': {**A, 'seed': 1}}),                          # the seed is the layer's
    dict(ports={'a': {**A, 'serial': 'feature', 'permute': '021'}}),
    dict(ports={'a': {**A, 'serial': 'value'}}),
    dict(ports={'a': {**A, 'serial': 'feature'}}, ticks='121'),   # two sub-steps: one count or two
])
def test_port_validation(bad):
    with pytest.raises(ValueError):
        InputParams(perturbation='override', **bad)


def test_port_fields_grid_expand_in_field_order():
    from project.boolean_reservoir.code.utils.param_utils import _extract_axes
    I = InputParams(perturbation=['override', 'xor'], ticks=['1', '2'],
                    ports={'a': {**A, 'encoding': ['base2', 'tally'], 'redundancy': [2, 3]}, 'b': B})
    assert [ax.path[-1] for ax in _extract_axes(I)] == ['perturbation', 'encoding', 'redundancy', 'ticks']
    assert I.bits is None and I.substeps is None, 'not yet expanded'


# ---------------------------------------------------------------------------
# 2. Schedule
# ---------------------------------------------------------------------------

def test_substeps_follow_serial():
    assert _layer().substeps == [list(range(24))], 'not serial: one sub-step'
    feat = _layer(ports={'a': {**A, 'serial': 'feature'}})
    assert feat.substeps == [list(range(6)), list(range(6, 12))]
    bit = _layer(ports={'a': {'resolution': 3, 'redundancy': 2, 'serial': 'bit'}, 'c': C})
    assert bit.substeps == [[0, 1, 6, 7], [2, 3], [4, 5]], "ports start together; 'bit' keeps a bit's copies"
    assert InputParams().substeps == [[]] and InputParams().bits == 0, 'no input: one empty sub-step'


def test_ticks_per_substep():
    feat = _layer(ports={'a': {**A, 'serial': 'feature'}}, ticks='2')
    assert feat.ticks_expanded == '22'
    assert _layer(ports={'a': {**A, 'serial': 'feature'}}, ticks='31').ticks_expanded == '31'
    assert _layer(ticks='1{1}').ticks_expanded == '1'


# ---------------------------------------------------------------------------
# 3. Accessors
# ---------------------------------------------------------------------------

def test_port_and_port_slice():
    I = _layer().model_copy(update={'seed': 7})
    assert (I.port_slice('a'), I.port_slice('b')) == (slice(0, 12), slice(12, 24))
    with pytest.raises(KeyError):
        I.port_slice('c')
    with pytest.raises(ValueError, match='one input port'):
        I.port
    one = _layer(ports={'a': A})
    assert one.port is one.ports['a']
    x = np.linspace(0, 1, 5, dtype=np.float32)[:, None, None]
    assert BooleanEncoder(I.ports['b'], I.seed)(x).shape == (5, 1, 1, 12)


# ---------------------------------------------------------------------------
# 4. Composition
# ---------------------------------------------------------------------------

def _bits(rng, m, s, n):
    return rng.integers(0, 2, (m, s, 1, n), dtype=np.uint8)


@pytest.mark.parametrize('perturbation', ['override', 'xor', 'and', 'or'])
def test_sequential_phases(perturbation):
    I, rng = _layer(perturbation), np.random.default_rng(0)
    a, b = _bits(rng, 4, 3, 12), _bits(rng, 4, 1, 12)
    x = compose_ports(I, {'a': a, 'b': b})
    assert x.shape == (4, 3 + 1, 1, 24)
    assert np.array_equal(x[:, :3, :, :12], a) and np.array_equal(x[:, 3:, :, 12:], b)
    silent = 1 if perturbation == 'and' else 0
    assert (x[:, :3, :, 12:] == silent).all(), 'b silent before its phase'
    assert np.array_equal(x[:, 3:, :, :12], noop_input(perturbation, a[:, -1:])), 'a held after its phase'


def test_parallel_ports_and_the_longest_part():
    I, rng = _layer(ports={'a': A, 'c': C}), np.random.default_rng(1)
    a, c = _bits(rng, 4, 3, 12), _bits(rng, 4, 1, 2)
    x = compose_ports(I, {'a': a, 'c': c})
    assert x.shape == (4, 3, 1, 14), 'one phase, as long as its longest part'
    assert np.array_equal(x[..., :12], a) and np.array_equal(x[:, :1, :, 12:], c)
    assert np.array_equal(x[:, 1:, :, 12:], np.repeat(c, 2, axis=1)), 'the shorter part held (override)'


def test_a_port_without_a_part_is_silent_and_its_phase_takes_no_steps():
    I, rng = _layer('xor'), np.random.default_rng(2)
    a = _bits(rng, 4, 3, 12)
    x = compose_ports(I, {'a': a})
    assert x.shape == (4, 3, 1, 24) and np.array_equal(x[..., :12], a) and not x[..., 12:].any()
    with pytest.raises(ValueError, match='bits'):
        compose_ports(I, {'a': a[..., :6]})


def test_phases_order_the_steps_not_the_bits():
    """The port order places the bits; the phases alone decide when each is written."""
    I = _layer(ports={'a': {**A, 'phase': 1}, 'b': {**B, 'phase': 0}})
    rng = np.random.default_rng(3)
    a, b = _bits(rng, 4, 3, 12), _bits(rng, 4, 1, 12)
    x = compose_ports(I, {'a': a, 'b': b})
    assert np.array_equal(x[:, :1, :, 12:], b) and np.array_equal(x[:, 1:, :, :12], a)


# ---------------------------------------------------------------------------
# 5. Params
# ---------------------------------------------------------------------------

def _pi(tmp_path, monkeypatch):
    from project.boolean_reservoir.code.parameter import load_yaml_config
    from project.boolean_reservoir.code.utils.param_utils import generate_param_combinations
    monkeypatch.chdir(tmp_path)
    p = generate_param_combinations(load_yaml_config(
        str(CODE / 'config/path_integration/1D/grid_search/design_choices/continuous.yaml')))[0]
    d = p.model_dump()
    d['dataset'].update(steps_mix=None, steps=5)
    return p, d


@needs_pi
def test_ports_are_the_dataset_input_ports(tmp_path, monkeypatch):
    p, d = _pi(tmp_path, monkeypatch)
    walk = d['model']['input_layer']['ports']['walk']
    query = dict(encoding='tally', resolution=10, phase=1)
    ok = [(None, {'walk': walk}), ({'mix': (1, 2)}, {'walk': walk, 'query': query})]
    bad = [({'mix': (1, 2)}, {'walk': walk}), (None, {'walk': walk, 'query': query}), (None, {'input': walk})]
    for q, ports in ok + bad:
        dd = {**d, 'dataset': {**d['dataset'], 'query': q},
              'model': {**d['model'], 'input_layer': {**d['model']['input_layer'], 'ports': ports}}}
        if (q, ports) in ok:
            type(p).model_validate(dd)
        else:
            with pytest.raises(ValueError, match='input ports'):
                type(p).model_validate(dd)


def test_a_one_input_dataset_takes_any_one_port():
    from project.boolean_reservoir.code.parameter import load_yaml_config
    P = load_yaml_config(str(CODE / 'config/test/temporal/density_w5_d5.yaml'))
    assert P.D.input_ports is None and len(P.M.I.ports) == 1
    d = P.model_dump()
    d['model']['input_layer']['ports'] = {'anything': d['model']['input_layer']['ports']['input']}
    assert type(P).model_validate(d).M.I.port.resolution == P.M.I.port.resolution
    d['model']['input_layer']['ports'] = {}
    type(P).model_validate(d)                                     # a reservoir without input
    d['model']['input_layer']['ports'] = {'a': A, 'b': A}
    with pytest.raises(ValueError, match='input ports'):
        type(P).model_validate(d)


# ---------------------------------------------------------------------------
# 6. Wiring
# ---------------------------------------------------------------------------

@needs_pi
def test_a_silent_later_port_leaves_the_reservoir_alone(tmp_path, monkeypatch):
    """The query wraps onto the walk's reservoir nodes (more input nodes than reservoir nodes), so those
    nodes read both ports: the query edge comes first (most significant), and with the query silent
    every node keeps its walk table and the reservoir follows the walk-only trajectory."""
    from project.boolean_reservoir.code.kq_and_gr_metric import collect_states
    from project.boolean_reservoir.code.reservoir import BooleanReservoir
    from project.boolean_reservoir.code.train_model_parallel import apply_seed
    from project.path_integration.code.dataset_init import compose_input, with_query
    p, d = _pi(tmp_path, monkeypatch)
    d['dataset']['samples'] = 200
    d['model']['reservoir_layer'].update(n_nodes=64, init='random')
    d['model']['variables'].update(R_k_avg=3.0, R_mode='heterogeneous')
    walk = type(p).model_validate(d)
    query = with_query(walk, {'mix': (1, 2, 3, 4, 5)}, redundancy=16)
    for q in (walk, query):
        apply_seed(q, 5)
    NI, NQ = walk.M.I.n_nodes, query.M.I.n_nodes
    assert NQ > walk.M.R.n_nodes + NI, 'the query wraps onto the walk nodes'
    a, b = BooleanReservoir(params=walk), BooleanReservoir(params=query)
    walk_bits, both = query.M.I.port_slice('walk'), 0
    for j in range(walk.M.R.n_nodes):
        row = b.adj_list[b.res_slice][j][b.adj_list_mask[b.res_slice][j]]
        inputs = row[row < NQ]
        is_query = inputs >= walk_bits.stop
        assert not (~is_query[:-1] & is_query[1:]).any(), 'no walk edge before a query edge'
        both += is_query.any() and not is_query.all()
        w, q = a.lut.row(a.res_slice.start + j), b.lut.row(b.res_slice.start + j)
        assert np.array_equal(w, q[:len(w)]), 'a silent query selects the walk table'
    assert both, 'some nodes read both ports'
    x = walk.dataset_init_obj.train(walk).x[:64]
    sa, sb = collect_states(a, x, ['final-state'])[0], collect_states(b, compose_input(x, None, query), ['final-state'])[0]
    assert np.array_equal(sa['final-state'], sb['final-state']), 'the same trajectory'
