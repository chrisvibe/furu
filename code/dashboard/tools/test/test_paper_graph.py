"""pytest for `tools.utils.paper_graph` -- the pure layer of the argument graph viewer.

Mirrors the sibling test seam (dashboard on sys.path, no project.* import); the Dash wiring in tools/paper_graph.py is
left to a live run.
"""
import json
import sys
from pathlib import Path

import pytest

_DASH_DIR = Path(__file__).resolve().parents[2]      # <repo>/code/dashboard
sys.path.insert(0, str(_DASH_DIR))

from tools.utils.paper_graph import (LABEL_GAP, arc, figure, flow_figure, flows, graph_path, idea_links, load_graph,  # noqa: E402
                                     marked, place, reach, search, sections, selected_ids, selection, shown_findings, shown_in, traced)


def _node(i, layer=0, position=0.0, basis='derived', word=None, sentence='', findings=()):
    return dict(id=i, word=word or f'w{i}', sentence=sentence or f'sentence {i}', basis=basis, layer=layer, position=position,
                section='Results', root=False, findings=list(findings))


def _edge(source, target, kind='supports', implicit=False):
    return dict(source=source, target=target, kind=kind, implicit=implicit)


GRAPH = dict(nodes=[_node(1, 0, 0.1), _node(2, 1, 0.2, 'data'), _node(3, 2, 0.3, findings=[1]), _node(4, 3, 0.4)],
             edges=[_edge(1, 2), _edge(2, 3, 'uses'), _edge(3, 4, 'scope', implicit=True)],
             findings=[dict(id=1, severity='major', status='open', nodes=[2, 3], title='t', text='x'),
                       dict(id=2, severity='minor', status='closed', nodes=[1], title='t', text='x')])


def test_a_paper_is_found_by_name_or_by_path(tmp_path):
    folder = tmp_path / 'furu' / 'knowledge_graph'
    folder.mkdir(parents=True)
    (folder / 'graph.json').write_text('{}')
    assert graph_path('furu', roots=(tmp_path,)) == folder / 'graph.json'
    assert graph_path(str(folder / 'graph.json')) == folder / 'graph.json'
    with pytest.raises(FileNotFoundError):
        graph_path('hegg', roots=(tmp_path,))


def test_a_paper_without_findings_loads(tmp_path):
    path = tmp_path / 'graph.json'
    path.write_text(json.dumps(dict(nodes=[_node(1)], edges=[])))
    graph = load_graph(path)
    assert shown_findings(graph) == [] and figure(graph).data


def test_labels_keep_the_reading_order_and_do_not_touch():
    """Many nodes at one position spread out, in order, and stay on the plot."""
    nodes = [_node(i, position=0.99 if i > 5 else 0.5) for i in range(10)]
    y = place(nodes)
    ordered = [y[n['id']] for n in sorted(nodes, key=lambda n: n['position'])]
    assert all(b - a >= LABEL_GAP - 1e-9 for a, b in zip(ordered, ordered[1:])) and ordered[-1] <= 1


def test_a_lone_node_stays_at_its_position():
    assert place([_node(1, position=0.3)]) == {1: 0.3}


def test_reach_ends_on_a_cycle():
    assert reach(1, {1: [2], 2: [1, 3]}) == {1, 2, 3}


def test_trace_follows_the_edges_in_the_asked_direction():
    assert traced(GRAPH, 3, 'up') == {1, 2, 3}
    assert traced(GRAPH, 3, 'down') == {3, 4}
    assert traced(GRAPH, 3, 'both') == {1, 2, 3, 4}


def test_closed_findings_are_not_shown_and_accepted_ones_are():
    graph = dict(GRAPH, findings=GRAPH['findings'] + [dict(id=3, status='accepted')])
    assert [f['id'] for f in shown_findings(graph)] == [1, 3]


@pytest.mark.parametrize('trigger, node, finding, query, expected', [
    ('graph', 3, 1, 'x', (3, None, '')),
    ('finding', 3, 1, 'x', (None, 1, '')),
    ('query', 3, 1, 'x', (None, None, 'x')),
    ('clear', 3, 1, 'x', (None, None, '')),
    ('direction', 3, None, '', (3, None, '')),
])
def test_the_last_selection_wins(trigger, node, finding, query, expected):
    assert selection(trigger, node, finding, query) == expected


def test_selected_ids_read_the_node_the_finding_or_the_search():
    assert selected_ids(GRAPH, 3, None, '') == {1, 2, 3}
    assert selected_ids(GRAPH, None, 1, '') == {2, 3}
    assert selected_ids(GRAPH, None, None, 'SENTENCE 4') == {4} == search(GRAPH, 'sentence 4')
    assert selected_ids(GRAPH, None, None, '') is None


def test_the_figure_has_each_link_once_and_marks_findings():
    fig = figure(GRAPH)
    lines = {t.name: t for t in fig.data if t.mode == 'lines'}
    assert len(lines['Supports'].x) == len(lines['Uses'].x) == len(lines['Implicit link'].x) == 3 and not lines['Scope'].x
    derived = next(t for t in fig.data if t.name == 'derived')
    assert list(derived.marker.symbol) == ['circle', 'diamond', 'circle'] and derived.selectedpoints is None


def test_a_selection_dims_the_rest_and_draws_its_links():
    fig = figure(GRAPH, {2, 3})
    derived = next(t for t in fig.data if t.name == 'derived')
    assert list(derived.selectedpoints) == [1]
    assert fig.data[-1].x == (1, 2, None) and fig.data[-1].showlegend is False


def _headed(*titles, paths=()):
    """A graph with one node per title, in reading order. Equal neighbouring titles share a heading."""
    nodes = [{**_node(i, position=i / 10), 'section': t} for i, t in enumerate(titles)]
    heads = []
    for n, path in zip(nodes, paths or titles):
        if not heads or heads[-1]['path'] != path:
            heads.append(dict(id=len(heads), title=n['section'], path=path, position=n['position'], nodes=[]))
        heads[-1]['nodes'].append(n['id'])
    return dict(nodes=nodes, edges=[], findings=[], headings=heads)


def _with_figure(graph, shows):
    """graph with node 9, a figure at the first heading, showing the nodes in shows."""
    graph = {**graph, 'nodes': graph['nodes'] + [{**_node(9, position=0.05, basis='structure'), 'structure': True, 'kind': 'figure'}],
             'edges': graph['edges'] + [_edge(9, i, 'shows') for i in shows]}
    graph['headings'] = [dict(h, nodes=h['nodes'] + [9]) if i == 0 else h for i, h in enumerate(graph['headings'])]
    return graph


def test_a_title_used_twice_shows_its_path():
    heads = sections(_headed('Results', 'Discussion', 'Results', paths=('Results', 'Discussion', 'KQ and GR / Results')))
    assert [(s['title'], s['ids']) for s in heads] == [('Results', [0]), ('Discussion', [1]), ('KQ and GR / Results', [2])]


def test_a_heading_without_nodes_is_left_out_and_a_figure_is_not_an_idea():
    graph = _with_figure(_headed('A', 'B'), [0])
    graph['headings'].append(dict(id=2, title='Empty', path='Empty', position=0.9, nodes=[]))
    assert [(s['title'], s['ideas'], len(s['ids'])) for s in sections(graph)] == [('A', 1, 2), ('B', 1, 1)]


def test_flows_count_links_that_cross_a_heading_in_their_direction():
    graph = _headed('A', 'A', 'B')
    graph['edges'] = [_edge(0, 1), _edge(0, 2), _edge(1, 2), _edge(2, 0)]
    assert flows(graph, sections(graph)) == {(0, 1): 2, (1, 0): 1}


def test_a_figure_is_not_a_link_between_ideas():
    graph = _with_figure(_headed('A', 'B'), [1])
    assert not idea_links(graph) and not flows(graph, sections(graph))


def test_a_claim_does_not_rest_on_the_figure_and_the_figure_leads_to_the_claim():
    graph = _with_figure(_headed('A', 'B'), [1])
    graph['edges'].append(_edge(0, 1))
    assert traced(graph, 1, 'up') == {0, 1}
    assert traced(graph, 9, 'up') == {9, 1, 0}
    assert traced(graph, 9, 'down') == {9, 1}
    assert [n['id'] for n in shown_in(graph, 1)] == [9] and not shown_in(graph, 0)


def test_figures_are_drawn_in_their_own_column_with_their_links():
    fig = figure(_with_figure(_headed('A', 'B'), [1]))
    assert list(next(t for t in fig.data if t.name == 'figure or table').x) == [-1]
    assert len(next(t for t in fig.data if t.name == 'Shows').x) == 3


def test_a_closed_finding_marks_nothing():
    assert marked(GRAPH) == {2, 3}


def test_an_arc_joins_its_rows_and_bulges_to_its_reach():
    x, y = arc(2, 6, 0.5, points=5)
    assert (y[0], y[-1]) == (2, 6) and (x[0], x[-1]) == (0, 0) and x[2] == 0.5


def test_a_heading_selects_its_ideas():
    graph = _headed('A', 'B', 'B')
    assert selected_ids(graph, 'h1', None, None) == {1, 2}


def test_the_section_view_draws_every_heading_and_says_how_many_links_go_back():
    graph = _headed('A', 'B', 'C')
    graph['edges'] = [_edge(0, 1), _edge(2, 0)]
    fig = flow_figure(graph)
    assert list(fig.data[-1].customdata) == ['h0', 'h1', 'h2']
    assert '2 of 2 links cross a heading, 1 rest on a later heading' in fig.layout.title.text
    assert all(opacity == 0.13 for opacity in flow_figure(graph, {1}).data[-1].marker.opacity[0:1])
