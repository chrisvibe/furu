"""Pure layer of the paper argument graph viewer: no Dash, no server.

Reads the graph.json a paper's knowledge_graph tool exports, and turns it into a plotly figure, one word per node with
the full sentence on hover. Any paper with that file works.

The graph maps which ideas a paper presents and what each rests on. It is not a proof, and a finding is a question to
decide: a weakness can be accepted.

graph.json holds
  headings  id, level, title, path, parent, label, position, nodes
  nodes     id, word, sentence, note, kind, basis, root, structure (a figure or table), section, heading, position (0 to 1,
            reading order), layer (longest path from a leaf), quote, findings
  edges     source (the child that underpins), target (the parent), kind, implicit. A shows edge runs from a figure or
            table to a claim it shows; a claim does not rest on it
  findings  id, severity, status, nodes, title, text, resolution; optional: a paper starts with none
"""
import json
import math
import textwrap
from collections import Counter
from pathlib import Path

import plotly.graph_objs as go

PAPER_ROOTS = (Path('/projects'), Path.home() / 'code')
PAPER_FOLDERS = ('knowledge_graph', 'code/knowledge_graph')

BASES = {'derived': '#2a78d6', 'data': '#eb6834', 'cited': '#1baf7a', 'choice': '#eda100', 'defined': '#e87ba4', 'reader': '#008300', 'structure': '#5a6472'}
BASE_NAMES = {'structure': 'figure or table'}
EDGE_COLOR, IMPLICIT_COLOR, HIGHLIGHT, INK, FAINT, GRID = '#aeb6c2', '#a86400', '#2a78d6', '#1b2027', '#d9dee5', '#e8ebf0'
EDGE_STYLES = {'supports': ('Supports', 1.4, 'solid'), 'uses': ('Uses', 0.7, 'solid'), 'scope': ('Scope', 0.9, 'dot'),
               'shows': ('Shows', 0.6, 'dashdot'), 'implicit': ('Implicit link', 1.5, 'dash')}
FLOAT_COLUMN = -1       # figures and tables stand left of the leaves: they show ideas and underpin none
LABEL_GAP = 0.0205      # of the height of the plot: the room one label needs
HEIGHT = 1120
DIRECTIONS = {'up': 'Rests on', 'down': 'Depends on it', 'both': 'Both'}
FLOWS = {1: ('Support comes first', HIGHLIGHT), -1: ('Support comes later', BASES['data'])}      # the side of the arc: x > 0, x < 0
ARC_POINTS, ROW = 24, 27      # points on an arc, height of a heading in px
TITLE_WIDTH = 44


def graph_path(paper: str, roots=PAPER_ROOTS) -> Path:
    """graph.json of a paper by name, or the file itself when paper is a path."""
    if (direct := Path(paper)).is_file():
        return direct
    found = [root / paper / folder / 'graph.json' for root in roots for folder in PAPER_FOLDERS]
    for path in found:
        if path.is_file():
            return path
    raise FileNotFoundError(f'no graph.json for {paper!r}; looked in ' + ', '.join(map(str, found)))


def load_graph(path: Path) -> dict:
    graph = json.loads(Path(path).read_text())
    graph.setdefault('findings', [])
    return graph


def column(n: dict) -> int:
    return FLOAT_COLUMN if n.get('structure') else n['layer']


def place(nodes: list[dict], gap: float = LABEL_GAP) -> dict:
    """{id: y}: each node at its reading position, moved just enough that the labels of one layer do not touch. The
    reading order within a layer stays."""
    y, layers = {}, {}
    for n in nodes:
        layers.setdefault(column(n), []).append(n)
    for ns in layers.values():
        ns = sorted(ns, key=lambda n: n['position'])
        last = -gap
        for n in ns:
            y[n['id']] = last = max(n['position'], last + gap)
        last = 1 + gap
        for n in reversed(ns):
            y[n['id']] = last = min(y[n['id']], last - gap)
    return y


def reach(start: int, step: dict) -> set:
    """start and everything reachable from it through step ({id: [ids]})."""
    seen, todo = {start}, [start]
    while todo:
        for n in step.get(todo.pop(), ()):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


def marked(graph: dict) -> set:
    """The nodes of a finding that is not closed."""
    return {i for f in shown_findings(graph) for i in f['nodes']}


def traced(graph: dict, node: int, direction: str = 'up') -> set:
    """The node and what it rests on (up), what depends on it (down), or both. A figure leads to the claims it shows in
    either direction; a claim does not lead to the figure."""
    rests, depends = {}, {}
    for e in graph['edges']:
        claim, support = (e['source'], e['target']) if e['kind'] == 'shows' else (e['target'], e['source'])
        rests.setdefault(claim, []).append(support)
        depends.setdefault(e['source'], []).append(e['target'])
    return (reach(node, rests) if direction != 'down' else {node}) | (reach(node, depends) if direction != 'up' else {node})


def search(graph: dict, text: str) -> set:
    """The nodes whose word or sentence holds text."""
    text = text.strip().lower()
    return {n['id'] for n in graph['nodes'] if text in f"{n['word']} {n['sentence']}".lower()}


def shown_findings(graph: dict) -> list[dict]:
    """The findings still to read: all but the closed ones."""
    return [f for f in graph['findings'] if f.get('status') != 'closed']


def shown_in(graph: dict, node: int) -> list[dict]:
    """The figures and tables that show a node."""
    floats = [e['source'] for e in graph['edges'] if e['kind'] == 'shows' and e['target'] == node]
    return [n for n in graph['nodes'] if n['id'] in floats]


def selection(trigger: str | None, node: int | None, finding: int | None, query: str | None) -> tuple:
    """Which of the three selections holds after a change: (node, finding, query), the others cleared. The last one
    changed wins, and clear (or any other trigger with nothing set) keeps none."""
    if trigger == 'clear':
        return None, None, ''
    if trigger == 'graph' and node is not None:
        return node, None, ''
    if trigger == 'finding' and finding is not None:
        return None, finding, ''
    if trigger == 'query' and query:
        return None, None, query
    return node, finding, query or ''


def selected_ids(graph: dict, node: int | str | None, finding: int | None, query: str | None, direction: str = 'up') -> set | None:
    """The ids to highlight; None when nothing is selected. node is a node's id, or the key of a heading."""
    if isinstance(node, str):
        return next(set(s['ids']) for s in sections(graph) if s['key'] == node)
    if node is not None:
        return traced(graph, node, direction)
    if finding is not None:
        return set(next(f['nodes'] for f in graph['findings'] if f['id'] == finding))
    return search(graph, query) if query else None


def sections(graph: dict) -> list[dict]:
    """The headings that hold nodes, in reading order: key, path, title, ideas, ids. A title used twice shows its path, so
    the two headings stay apart."""
    floats = {n['id'] for n in graph['nodes'] if n.get('structure')}
    held = sorted((h for h in graph['headings'] if h['nodes']), key=lambda h: h['position'])
    used = Counter(h['title'] for h in held)
    return [dict(key=f"h{h['id']}", path=h['path'], title=h['path'] if used[h['title']] > 1 else h['title'],
                 ideas=len(set(h['nodes']) - floats), ids=h['nodes']) for h in held]


def idea_links(graph: dict) -> list[dict]:
    """The links between ideas: all but those from a figure or table."""
    return [e for e in graph['edges'] if e['kind'] != 'shows']


def flows(graph: dict, heads: list[dict]) -> Counter:
    """{(row of the support, row of what it supports): links}, for the links that cross a heading."""
    row = {i: r for r, s in enumerate(heads) for i in s['ids']}
    return Counter((row[e['source']], row[e['target']]) for e in idea_links(graph) if row[e['source']] != row[e['target']])


def arc(start: int, end: int, reach_x: float, points: int = ARC_POINTS) -> tuple[list, list]:
    """x and y of a curve between two rows, bulging to reach_x at its middle."""
    ts = [i / (points - 1) for i in range(points)]
    return [4 * reach_x * t * (1 - t) for t in ts], [start + (end - start) * t for t in ts]


def _hover(n: dict, status: dict) -> str:
    wrap = lambda s, width=62: '<br>'.join(textwrap.wrap(s, width))
    findings = ', '.join(f'F{i} {status[i]}' for i in n.get('findings', ()) if i in status)
    basis = BASE_NAMES.get(n['basis'], n['basis'])
    return f"<b>{n['word']}</b> · {basis} · {wrap(n['section'], 44)}<br>{wrap(n['sentence'])}" + (f'<br><i>{findings}</i>' if findings else '')


def _line(edges: list[dict], at: dict) -> tuple[list, list]:
    """x and y of a line trace through the edges, each ended by None."""
    xs, ys = [], []
    for e in edges:
        xs += [at[e['source']][0], at[e['target']][0], None]
        ys += [at[e['source']][1], at[e['target']][1], None]
    return xs, ys


def figure(graph: dict, selected: set | None = None) -> go.Figure:
    """x: the layer, y: the reading order, colour: the basis. A diamond has a finding that is not closed. selected dims all
    the rest."""
    y = place(graph['nodes'])
    at = {n['id']: (column(n), y[n['id']]) for n in graph['nodes']}
    live, status = marked(graph), {f['id']: f.get('status') for f in shown_findings(graph)}
    fig = go.Figure()
    for key, (label, width, dash) in EDGE_STYLES.items():
        edges = [e for e in graph['edges'] if (e['implicit'] if key == 'implicit' else not e['implicit'] and e['kind'] == key)]
        xs, ys = _line(edges, at)
        fig.add_scatter(x=xs, y=ys, mode='lines', name=label, legendgroup='links', legendgrouptitle_text='Links', hoverinfo='skip',
                        opacity=0.12 if selected else 0.5, line=dict(color=IMPLICIT_COLOR if key == 'implicit' else EDGE_COLOR, width=width, dash=dash))
    for basis, color in BASES.items():
        ns = [n for n in graph['nodes'] if n['basis'] == basis]
        fig.add_scatter(x=[column(n) for n in ns], y=[y[n['id']] for n in ns], text=[n['word'] for n in ns], customdata=[n['id'] for n in ns],
                        hovertext=[_hover(n, status) for n in ns], hovertemplate='%{hovertext}<extra></extra>', mode='markers+text', name=BASE_NAMES.get(basis, basis),
                        legendgroup='nodes', legendgrouptitle_text='Basis', textposition='top center', textfont=dict(size=10.5, color=INK),
                        marker=dict(color=color, size=[12 if n.get('root') else 9 for n in ns], line=dict(color='white', width=1.5),
                                    symbol=['diamond' if n['id'] in live else 'circle' for n in ns]),
                        selectedpoints=None if selected is None else [i for i, n in enumerate(ns) if n['id'] in selected],
                        selected=dict(marker_opacity=1), unselected=dict(marker_opacity=0.13, textfont_color=FAINT))
    if selected:
        xs, ys = _line([e for e in graph['edges'] if e['source'] in selected and e['target'] in selected], at)
        fig.add_scatter(x=xs, y=ys, mode='lines', hoverinfo='skip', showlegend=False, line=dict(color=HIGHLIGHT, width=2.2))
    top = max(n['layer'] for n in graph['nodes'])
    fig.update_layout(height=HEIGHT, paper_bgcolor='white', plot_bgcolor='white', margin=dict(l=24, r=24, t=44, b=40), dragmode='pan', hovermode='closest',
                      uirevision='graph', hoverlabel=dict(align='left', bgcolor='white', font=dict(color=INK, size=13)),
                      legend=dict(orientation='h', x=0, y=-0.005, yanchor='top', groupclick='toggleitem'))
    fig.update_xaxes(side='top', title='Layer: longest path from a leaf', zeroline=False, gridcolor=GRID, range=[FLOAT_COLUMN - 0.55, top + 0.6],
                     tickvals=[FLOAT_COLUMN, *range(top + 1)], ticktext=['Figures, tables', *range(top + 1)])
    fig.update_yaxes(range=[1.02, -0.03], showticklabels=False, showgrid=False, zeroline=False, title='Reading order')
    return fig


def flow_figure(graph: dict, selected: set | None = None) -> go.Figure:
    """The headings top to bottom in reading order, an arc for the links between two. Right: the support comes first.
    Left: a claim rests on a later heading. selected dims the headings that hold none of it."""
    heads, words, live = sections(graph), {n['id']: n for n in graph['nodes']}, marked(graph)
    links, last = flows(graph, heads), max(len(heads) - 1, 1)
    fig = go.Figure()
    for side, (label, color) in FLOWS.items():
        shown = {pair: count for pair, count in links.items() if (pair[1] - pair[0]) * side > 0}
        for width in sorted({count for count in shown.values()}):
            xs, ys = [], []
            for (start, end), count in shown.items():
                if count == width:
                    x, y = arc(start, end, side * abs(end - start) / last)
                    xs, ys = xs + x + [None], ys + y + [None]
            fig.add_scatter(x=xs, y=ys, mode='lines', hoverinfo='skip', name=label, legendgroup=label, showlegend=width == min(shown.values()),
                            opacity=0.12 if selected else 0.5, line=dict(color=color, width=1 + math.sqrt(width - 1) * 1.6))
        mid = [(side * abs(end - start) / last, (start + end) / 2, f"{count} {'link' if count == 1 else 'links'}<br>from {heads[start]['path']}<br>to {heads[end]['path']}")
               for (start, end), count in shown.items()]
        fig.add_scatter(x=[m[0] for m in mid], y=[m[1] for m in mid], hovertext=[m[2] for m in mid], hovertemplate='%{hovertext}<extra></extra>',
                        mode='markers', showlegend=False, marker=dict(size=9, color=color, opacity=0.25 if not selected else 0.05))
    held = [set(s['ids']) & selected if selected else True for s in heads]
    rows = range(len(heads))
    enters = [sum(count for (_, end), count in links.items() if end == r) for r in rows]
    leaves = [sum(count for (start, _), count in links.items() if start == r) for r in rows]
    hover = [f"<b>{s['path']}</b><br>{s['ideas']} ideas, {len(s['ids']) - s['ideas']} figures and tables, {enters[r]} links in, {leaves[r]} out<br>"
             + '<br>'.join(textwrap.wrap(', '.join(words[i]['word'] for i in s['ids']), 62)) for r, s in enumerate(heads)]
    fig.add_scatter(x=[0] * len(heads), y=list(rows), customdata=[s['key'] for s in heads], hovertext=hover, hovertemplate='%{hovertext}<extra></extra>',
                    mode='markers', showlegend=False,
                    marker=dict(color=INK, size=[7 + 2 * math.sqrt(s['ideas']) for s in heads], line=dict(color='white', width=1.5),
                                opacity=[1 if h else 0.13 for h in held],
                                symbol=['diamond' if live & set(s['ids']) else 'circle' for s in heads]))
    back = sum(count for (start, end), count in links.items() if start > end)
    total = sum(links.values())
    fig.update_layout(height=max(HEIGHT, ROW * len(heads) + 90), paper_bgcolor='white', plot_bgcolor='white', margin=dict(l=24, r=24, t=44, b=40), dragmode='pan',
                      hovermode='closest', uirevision='flow', hoverlabel=dict(align='left', bgcolor='white', font=dict(color=INK, size=13)),
                      title=dict(text=f'{total} of {len(idea_links(graph))} links cross a heading, {back} rest on a later heading', font=dict(size=14), x=0.01),
                      legend=dict(orientation='h', x=0, y=-0.005, yanchor='top'))
    fig.update_xaxes(range=[-1.04, 1.04], visible=False)
    fig.update_yaxes(range=[len(heads) - 0.4, -0.6], tickvals=list(rows), showgrid=True, gridcolor=GRID, zeroline=False, automargin=True, tickfont=dict(size=12, color=INK),
                     ticktext=[f"{textwrap.shorten(s['title'], TITLE_WIDTH, placeholder='...')} ({s['ideas']})" for s in heads])
    return fig
