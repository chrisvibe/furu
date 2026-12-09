#!/usr/bin/env python3
"""Argument graph of a paper, as an interactive page (localhost tool).

Sections shows the paper's headings in reading order and the links between them; click a heading to open its ideas. Ideas
shows one word on each node, the full sentence on hover. Click a node to trace what it rests on or what depends on it, pick
a finding to see its nodes, or search. The pure layer is tools/utils/paper_graph.py. graph.json is read on every page load,
so a reload shows a new export.

    cd dashboard && python -m tools.paper_graph hegg
    python -m tools.paper_graph /path/to/graph.json --port 8060

A paper is found by name under PAPER_ROOTS, in its knowledge_graph folder.
"""
import argparse
import sys
from pathlib import Path

_DASH_DIR = Path(__file__).resolve().parents[1]
if str(_DASH_DIR) not in sys.path:
    sys.path.insert(0, str(_DASH_DIR))

import dash                                                           # noqa: E402
from dash import Input, Output, State, ctx, dcc, html                 # noqa: E402

from tools.utils.paper_graph import (DIRECTIONS, figure, flow_figure, graph_path, load_graph,      # noqa: E402
                                     sections, selected_ids, selection, shown_findings, shown_in)

VIEWS = {'sections': ('Sections', flow_figure), 'ideas': ('Ideas', figure)}
PANEL = {'border': '1px solid #d9dee5', 'borderRadius': '6px', 'padding': '12px', 'background': 'white'}


def finding_label(f: dict) -> str:
    return f"F{f['id']} {f['severity']}: {f['title']}" + ('' if f.get('status') == 'open' else f" ({f['status']})")


def describe(graph: dict, node: int | str | None, finding: int | None, selected: set | None, direction: str) -> list:
    """The panel for the selected node, heading or finding."""
    if isinstance(node, str):
        s = next(s for s in sections(graph) if s['key'] == node)
        return [html.B(s['path']), html.Div(f"{s['ideas']} ideas, {len(s['ids']) - s['ideas']} figures and tables", style={'color': '#5a6472', 'fontSize': '13px'}),
                html.Ul([html.Li(n['sentence']) for n in graph['nodes'] if n['id'] in s['ids']])]
    if node is not None:
        n = next(n for n in graph['nodes'] if n['id'] == node)
        count = f"{len(selected) - 1} nodes {DIRECTIONS[direction].lower()}" if direction != 'both' else f'{len(selected) - 1} nodes linked'
        return [html.B(n['word']), html.Div(f"Node {n['id']}, {n['basis']}, {n['section']}. {count}.", style={'color': '#5a6472', 'fontSize': '13px'}),
                html.P(n['sentence']), html.P(n.get('note', '')), html.Ul([html.Li(f['sentence']) for f in shown_in(graph, node)]), html.Code(n.get('quote', ''), style={'color': '#5a6472', 'fontSize': '12px'})]
    if finding is not None:
        f = next(f for f in graph['findings'] if f['id'] == finding)
        return [html.B(finding_label(f)), html.P(f['text']), html.P(f.get('resolution', '')), html.P(f.get('checked', ''), style={'color': '#5a6472', 'fontSize': '13px'})]
    return [html.P('Click a heading to open its ideas, or a node to see what it rests on. Diamonds have a finding.')]


def page(path: Path) -> html.Div:
    graph = load_graph(path)
    findings = sorted(shown_findings(graph), key=lambda f: f.get('status') != 'open')
    undecided = sum(f.get('status') == 'open' for f in findings)
    title = f"{len(graph['nodes'])} nodes, {len(graph['edges'])} links, {undecided} open findings, {len(findings) - undecided} accepted. {path}"
    return html.Div(style={'fontFamily': 'system-ui, sans-serif', 'padding': '12px', 'background': '#f6f7f9', 'color': '#1b2027'}, children=[
        html.Div(title, style={'color': '#5a6472', 'marginBottom': '8px'}),
        html.Div(style={'display': 'flex', 'gap': '12px', 'alignItems': 'center', 'flexWrap': 'wrap', 'marginBottom': '8px'}, children=[
            dcc.RadioItems(id='view', options=[{'label': label, 'value': k} for k, (label, _) in VIEWS.items()], value='sections', inline=True),
            dcc.Input(id='query', type='search', placeholder='Search words and sentences', debounce=True, value=''),
            dcc.RadioItems(id='direction', options=[{'label': v, 'value': k} for k, v in DIRECTIONS.items()], value='up', inline=True),
            html.Button('Clear', id='clear')]),
        html.Div(style={'display': 'grid', 'gridTemplateColumns': 'minmax(0, 1fr) 340px', 'gap': '12px', 'alignItems': 'start'}, children=[
            html.Div(dcc.Graph(id='graph', figure=flow_figure(graph), config={'displaylogo': False, 'scrollZoom': True}), style=PANEL),
            html.Div(style={'display': 'grid', 'gap': '12px'}, children=[
                html.Div(describe(graph, None, None, None, 'up'), id='detail', style={**PANEL, 'maxHeight': '40vh', 'overflow': 'auto'}),
                html.Div(dcc.RadioItems(id='finding', options=[{'label': finding_label(f), 'value': f['id']} for f in findings], value=None,
                                        labelStyle={'display': 'block', 'marginBottom': '6px'}),
                         style={**PANEL, 'maxHeight': '50vh', 'overflow': 'auto'})])])])


def build_app(path: Path) -> dash.Dash:
    app = dash.Dash(__name__, title=f'{path.parent.parent.name} argument graph')
    app.layout = lambda: page(path)          # a function: every page load reads graph.json

    @app.callback(Output('graph', 'figure'), Output('detail', 'children'), Output('finding', 'value'), Output('query', 'value'), Output('graph', 'clickData'), Output('view', 'value'),
                  Input('graph', 'clickData'), Input('finding', 'value'), Input('query', 'value'), Input('direction', 'value'), Input('clear', 'n_clicks'), Input('view', 'value'),
                  prevent_initial_call=True)
    def update(click, finding, query, direction, _, view):
        graph = load_graph(path)
        clicked = click['points'][0].get('customdata') if click else None
        node, finding, query = selection(ctx.triggered_id, clicked, finding, query)
        view = 'ideas' if ctx.triggered_id == 'graph' and isinstance(node, str) else view      # a heading opens its ideas
        selected = selected_ids(graph, node, finding, query, direction)
        return VIEWS[view][1](graph, selected), describe(graph, node, finding, selected, direction), finding, query, click if node is not None else None, view

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('paper', help='a paper name, such as hegg, or the path of a graph.json')
    ap.add_argument('--port', type=int, default=8059)
    ap.add_argument('--host', default='127.0.0.1')
    args = ap.parse_args()
    build_app(graph_path(args.paper)).run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
