"""pytest tests for the trace dashboard's export path (_reconstruct_figure): a view whose run does not load, or that has
nothing to draw, raises instead of returning blank axes, so the export route answers 500 and get_images.sh (curl -f)
stops. Blank axes once hid a schema break behind Fig. A3 for weeks (ideas #255).
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # code/dashboard, as the other tests

from dashboards.theme import register_templates  # noqa: E402
from dashboards.trace import TracePlotDashboard  # noqa: E402

register_templates()

OUT = Path(__file__).resolve().parents[4] / 'out'
VIEW = OUT / 'dashboard/hegg/trace/pi1d_trace_k1.json'


def _view(run):
    return {'run': run, 'config_path': None, 'node_filter': '', 'active_phases': [], 'active_node_types': [],
            'ui_toggles': [], 'select_expr': '', 'click_data': None}


def test_unloadable_run_raises(tmp_path):
    d = TracePlotDashboard(out_base=str(tmp_path), safe_roots=[str(tmp_path)])
    with pytest.raises(RuntimeError, match='failed to load run'):
        d._reconstruct_figure(_view(str(tmp_path / 'no_such_run')))


def test_nothing_to_draw_raises(tmp_path, monkeypatch):
    d = TracePlotDashboard(out_base=str(tmp_path), safe_roots=[str(tmp_path)])
    monkeypatch.setattr(d, '_load_to_cache', lambda *a, **k: None)          # loads "fine" but caches nothing
    with pytest.raises(ValueError, match='nothing to draw'):
        d._reconstruct_figure(_view(str(tmp_path / 'run')))


@pytest.mark.skipif(not VIEW.exists(), reason='needs the regenerated trace runs in out/')
def test_paper_trace_view_draws_a_heatmap():
    """The Fig. A3 view itself: its run loads in the current schema and the figure carries the state heatmap."""
    view = json.loads(VIEW.read_text())
    run = Path(view['run'])
    if not run.exists():                      # the view stores the container path /out/...; map it onto this tree
        view['run'] = str(OUT / run.relative_to('/out'))
    d = TracePlotDashboard(out_base=str(OUT), safe_roots=[str(OUT)])
    fig = d._reconstruct_figure(view, width=900, height=900, theme_override=['light'])
    assert any(t.type == 'heatmap' for t in fig.data)
