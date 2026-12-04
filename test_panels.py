"""pvcore.panels / panel_data：配置驱动的面板与取线。"""
from dataclasses import replace

import pandas as pd

from pvcore.panel_data import build_panels, scored_pair
from pvcore.panels import SHORT_PANELS, Col, Models, Panel, row_names

S = pd.Series([1.0, 2.0], index=pd.date_range("2026-11-09", periods=2, freq="15min"))


def fetch_all(col, side):
    return S


def test_short_panels_layout():
    assert row_names(SHORT_PANELS) == ["GHI", "TEMP", "Power"]
    for r in ("GHI", "TEMP", "Power"):
        assert sorted(p.side for p in SHORT_PANELS if p.row == r) == ["future", "hist"]


def test_build_panels_expands_models_and_marks_metric():
    pdat = build_panels(SHORT_PANELS, fetch_all, {"A": S, "B": S}, "B")
    power = next(p for p in pdat if p.panel.row == "Power" and p.panel.side == "future")
    roles = {l.label: l.role for l in power.lines}
    assert roles["A"] == "model" and roles["B"] == "metric_model"


def test_missing_column_gives_empty_line_not_error():
    pdat = build_panels(SHORT_PANELS, lambda c, s: pd.Series(dtype=float), {}, None)
    ghi = next(p for p in pdat if p.panel.row == "GHI" and p.panel.side == "hist")
    assert len(ghi.lines) == 2 and all(l.series.empty for l in ghi.lines)


def test_scored_pair_none_without_truth():
    def fetch(col, side):
        return pd.Series(dtype=float) if col.role == "truth" else S
    pdat = build_panels(SHORT_PANELS, fetch, {}, None)
    ghi_f = next(p for p in pdat if p.panel.row == "GHI" and p.panel.side == "future")
    assert scored_pair(ghi_f) is None
    ghi_f2 = next(p for p in build_panels(SHORT_PANELS, fetch_all, {}, None)
                  if p.panel.row == "GHI" and p.panel.side == "future")
    pred, truth = scored_pair(ghi_f2)
    assert len(pred) == 2 and len(truth) == 2


def test_adding_a_col_adds_a_line():
    ghi_h = next(p for p in SHORT_PANELS if p.row == "GHI" and p.side == "hist")
    extended = tuple(replace(p, lines=p.lines + (Col("GHI_SOLARGIS"),)) if p is ghi_h else p
                     for p in SHORT_PANELS)
    pdat = build_panels(extended, fetch_all, {}, None)
    got = next(p for p in pdat if p.panel.row == "GHI" and p.panel.side == "hist")
    assert [l.label for l in got.lines][-1] == "GHI_SOLARGIS" and len(got.lines) == 3


def test_new_row_is_just_config():
    extra = SHORT_PANELS + (Panel("WS", "hist", (Col("WS_SOLARGIS"),)),
                            Panel("WS", "future", (Col("WS_SOLARGIS_predict", role="pred"),)))
    assert row_names(extra) == ["GHI", "TEMP", "Power", "WS"]
    assert isinstance(next(p for p in SHORT_PANELS if p.row == "Power" and p.side == "future").lines[0], Models)
