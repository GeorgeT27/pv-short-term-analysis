"""回测线进面板：online / backtest 标注、同色虚线、PNG 只画打分模型与集成列、回测线不进打分；分析侧聚合规则可按路径替换。"""
from types import SimpleNamespace

import pandas as pd

from pvcore import weather_aggregation as adapter
from pvcore.panel_data import (BACKTEST, ENSEMBLE_COL, ONLINE, Backtest, build_panels, build_panels_or_skip_backtest, find,
                               has_data, png_visible)
from pvcore.panels import make_panels

S = pd.Series([1.0, 2.0], index=pd.date_range("2026-11-17", periods=2, freq="15min"))
B = S * 10
PANELS = make_panels("GHI = general_GHI, solargis_nuoya_GHI")


def fetch(col, side):
    return S


def bt_fetch(col, side):
    return B


def build(backtest=None):
    return build_panels(PANELS, fetch, {"M": S, "M2": S}, "M", backtest)


def test_without_backtest_nothing_changes():
    for p in build():
        assert all(l.variant is None and l.group is None for l in p.lines)
        assert all(l.display == l.label for l in p.lines)


def test_input_lines_get_a_same_color_dashed_backtest_twin():
    bt = Backtest(bt_fetch, {"baseline": {"M": B, ENSEMBLE_COL: B, "M2": B}, "solargis_nuoya@future": {"M": B}})
    pdat = build(bt)
    ghi = find(pdat, "GHI", "future")
    assert [(l.label, l.variant, l.ls) for l in ghi.lines] == [
        ("general_GHI_predict", ONLINE, "-"), ("general_GHI_predict", BACKTEST, "--"),
        ("solargis_nuoya_GHI_predict", ONLINE, "-"), ("solargis_nuoya_GHI_predict", BACKTEST, "--")]
    assert ghi.lines[0].color == ghi.lines[1].color and ghi.lines[1].series.iloc[0] == 10.0
    assert ghi.lines[1].display == "general_GHI_predict (backtest)" and ghi.lines[0].display == "general_GHI_predict (online)"
    assert not png_visible(ghi.lines[3]) and ghi.lines[3].aux       # 协变量的回测线：网页可开，PNG 不画
    hist_power = find(pdat, "Power", "hist")
    assert [l.label for l in hist_power.lines if l.variant == BACKTEST] == ["observe_power_repaired"]
    fut = find(pdat, "Power", "future")
    bt_lines = [l for l in fut.lines if l.variant == BACKTEST]
    assert [(l.group, l.label, l.role) for l in bt_lines] == [
        ("baseline", "M", "metric_model"), ("baseline", ENSEMBLE_COL, "model"), ("baseline", "M2", "model"),
        ("solargis_nuoya@future", "M", "metric_model")]
    assert bt_lines[0].color != bt_lines[3].color                  # 每组一种颜色
    assert bt_lines[0].display == "M (backtest baseline)"
    truth = next(l for l in fut.lines if l.role == "truth")
    assert truth.variant is None                                   # 真值只有一条，不分 online / backtest
    assert [l.label for l in fut.lines if l.variant == BACKTEST and png_visible(l)] == ["M", ENSEMBLE_COL, "M"]


def _rule(out, fields, method="mean"):
    return {"agg_output_col": out, "agg_method": method, "min_valid": 1,
            "input_cols": {"fields": [{"field": f} for f in fields]}}


def test_each_group_gets_its_own_general_line_from_its_rules():
    """online / backtest baseline / backtest <组>：每组按自己的规则把回测 input 的源字段重新聚合。"""
    src = {"a_GHI_predict": 100., "b_GHI_predict": 300., "c_GHI_predict": 900.}

    def bt(col, side):
        if col.name.startswith("zz"):
            return S.iloc[:0]                                      # input 里没有的字段
        return S * 0 + src[col.name] if col.name in src else S * 0 + 7.
    rules = {"baseline": [_rule("general_GHI_predict", ["a_GHI_predict", "b_GHI_predict"])],
             "c@future": [_rule("general_GHI_predict", ["c_GHI_predict"])],
             "a+c@future": [_rule("general_GHI_predict", ["a_GHI_predict", "c_GHI_predict", "zz_GHI_predict"], "median")]}
    pdat = build_panels(make_panels("GHI = general_GHI, a_GHI"), fetch, {"M": S}, "M",
                        Backtest(bt, {"c@future": {"M": B}, "baseline": {"M": B}}, rules))
    ghi = find(pdat, "GHI", "future")
    got = [(l.display, l.series.iloc[0] if not l.series.empty else None) for l in ghi.lines]
    assert got == [("general_GHI_predict (online)", 1.0), ("general_GHI_predict (backtest baseline)", 200.0),
                   ("general_GHI_predict (backtest c@future)", 900.0), ("general_GHI_predict (backtest a+c@future)", 500.0),
                   ("a_GHI_predict (online)", 1.0), ("a_GHI_predict (backtest)", 100.0)]
    colors = [l.color for l in ghi.lines[1:4]]
    assert len(set(colors)) == 3
    fut = find(pdat, "Power", "future")                            # 模型线与气象线同组同色，baseline 在前
    bt_models = [l for l in fut.lines if l.variant == BACKTEST]
    assert [l.group for l in bt_models] == ["baseline", "c@future"] and [l.color for l in bt_models] == colors[:2]
    hist = find(pdat, "GHI", "hist")                               # 没有 hist 规则的列：一条回测线
    assert [l.display for l in hist.lines if l.variant == BACKTEST] == ["general_GHI (backtest)", "a_GHI (backtest)"]


def test_backtest_lines_never_reach_scoring():
    from pvcore.report_data import station_record
    D = pd.Timestamp("2026-11-16")
    grid = pd.date_range("2026-11-17 12:00", periods=2, freq="15min")
    pred, truth = pd.Series([10., 80.], index=grid), pd.Series([0., 100.], index=grid)
    bt = Backtest(None, {"g": {"M": pred * 0, "X": pred}})
    pdat = build_panels(make_panels(), lambda c, s: truth if c.source == "power_truth" else S, {"M": pred}, "M", bt)
    rows = pd.DataFrame({"station": ["p"], "cap_power_on_val": [100.], "timestamp_win": [D + pd.Timedelta(hours=10)]})
    args = SimpleNamespace(drop_night=False, night_end_hour=5., issue_start="02:15", issue_end="19:45")
    row, series = station_record("short", D, 1, "p", pdat, rows, "M", args)
    assert row["models"] == ["M"] and set(row["by"]) == {"M"}
    fut = series["future"]["Power"]
    assert {(l.get("variant"), l.get("group")) for l in fut} == {("online", None), ("backtest", "g"), (None, None)}


def test_failing_backtest_fetch_only_drops_that_line(capsys):
    def boom(col, side):
        raise KeyError("nope")
    pdat = build(Backtest(boom, {}))
    line = next(l for l in find(pdat, "GHI", "hist").lines if l.variant == BACKTEST)
    assert line.series.empty and "backtest line" in capsys.readouterr().out


def test_weather_rules_and_engine_pluggable_by_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(adapter, "rules", adapter.rules)
    monkeypatch.setattr(adapter, "engine", adapter.engine)
    rules = tmp_path / "rules_v9.py"
    rules.write_text('RULES = [{"agg_output_col": "general_GHI", "input_cols": {"fields": [{"field": "x"}]}}]\n')
    engine = tmp_path / "engine_v9.py"
    engine.write_text("def aggregate_features(df, rules):\n    return df.assign(general_GHI=df.x * 2)\n")
    adapter.configure(str(rules), str(engine))
    assert adapter.output_fields() == ["general_GHI"] and adapter.source_fields() == {"x"}
    assert adapter.aggregate(pd.DataFrame({"x": [1.0]})).general_GHI.iloc[0] == 2.0
    before = adapter.rules
    adapter.configure(str(tmp_path / "missing.py"), None)          # 加载失败：告警，继续用当前规则
    assert adapter.rules is before and "加载失败" in capsys.readouterr().out


def test_broken_backtest_object_drops_backtest_lines_not_the_station(capsys):
    broken = SimpleNamespace(fetch=bt_fetch)                 # 缺 groups / models：build_panels 会抛
    pdat = build_panels_or_skip_backtest(PANELS, fetch, {"M": S}, "M", broken, "  [warn] station 1")
    assert "[warn] station 1: backtest lines skipped" in capsys.readouterr().out
    assert has_data(pdat) and not any(l.variant == BACKTEST for p in pdat for l in p.lines)


def test_station_with_only_backtest_data_counts_as_no_data():
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    pdat = build_panels(PANELS, lambda c, s: empty, {}, None, Backtest(bt_fetch, {"baseline": {"M": B}}))
    assert any(not l.series.empty for p in pdat for l in p.lines if l.variant == BACKTEST)
    assert not has_data(pdat)
