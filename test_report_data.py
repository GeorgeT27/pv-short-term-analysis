"""HTML 数据必须沿用 CSV 口径，缺值不能被当作 0。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pvcore.panel_data import Line, PanelData
from pvcore.panels import Panel


def fixture_data():
    day = pd.Timestamp("2026-11-08")
    grid = pd.date_range("2026-11-09 12:00", periods=2, freq="15min")
    truth = pd.Series([0., 100.], index=grid)
    pred = pd.Series([10., 80.], index=grid)
    panels = [PanelData(Panel("Power", "future", ()), [
        Line("M", pred, "metric_model"), Line("power truth", truth, "truth")])]
    rows = pd.DataFrame({"station": ["plant_test"], "cap_power_on_val": [100.],
                         "timestamp_win": [day + pd.Timedelta(hours=10)]})
    args = SimpleNamespace(drop_night=False, night_end_hour=5., issue_start="02:15", issue_end="19:45")
    return day, panels, rows, args


def test_short_uses_official_pointwise_formula():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    row, series = station_record("short", D, 1, "plant_test", panels, rows, "M", a)
    assert row["acc"] == pytest.approx(61.9211, abs=0.0001)
    assert row["by"]["M"]["rmse"] == pytest.approx(15.811388, abs=1e-6)
    assert row["bias"] == -5.
    assert row["truthCount"] == 2
    assert row["by"]["M"]["n"] == 2
    assert len(row["P"]) == 96 and row["P"][2] is None
    assert series["future"]["Power"][0]["data"][0][0] == 1794132900000


def test_drop_night_preserves_all_day_official_accuracy():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    for line in panels[0].lines:
        line.series.index = pd.DatetimeIndex(["2026-11-09 00:00", "2026-11-09 12:00"])
    a.drop_night = True
    row, _ = station_record("short", D, 1, "plant_test", panels, rows, "M", a)
    assert row["acc"] == pytest.approx(85.8579, abs=0.0001)
    assert row["by"]["M"]["rmse"] == 20.
    assert row["by"]["M"]["n"] == 2
    assert row["by"]["M"]["rmseN"] == 1


def test_missing_metric_keeps_comparison_model_but_no_score():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    row, _ = station_record("short", D, 1, "plant_test", panels, rows, "absent", a)
    assert row["acc"] is None and row["nrmse"] is None
    assert row["best"] == "M" and row["by"]["M"]["acc"] is not None


def test_no_truth_and_missing_capacity_never_fabricate_metrics():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    panels[0].lines[1].series[:] = np.nan
    rows["cap_power_on_val"] = np.nan
    row, _ = station_record("short", D, 1, "plant_test", panels, rows, "M", a)
    assert row["acc"] is None and row["by"]["M"]["rmse"] is None
    assert row["hasTruth"] is False and row["st"]["cap"] is None
    assert row["st"]["lat"] is None and row["st"]["lon"] is None


def test_ultra_averages_leads_within_each_time_before_averaging_times():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    D += pd.Timedelta(days=1)
    idx = panels[0].lines[0].series.index
    mat = pd.DataFrame([[0., np.nan], [0., 100.]], index=idx, columns=[1, 2])
    panels[0].lines[0].series = mat.mean(axis=1)
    row, _ = station_record("ultra", D, 1, "plant_test", panels, rows, "M", a, leads={"M": mat})
    assert row["acc"] == 75.  # per-time errors 0 and 0.5, average 0.25
    assert row["by"]["M"]["leadAcc"][:2] == [50., 100.]


def test_series_has_null_at_missing_quarter_hour():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    idx = pd.DatetimeIndex(["2026-11-08 09:30", "2026-11-08 10:00"])
    panels.append(PanelData(Panel("GHI", "hist", ()), [Line("general_GHI", pd.Series([1., 3.], index=idx), "line")]))
    _, series = station_record("short", D, 1, "plant_test", panels, rows, "M", a)
    assert [p[1] for p in series["hist"]["GHI"][0]["data"]] == [1., None, 3.]


def test_issue_coverage_counts_valid_predictions_before_night_zero():
    from pvcore.report_data import issue_coverage
    D = pd.Timestamp("2026-11-09")
    grid = pd.date_range(D, periods=96, freq="15min")
    mat = pd.DataFrame(np.nan, index=grid, columns=range(1, 17))
    mat.loc[D + pd.Timedelta(hours=20), 1] = 10.
    cov = issue_coverage(D, [{"id": "plant_test"}], {"plant_test": {"M": mat}}, "19:30", "19:45")
    assert cov["rows"][0]["ok"] == [False, True]


def test_snapshot_is_valid_json_with_nulls_and_roundtrips(tmp_path):
    import json
    from pvcore.report_data import write_snapshot
    a = SimpleNamespace(metric_model_station="M", metric_model_prov=None)
    p = tmp_path / "report.json"
    write_snapshot(p, "short", pd.Timestamp("2026-11-08"), 1,
                   [{"st": {"id": "站</script>"}, "acc": float("nan")}], {}, a)
    data = json.loads(p.read_text(), parse_constant=lambda v: pytest.fail(v))
    assert data["rows"][0]["acc"] is None
    assert data["rows"][0]["st"]["id"] == "站</script>"


def test_short_hourly_and_horizon_use_nanwang_accuracy():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    row, _ = station_record('short', D, 1, 'plant_test', panels, rows, 'M', a)
    assert row['hourlyAcc'][12] == pytest.approx(61.9211, abs=.0001)
    assert row['hourlyAcc'][1] is None
    assert row['decayAcc'][1] == pytest.approx(61.9211, abs=.0001)


def test_ultra_hourly_uses_leads_not_average_curve():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    D += pd.Timedelta(days=1)
    idx = panels[0].lines[0].series.index
    mat = pd.DataFrame([[0., np.nan], [0., 100.]], index=idx, columns=[1,2])
    panels[0].lines[0].series = mat.mean(axis=1)
    row, _ = station_record('ultra', D, 1, 'plant_test', panels, rows, 'M', a, leads={'M':mat})
    assert row['hourlyAcc'][12] == 75.


def test_nanwang_is_available_even_when_drop_night_removes_all_rmse_samples():
    from pvcore.report_data import station_record
    D, panels, rows, a = fixture_data()
    for line in panels[0].lines:
        line.series.index = pd.date_range("2026-11-09", periods=2, freq="15min")
    a.drop_night = True
    row, _ = station_record('short', D, 1, 'plant_test', panels, rows, 'M', a)
    assert row['acc'] == pytest.approx(29.2893, abs=.0001)
