"""pvcore.predict_ds：短期 ds 预测（场站 + 省级、模型列不同）读成 {站: {模型: Series}}。"""
import numpy as np
import pandas as pd

from pvcore.predict_ds import load_short_predictions, metric_model_for

D = pd.Timestamp("2026-11-09")
W = pd.Timestamp("2026-11-09 10:00")


def _write(path, rows, models):
    recs = []
    for st, win, val in rows:
        r = {"station": st, "timestamp_win": pd.Timestamp(win), "update_time": pd.Timestamp(win)}
        r.update({m: [float(val)] * 480 for m in models})
        recs.append(r)
    pd.DataFrame(recs).to_parquet(path)
    return str(path)


def test_station_and_prov_files_merge_with_different_models(tmp_path):
    a = _write(tmp_path / "st.parquet", [("plant_guangfu1358", W, 1)], ["A", "B"])
    b = _write(tmp_path / "pv.parquet", [("province_guangxi_solar", W, 2)], ["C"])
    got = load_short_predictions([a, b], D)
    assert set(got["plant_guangfu1358"]) == {"A", "B"}
    assert set(got["province_guangxi_solar"]) == {"C"}
    s = got["plant_guangfu1358"]["A"]
    assert s.index[0] == W + pd.Timedelta(minutes=15) and len(s) == 480


def test_rows_off_report_day_ignored(tmp_path, capsys):
    a = _write(tmp_path / "st.parquet", [("plant_guangfu1358", W, 1),
                                         ("plant_guangfu1359", "2026-11-08 10:00", 1)], ["A"])
    got = load_short_predictions([a], D)
    assert "plant_guangfu1359" not in got
    assert "[warn]" in capsys.readouterr().out


def test_duplicate_station_keeps_first_and_warns(tmp_path, capsys):
    a = _write(tmp_path / "a.parquet", [("plant_guangfu1358", W, 1)], ["A"])
    b = _write(tmp_path / "b.parquet", [("plant_guangfu1358", W, 9)], ["A"])
    got = load_short_predictions([a, b], D)
    assert (got["plant_guangfu1358"]["A"] == 1.0).all()
    assert "[warn]" in capsys.readouterr().out


def test_pred_models_filters_and_orders(tmp_path, capsys):
    a = _write(tmp_path / "a.parquet", [("plant_guangfu1358", W, 1)], ["A", "B", "C"])
    got = load_short_predictions([a], D, pred_models=["C", "A", "Z"])
    assert list(got["plant_guangfu1358"]) == ["C", "A"]
    assert "Z" in capsys.readouterr().out


def test_all_nan_cell_is_dropped(tmp_path):
    p = tmp_path / "a.parquet"
    pd.DataFrame({"station": ["plant_guangfu1358"], "timestamp_win": [W],
                  "A": [[np.nan] * 480], "B": [[1.0] * 480]}).to_parquet(p)
    assert list(load_short_predictions([str(p)], D)["plant_guangfu1358"]) == ["B"]


def test_missing_path_is_skipped(tmp_path):
    a = _write(tmp_path / "a.parquet", [("plant_guangfu1358", W, 1)], ["A"])
    assert "plant_guangfu1358" in load_short_predictions([str(tmp_path / "nope"), a], D)


def test_metric_model_for_province():
    assert metric_model_for("province_guangxi_solar", "S", "P") == "P"
    assert metric_model_for("plant_guangfu1358", "S", "P") == "S"
