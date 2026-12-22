"""pvcore.ultra：超短期 16 lead 矩阵重建、范围外记 0、缺文件 NaN、夜间置 0、等权平均、lead-1 拼接。"""
import os

import numpy as np
import pandas as pd
import pytest

from pvcore.ultra import (N_LEADS, apply_night_zero, issue_window, lead1_series, lead_average,
                          load_ultra_inputs, load_ultra_predictions, target_grid)

D = pd.Timestamp("2026-11-09")
Q = pd.Timedelta(minutes=15)
ST = "plant_guangfu1358"


def _code(S, k):
    return S.hour * 100 + S.minute + k / 100.0


def _issues():
    a, b = issue_window(D)
    return list(pd.date_range(a, b, freq="15min"))


def _write_dir(d, skip=(), half_model=False, length=192):
    os.makedirs(d, exist_ok=True)
    for i, S in enumerate(_issues()):
        if S in skip:
            continue
        rec = {"station": [ST], "timestamp_win": [S], "update_time": [S],
               "M": [[_code(S, k) for k in range(1, length + 1)]]}
        if not half_model or i % 2 == 0:
            rec["H"] = [[1.0] * length]
        pd.DataFrame(rec).to_parquet(os.path.join(d, f"{S:%Y%m%d%H%M}_{S:%Y%m%d%H}0000.parquet"))
    return str(d)


@pytest.fixture(scope="module")
def mats(tmp_path_factory):
    d = _write_dir(tmp_path_factory.mktemp("u") / "st", skip=(pd.Timestamp("2026-11-09 12:00"),),
                   half_model=True)
    return load_ultra_predictions([d], D)[ST]


def test_grid_and_window():
    g = target_grid(D)
    assert len(g) == 96 and g[0] == D and g[-1] == D + pd.Timedelta("23:45:00")
    assert issue_window(D) == (pd.Timestamp("2026-11-09 02:15"), pd.Timestamp("2026-11-09 19:45"))


def test_cell_comes_from_issue_t_minus_k(mats):
    t = pd.Timestamp("2026-11-09 10:00")
    assert mats["M"].loc[t, 3] == pytest.approx(_code(t - 3 * Q, 3))
    assert list(mats["M"].columns) == list(range(1, N_LEADS + 1))


def test_issue_outside_window_is_zero(mats):
    assert mats["M"].loc[pd.Timestamp("2026-11-09 02:30"), 2] == 0.0      # S = 02:00
    assert (mats["M"].loc[D] == 0.0).all()


def test_missing_issue_file_inside_window_is_nan(mats):
    assert np.isnan(mats["M"].loc[pd.Timestamp("2026-11-09 12:15"), 1])


def test_model_missing_in_some_issue_files_is_nan_there(mats):
    h = mats["H"]
    assert np.isnan(h.to_numpy()).any() and (h.to_numpy() == 1.0).any()


def test_only_first_16_of_192_used(mats):
    vals = mats["M"].to_numpy()
    frac = np.round((vals[np.isfinite(vals)] % 1) * 100)
    assert frac.max() <= 16


def test_apply_night_zero(mats):
    z = apply_night_zero(mats["M"], D, preserve_missing=False)
    assert (z.loc[pd.Timestamp("2026-11-09 20:00")] == 0.0).all()
    assert (mats["M"].loc[pd.Timestamp("2026-11-09 20:00")] != 0.0).any()
    assert z.loc[pd.Timestamp("2026-11-09 19:45"), 1] == mats["M"].loc[pd.Timestamp("2026-11-09 19:45"), 1]


def test_lead_average_nanmean():
    m = pd.DataFrame([[1.0, 3.0], [np.nan, np.nan], [np.nan, 4.0]], columns=[1, 2])
    avg = lead_average(m)
    assert avg.iloc[0] == 2.0 and np.isnan(avg.iloc[1]) and avg.iloc[2] == 4.0


def test_missing_dir_gives_empty(tmp_path):
    assert load_ultra_predictions([str(tmp_path / "nope")], D) == {}


def test_lead1_series_maps_to_s_plus_15(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for S in _issues()[:3]:
        pd.DataFrame({"station": [ST], "timestamp_win": [S],
                      "TEMP_SOLARGIS_predict": [[float(S.minute), 99.0]]}).to_parquet(
            d / f"{S:%Y%m%d%H%M}_x.parquet")
    inputs = load_ultra_inputs(str(d), D)
    s = lead1_series(inputs, ST, "TEMP_SOLARGIS_predict")
    assert s.index[0] == pd.Timestamp("2026-11-09 02:30") and s.iloc[0] == 15.0
    assert len(s) == 3 and (s != 99.0).all()


def test_ultra_inputs_keep_slims_to_lead1_scalars(tmp_path):
    """Review I2：除历史外只留 station + 预测列的 lead-1 标量，避免 71 份整表常驻内存。"""
    d = tmp_path / "in"
    d.mkdir()
    for S in _issues()[:2]:
        pd.DataFrame({"station": [ST], "timestamp_win": [S], "GHI_real": [[1.0] * 672],
                      "TEMP_SOLARGIS_predict": [[float(S.minute), 99.0]]}).to_parquet(
            d / f"{S:%Y%m%d%H%M}_x.parquet")
    inputs = load_ultra_inputs(str(d), D, keep=["TEMP_SOLARGIS_predict"])
    df = inputs[0][1]
    assert set(df.columns) == {"station", "timestamp_win", "TEMP_SOLARGIS_predict"}
    assert df["TEMP_SOLARGIS_predict"].iloc[0] == 15.0
    assert lead1_series(inputs, ST, "TEMP_SOLARGIS_predict").iloc[0] == 15.0


def test_history_rows_fall_back_to_first_issue_with_station(tmp_path):
    """Review minor→I：站不在 02:15 那份里时，历史 / 容量取它第一次出现的那份。"""
    from pvcore.ultra import load_ultra_history
    d = tmp_path / "in"
    d.mkdir()
    a, b = _issues()[:2]
    pd.DataFrame({"station": ["X"], "timestamp_win": [a], "cap_power_on_val": [1.0]}).to_parquet(
        d / f"{a:%Y%m%d%H%M}_x.parquet")
    pd.DataFrame({"station": ["X", ST], "timestamp_win": [b, b], "cap_power_on_val": [1.0, 7.0]}).to_parquet(
        d / f"{b:%Y%m%d%H%M}_x.parquet")
    rows = load_ultra_history(str(d), D, ["X", ST])
    got = rows.set_index("station")
    assert got.loc[ST, "cap_power_on_val"] == 7.0 and got.loc[ST, "timestamp_win"] == b
    assert got.loc["X", "timestamp_win"] == a


def test_scoring_excludes_synthetic_issue_zeros_but_keeps_observed_night(mats):
    z = apply_night_zero(mats['M'], D)
    assert z.loc[D].isna().all()  # no original predictions at midnight
    assert np.isnan(z.loc[pd.Timestamp('2026-11-09 02:30'), 2])
    assert z.loc[pd.Timestamp('2026-11-09 02:30'), 1] > 0
    assert z.loc[pd.Timestamp('2026-11-09 20:00'), 1] == 0  # real 19:45 issue
    assert np.isnan(z.loc[pd.Timestamp('2026-11-09 20:15'), 1])  # no 20:00 issue
    display = apply_night_zero(mats['M'], D, preserve_missing=False)
    assert (display.loc[D] == 0).all()
