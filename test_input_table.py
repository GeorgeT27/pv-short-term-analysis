"""pvcore.input_table：读 input、聚合、按站按列展开、取容量。"""
import numpy as np
import pandas as pd

from pvcore.input_table import capacity, col_series, load_input, station_rows
from pvcore.weather_rules import POINTS

T0 = pd.Timestamp("2026-11-09 10:00")


def _write_input(path, raw=True, **extra):
    row = {"station": "plant_guangfu1358", "timestamp_win": T0,
           "observe_power": list(np.arange(672, dtype=float)),
           "cap_power_on_val": 50.0}
    if raw:
        for p in POINTS:
            row[f"GDFS_JTHFGNED_MID_JTNWQISX_GHI_p{p}"] = [100.0] * 672
            row[f"EC_JTKRD7RO_GHI_p{p}"] = [200.0] * 672
            row[f"GDFS_JTHFGNED_MID_JTNWQISX_tem_hl_10_p{p}_predict"] = [10.0] * 480
            row[f"EC_JTKRD7RO_t2m_p{p}_predict"] = [20.0] * 480
        row["GHI_SOLARGIS"] = [400.0] * 672
        row["TEMP_SOLARGIS_predict"] = [40.0] * 480
    row.update(extra)
    pd.DataFrame([row]).to_parquet(path)
    return str(path)


def test_load_input_aggregates_general_columns(tmp_path):
    df = load_input(_write_input(tmp_path / "in.parquet"))
    rows = station_rows(df, "plant_guangfu1358")
    assert np.allclose(col_series(rows, "general_GHI", "hist").to_numpy(), 200.0)
    assert np.allclose(col_series(rows, "general_TEMP_predict", "future").to_numpy(), 20.0)


def test_load_input_without_raw_fields_still_returns_table(tmp_path):
    df = load_input(_write_input(tmp_path / "in.parquet", raw=False))
    assert df is not None
    rows = station_rows(df, "plant_guangfu1358")
    assert col_series(rows, "general_GHI", "hist").empty
    assert not col_series(rows, "observe_power", "hist").empty


def test_load_input_missing_path_is_none(tmp_path):
    assert load_input(str(tmp_path / "nope")) is None


def test_col_series_hist_last_element_at_win(tmp_path):
    rows = station_rows(load_input(_write_input(tmp_path / "in.parquet")), "plant_guangfu1358")
    s = col_series(rows, "observe_power", "hist")
    assert s.index[-1] == T0 and s.iloc[-1] == 671.0
    assert s.index[0] == T0 - pd.Timedelta(minutes=15) * 671


def test_col_series_future_first_element_plus_15min(tmp_path):
    rows = station_rows(load_input(_write_input(tmp_path / "in.parquet")), "plant_guangfu1358")
    s = col_series(rows, "TEMP_SOLARGIS_predict", "future")
    assert s.index[0] == T0 + pd.Timedelta(minutes=15)
    assert col_series(rows, "nope", "future").empty


def test_capacity_scalar_list_and_missing():
    mk = lambda v: pd.DataFrame({"station": ["s"], "cap_power_on_val": [v]})
    assert capacity(mk(50.0)) == 50.0
    assert capacity(mk([0.0, 48.0, np.nan])) == 48.0
    assert capacity(mk(0.0)) is None
    assert capacity(pd.DataFrame({"station": ["s"]})) is None
