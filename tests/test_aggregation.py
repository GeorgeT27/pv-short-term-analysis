"""pvcore.aggregation + pvcore.weather_rules：拷进来的聚合规则在 list 列上按预期出 general_* 列。"""
import numpy as np
import pandas as pd

from pvcore.aggregation import aggregate_features
from pvcore.weather_rules import POINTS, RULES

N = 4


def _frame(fields):
    """一行表：fields = {列名: 常数}，每列是长 N 的 list；另带两列与聚合无关的原始列。"""
    row = {"station": "plant_guangfu1358", "timestamp_win": pd.Timestamp("2026-11-09 10:00"),
           "GHI_real": [1.0] * N, "observe_power": [2.0] * N}
    row.update({k: [float(v)] * N for k, v in fields.items()})
    return pd.DataFrame([row])


def test_general_ghi_is_median_of_three_sources():
    fields = {f"GDFS_JTHFGNED_MID_JTNWQISX_GHI_p{p}": 100 for p in POINTS}
    fields.update({f"EC_JTKRD7RO_GHI_p{p}": 200 for p in POINTS})
    fields["GHI_SOLARGIS"] = 400
    out = aggregate_features(_frame(fields), RULES)
    assert np.allclose(np.asarray(out.loc[0, "general_GHI"], float), [200.0] * N)


def test_min_valid_two_gives_nan_with_one_source():
    out = aggregate_features(_frame({"GHI_SOLARGIS": 400}), RULES)
    assert np.isnan(np.asarray(out.loc[0, "general_GHI"], float)).all()


def test_original_columns_are_kept():
    out = aggregate_features(_frame({"GHI_SOLARGIS": 400}), RULES)
    assert "GHI_real" in out.columns and "observe_power" in out.columns
