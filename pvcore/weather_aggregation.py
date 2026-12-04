"""日报与线上聚合的唯一接入层。

替换 feature_aggregation.py 和 weather_aggregation_rules_v2_1.py 后重启分析即可。
本层不定义算法、权重或默认规则；正常路径完全调用线上接口。
异常隔离仅用于让坏行/坏规则不影响其他站点，失败输出保持 NaN。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import feature_aggregation as engine
from . import weather_aggregation_rules_v2_1 as rules


def source_fields() -> set[str]:
    """超短期按当前规则选择原始列，避免另维护一份字段清单。"""
    return {field["field"] for rule in rules.RULES for field in rule["input_cols"]["fields"]}


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """跑全部聚合规则；失败时按行、按规则隔离，保留其他站点与字段的结果。"""
    try:
        return engine.aggregate_features(df, rules.RULES)
    except Exception as e:                                   # noqa: BLE001
        print(f"  [warn] weather aggregation failed ({type(e).__name__}: {e}) -> isolating rows and rules")
        parts = []
        for i in range(len(df)):
            part = df.iloc[[i]].copy()
            for rule in rules.RULES:
                try:
                    part = engine.aggregate_features(part, [rule])
                except (ValueError, TypeError, KeyError) as err:
                    print(f"  [warn] weather row {i}, {rule['agg_output_col']}: {err}")
                    part[rule['agg_output_col']] = np.nan
            parts.append(part)
        return pd.concat(parts) if parts else df


