"""日报与线上聚合的唯一接入层。

缺省用本包里的 feature_aggregation.py 与 weather_aggregation_rules_v2_1.py；也可以在运行时按路径换成线上文件
（--weather-rules / --weather-engine，如 nuoya 的 weather_aggregation_rules_short_v5_1g.py），只要求规则文件有 RULES、
引擎文件有 aggregate_features。本层不定义算法、权重或默认规则；正常路径完全调用线上接口。
异常隔离仅用于让坏行/坏规则不影响其他站点，失败输出保持 NaN。
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pandas as pd

from . import feature_aggregation as engine
from . import weather_aggregation_rules_v2_1 as rules


def _load(path: str, name: str, attr: str):
    spec = importlib.util.spec_from_file_location(name, os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, attr):
        raise AttributeError(f"{path} 里没有 {attr}")
    return mod


def configure(rules_path: str | None = None, engine_path: str | None = None) -> None:
    """按路径换规则 / 引擎；加载失败只告警，继续用当前的那份。"""
    global rules, engine
    for path, attr, name in ((rules_path, "RULES", "_pv_weather_rules"),
                             (engine_path, "aggregate_features", "_pv_weather_engine")):
        if not path:
            continue
        try:
            mod = _load(path, name, attr)
        except Exception as e:                               # noqa: BLE001
            print(f"  [warn] 聚合{'规则' if attr == 'RULES' else '引擎'} {path} 加载失败 ({type(e).__name__}: {e}) -> 继续用 "
                  f"{(rules if attr == 'RULES' else engine).__name__}")
            continue
        if attr == "RULES":
            rules = mod
        else:
            engine = mod
        print(f"  [aggregation] {attr} <- {path}")


def source_fields() -> set[str]:
    """超短期按当前规则选择原始列，避免另维护一份字段清单。"""
    return {field["field"] for rule in rules.RULES for field in rule["input_cols"]["fields"]}


def output_fields() -> list[str]:
    """聚合后能画的字段（历史列名；预测列是同名加 _predict）。"""
    return list(dict.fromkeys(rule["agg_output_col"].removesuffix("_predict") for rule in rules.RULES))


def rule_fields(rule: dict) -> list[str]:
    return [f["field"] for f in (rule.get("input_cols") or {}).get("fields", []) if isinstance(f, dict) and "field" in f]


def combine(series: dict, rule: dict) -> pd.Series:
    """用当前引擎把一条规则作用在已取出的逐时刻序列上（回测各气象源组的 general_* 线）。
    series = {字段: Series}；缺的字段由规则的 missing / min_valid 处理。失败只告警，返回空。"""
    have = {k: v for k, v in series.items() if v is not None and not v.empty}
    if not have:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    df = pd.concat(have, axis=1).sort_index()
    df = df[~df.index.duplicated()]
    try:
        out = engine.aggregate_features(df, [rule])[rule["agg_output_col"]]
    except Exception as e:                                   # noqa: BLE001
        print(f"  [warn] backtest {rule.get('agg_output_col')}: {type(e).__name__}: {e}")
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return pd.to_numeric(out, errors="coerce").astype(float).dropna()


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
                except Exception as err:                     # noqa: BLE001 —— 一行一条规则出错只把该格置空
                    print(f"  [warn] weather row {i}, {rule['agg_output_col']}: {err}")
                    part[rule['agg_output_col']] = np.nan
            parts.append(part)
        return pd.concat(parts) if parts else df
