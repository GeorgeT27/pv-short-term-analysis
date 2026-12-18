"""分析侧读回测重推（backtest_infer.py）的产物：meta、回测重建的 input、各组的预测。只读，不依赖推理环境。

目录（--backtest-root 即 runner 的 --out）：
  meta/<short|ultra_short>_<YYYYMMDD>.json                       组顺序、每次起报每组状态、area
  input/ds_trajectory_input/area=…/predict_type=…/date=D/       回测重建的 input（与线上同格式，按本项目规则聚合后画）
  group=<组>/ds_trajectory_pred_<type>_{station,prov}/…/date=D/  各组预测（与线上 ds 预测同格式）
任何一步读不到只 [warn] 并少画对应的线，返回 None / 空，不影响线上部分。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import pandas as pd

from .input_table import col_series, load_input, station_rows
from .panel_data import BT_POWER_COL, Backtest
from .weather_aggregation import rule_fields
from .predict_ds import load_short_predictions
from .ultra import apply_night_zero, lead1_series, lead_average, load_ultra_history, load_ultra_inputs, load_ultra_predictions

EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def meta_path(root: str, predict_type: str, D) -> str:
    return os.path.join(root, "meta", f"{predict_type}_{pd.Timestamp(D):%Y%m%d}.json")


def load_meta(root: str, predict_type: str, D) -> dict | None:
    path = meta_path(root, predict_type, D)
    if not os.path.isfile(path):
        print(f"  [warn] [backtest] {path} 不存在（这天没跑回测重推）-> 不画回测线")
        return None
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        print(f"  [warn] [backtest] {path} 读不了 ({type(e).__name__}: {e}) -> 不画回测线")
        return None
    return meta if isinstance(meta, dict) else None


def ok_groups(meta: dict, times: list[str] | None = None) -> list[str]:
    """按 meta 的组顺序，返回至少有一次起报成功的组（times 给出时只看这些起报 HH:MM）。"""
    runs = {k: v for k, v in (meta.get("runs") or {}).items() if times is None or k in times}
    order = list(meta.get("group_order") or meta.get("groups") or [])
    if times is not None and not runs:
        print(f"  [warn] [backtest] meta 里没有起报 {times} 的记录（实际有 {sorted(meta.get('runs') or {})}）-> 不画回测预测")
        return []
    good = [g for g in order if any(isinstance(r, dict) and r.get(g) == "ok" for r in runs.values())]
    bad = [g for g in order if g not in good]
    if bad:
        print(f"  [warn] [backtest] 组 {bad} 没有成功的起报 -> 不画")
    return good


def table_dir(root: str, table: str, area: str, predict_type: str, D, group: str | None = None) -> str:
    base = os.path.join(root, f"group={group}") if group else os.path.join(root, "input")
    return os.path.join(base, table, f"area={area}", f"predict_type={predict_type}", f"date={pd.Timestamp(D):%Y-%m-%d}")


DEFAULT_AREA = "province_guangxi_solar"
SHORT_ISSUE = "10:00"                                    # 短期回测只看 10:00 起报（与 backtest_runner.SHORT_ISSUE 一致）


def _area(meta: dict) -> str:
    return str(meta.get("area") or DEFAULT_AREA)


def group_rules(meta: dict, groups: list[str]) -> dict:
    """{组: [目标规则]}：runner 记下的每组实际用的 general_* 规则，分析侧据此给每组算自己的气象线。"""
    defs = meta.get("groups") if isinstance(meta.get("groups"), dict) else {}
    return {g: [r for r in (defs.get(g) or {}).get("rules") or [] if isinstance(r, dict)] for g in groups}


def rule_fields_all(rules: dict, side: str | None = None) -> set[str]:
    """各组目标规则用到的源字段（side="future" 只要 *_predict 规则的）。"""
    out = set()
    for rs in rules.values():
        for r in rs:
            if side is None or str(r.get("agg_output_col", "")).endswith("_predict") == (side == "future"):
                out.update(rule_fields(r))
    return out


# ------------------------------------------------------------------ 短期
@dataclass
class ShortBacktest:
    inp: pd.DataFrame | None
    preds: dict = field(default_factory=dict)        # {组: {站: {模型: Series}}}
    rules: dict = field(default_factory=dict)        # {组: [目标规则]}

    def for_station(self, st) -> Backtest:
        rows = station_rows(self.inp, st) if self.inp is not None else None

        def fetch(col, side):
            return col_series(rows, col.name, side) if rows is not None else EMPTY

        return Backtest(fetch, {g: p[str(st)] for g, p in self.preds.items() if p.get(str(st))}, self.rules)


def load_short_backtest(root: str, D, pred_models=None) -> ShortBacktest | None:
    meta = load_meta(root, "short", D)
    if meta is None:
        return None
    area = _area(meta)
    groups = ok_groups(meta, [SHORT_ISSUE])
    inp = load_input(table_dir(root, "ds_trajectory_input", area, "short", D), tag="backtest-input")
    preds = {}
    for g in groups:
        p = load_short_predictions([table_dir(root, f"ds_trajectory_pred_short_{k}", area, "short", D, g)
                                    for k in ("station", "prov")], D, pred_models)
        if p:
            preds[g] = p
    if inp is None and not preds:
        print("  [warn] [backtest] 没有可用的回测 input / 预测 -> 不画回测线")
        return None
    print(f"[backtest] short {pd.Timestamp(D):%Y-%m-%d}: input {'ok' if inp is not None else '缺'}, 组 {list(preds)}")
    return ShortBacktest(inp, preds, group_rules(meta, groups))


# ------------------------------------------------------------------ 超短期
@dataclass
class UltraBacktest:
    hist: pd.DataFrame | None
    inputs: list = field(default_factory=list)       # [(起报, 聚合后 df)]，未来面板取 lead-1
    mats: dict = field(default_factory=dict)          # {组: {站: {模型: 16-lead 矩阵}}}
    D: pd.Timestamp | None = None
    start: str = "02:15"
    end: str = "19:45"
    rules: dict = field(default_factory=dict)        # {组: [目标规则]}

    def for_station(self, st) -> Backtest:
        rows = station_rows(self.hist, st) if self.hist is not None else None

        def fetch(col, side):
            if side == "hist":
                return col_series(rows, col.name, "hist") if rows is not None else EMPTY
            return lead1_series(self.inputs, st, col.name)

        models = {}
        for g, per_st in self.mats.items():
            mats = per_st.get(str(st)) or {}
            lines = {m: lead_average(apply_night_zero(mat, self.D, self.start, self.end, preserve_missing=False)).dropna()
                     for m, mat in mats.items()}
            if lines:
                models[g] = lines
        return Backtest(fetch, models, self.rules)


def load_ultra_backtest(root: str, D, stations, start: str = "02:15", end: str = "19:45",
                        hist_columns=None, future_columns=None, keep=None, pred_models=None) -> UltraBacktest | None:
    meta = load_meta(root, "ultra_short", D)
    if meta is None:
        return None
    area = _area(meta)
    groups = ok_groups(meta)
    rules = group_rules(meta, groups)
    in_dir = table_dir(root, "ds_trajectory_input", area, "ultra_short", D)
    inputs, hist = [], None
    if os.path.isdir(in_dir):
        fut = rule_fields_all(rules, "future")               # 各组 general_*_predict 的源字段也要留下（lead-1）
        inputs = load_ultra_inputs(in_dir, D, start, end,
                                   columns=None if future_columns is None else sorted(set(future_columns) | fut),
                                   keep=None if keep is None else list(dict.fromkeys([*keep, *sorted(fut)])))
        cols = None if hist_columns is None else sorted(set(hist_columns) | {BT_POWER_COL} | rule_fields_all(rules, "hist"))
        hist = load_ultra_history(in_dir, D, stations, start, end, columns=cols)
    else:
        print(f"  [warn] [backtest] 回测 input 目录 {in_dir} 不存在 -> 只画回测预测")
    mats = {}
    for g in groups:
        m = load_ultra_predictions([table_dir(root, f"ds_trajectory_pred_ultra_short_{k}", area, "ultra_short", D, g)
                                    for k in ("station", "prov")], D, start, end, pred_models)
        if m:
            mats[g] = m
    if not inputs and not mats:
        print("  [warn] [backtest] 没有可用的回测 input / 预测 -> 不画回测线")
        return None
    print(f"[backtest] ultra {pd.Timestamp(D):%Y-%m-%d}: input 起报 {len(inputs)} 份, 组 {list(mats)}")
    return UltraBacktest(hist if hist is not None and not hist.empty else None, inputs, mats,
                         pd.Timestamp(D).normalize(), start, end, rules)
