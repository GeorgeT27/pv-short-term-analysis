"""回测重推的输入：线上当时存下的轨迹（ds_trajectory_input），以及各组气象源在不在、全不全的检查。

轨迹可能被线上重跑刷新，同一次起报会有多份 <起报>_<写入时刻>.parquet；一律取第一份（最早写入 = 线上当时）。
线上文件只读：复制进沙箱后再给 multi_infer 用。
"""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np

from .backtest_rules import target_rules

INPUT_TABLE = "ds_trajectory_input"


# ------------------------------------------------------------------ 轨迹文件
def input_dir(base: str, area: str, predict_type: str, day: str) -> str:
    return os.path.join(base, INPUT_TABLE, f"area={area}", f"predict_type={predict_type}", f"date={day}")


def input_files(base: str, area: str, predict_type: str, rt) -> list[str]:
    """某次起报的全部轨迹文件，按写入时刻升序（文件名后半段就是写入时刻）；area 可以是 '*'。"""
    pattern = os.path.join(input_dir(base, area, predict_type, f"{rt:%Y-%m-%d}"), f"{rt:%Y%m%d%H%M}_*.parquet")
    return sorted(glob.glob(pattern), key=os.path.basename)


def place_input(src: str, sandbox: str, area: str, predict_type: str, rt) -> str:
    """把 src 复制进沙箱，并清掉沙箱里同一次起报的其他文件：handle() 读的是排序后的最后一份，只能留这一份。"""
    folder = input_dir(sandbox, area, predict_type, f"{rt:%Y-%m-%d}")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(src))
    tmp = f"{dest}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    for old in input_files(sandbox, area, predict_type, rt):
        if old != dest:
            os.unlink(old)
    return dest


# ------------------------------------------------------------------ 气象源检查
class SourceError(RuntimeError):
    """气象源缺失，推理没有意义（线上代码会静默改用不看气象的兜底模型）。"""


def _points(cell) -> tuple[int, int]:
    """(有效点数, 序列长度)；不是序列（None / NaN）-> (0, 0)。"""
    if not isinstance(cell, (list, tuple, np.ndarray)):
        return 0, 0
    a = np.asarray(cell, dtype=float).ravel()
    return int(np.isfinite(a).sum()), len(a)


def _column_stats(df, col: str) -> dict:
    pts = [_points(v) for v in df[col]]
    values = [np.asarray(v, dtype=float).ravel() for v, (ok, _) in zip(df[col], pts) if ok]
    return {"stations": len(pts), "complete": sum(ok == n > 0 for ok, n in pts),
            "min_points": min((ok for ok, _ in pts), default=0), "length": max((n for _, n in pts), default=0),
            "mean": round(float(np.nanmean(np.concatenate(values))), 2) if values else None}


def _has_source(field: str, rules: list, columns, seen=()) -> bool:
    """轨迹里能不能得到 field：本身就是一列，或由别的规则（可以多层）从已有的列聚合出来（如 solar_southern_GHI 来自格点列）。"""
    if field in columns:
        return True
    rule = next((r for r in rules if r.get("agg_output_col") == field), None)
    return bool(rule) and field not in seen and any(_has_source(f["field"], rules, columns, (*seen, field))
                                                    for f in rule["input_cols"]["fields"])


def missing_sources(columns, rules: list) -> dict:
    """{目标列: 轨迹里没有的源字段}，只列有缺的。"""
    out = {}
    for r in target_rules(rules):
        gone = [f["field"] for f in r["input_cols"]["fields"] if not _has_source(f["field"], rules, columns)]
        if gone:
            out[r["agg_output_col"]] = gone
    return out


def require_columns(columns, rules: list, chosen=()):
    """跑模型之前就停：换过气象的目标列（chosen）少任何一个所选的源，或任一目标列一个源都没有。
    多源组少一个源也算失败：否则标着 "ec+gdfs" 的线其实只有 gdfs。"""
    fields = {r["agg_output_col"]: r["input_cols"]["fields"] for r in target_rules(rules)}
    dead = {c: gone for c, gone in missing_sources(columns, rules).items() if c in chosen or len(gone) == len(fields[c])}
    if dead:
        raise SourceError("线上轨迹里没有这些气象源字段：" + "；".join(f"{c} 需要 {f}" for c, f in dead.items()))


def require_complete(report: dict, chosen=()):
    """同上，但看数值：所选的某个源没有一个站是完整的，或没有一个站的 general_* 全部完整。"""
    bad = {c: [f for f, s in t["sources"].items() if not (s and s["complete"])] for c, t in report["targets"].items()}
    picked = {c: f for c, f in bad.items() if c in chosen and f}
    if picked:
        raise SourceError("所选气象源没有一个站是完整的（全空或有缺口）：" + "；".join(f"{c} <- {f}" for c, f in picked.items()))
    if not report["usable"]:
        raise SourceError("没有一个站的 general_* 是完整的；没有一个站完整的源：" + (str({c: f for c, f in bad.items() if f} or "无")))


def check_sources(columns, agg, rules: list) -> dict:
    """columns = 轨迹原有的列，agg = 聚合后的表（模型吃进去的）。-> {"targets": {目标列: {...}}, "stations", "usable"}。
    usable = 四条 general_* 全部没有缺口的站数；其余的站线上代码会判为异常、改用不看气象的兜底模型。"""
    missing = missing_sources(columns, rules)
    targets, whole = {}, np.ones(len(agg), dtype=bool)
    for r in target_rules(rules):
        col = r["agg_output_col"]
        fields = {f["field"]: None if f["field"] in missing.get(col, []) else _column_stats(agg, f["field"])
                  for f in r["input_cols"]["fields"]}
        targets[col] = {**_column_stats(agg, col), "sources": fields}
        whole &= np.array([ok == n > 0 for ok, n in map(_points, agg[col])], dtype=bool)
    return {"targets": targets, "stations": len(agg), "usable": int(whole.sum())}


def _describe(s: dict | None) -> str:
    if s is None:
        return "缺列"
    if s["mean"] is None:
        return "全空"
    text = f"{s['complete']}/{s['stations']} 站完整"
    return text if s["complete"] == s["stations"] else f"{text}，最少 {s['min_points']}/{s['length']} 点"


def report_lines(report: dict) -> list[str]:
    """检查结果的日志文字，每个目标列一段：聚合后的情况，再逐个列出源字段。"""
    out = []
    for col, t in report["targets"].items():
        out.append(f"{col}: {_describe(t)}，{t['length']} 点，均值 {t['mean']}")
        out += [f"    <- {name}: {_describe(s)}" for name, s in t["sources"].items()]
    bad = report["stations"] - report["usable"]
    out.append(f"气象完整、能正常推理的站: {report['usable']}/{report['stations']}"
               + (f"；[warn] 其余 {bad} 站会走不看气象的兜底模型，换气象对它们不起作用" if bad else ""))
    return out
