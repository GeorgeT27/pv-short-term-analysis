"""按 panels.py 的配置给一个站取出每个面板要画的线。取数方式由调用方的 fetch 决定（短期 / 超短期不同）。

有回测重推（backtest）数据时，原线标 variant="online"，回测线 variant="backtest"：
  - 聚合目标列（general_GHI / general_TEMP 及 _predict）：每个气象源组一条（group=组名，baseline 在前），
    按该组的规则（meta.json 里的 groups.<组>.rules）对回测 input 的源字段重新聚合；
  - 其他 input 列（单个气象源等协变量）：一条同色虚线（group=None，aux=True，线上后来刷新过轨迹时才与 online 不同；PNG 不画）；
  - Power 历史面板加 observe_power_repaired 的回测线；预测面板每组每个模型一条回测线。
回测线只画不打分：打分、舰队、CSV 只看 variant != "backtest" 的线。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .backtest_rules import BASELINE
from .panels import GHI_REAL, POWER, Col, Models, Panel
from . import weather_aggregation

ONLINE, BACKTEST = "online", "backtest"
BT_POWER_COL = "observe_power_repaired"           # 回测的历史功率（模型实际吃进去的那一列）
ENSEMBLE_COL = "observe_power_predict_update"     # 编排的集成列
# PNG 的回测组颜色；网页按气象源配色，见 report_v2.html 的 cfCol
BT_COLORS = ("#000000", "#0b7285", "#e8590c", "#c2255c", "#5c940d", "#5f3dc4", "#868e96", "#a61e4d")
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


@dataclass
class Line:
    label: str
    series: pd.Series
    role: str                  # "line" | "pred" | "truth" | "model" | "metric_model"
    color: str | None = None
    ls: str = "-"
    variant: str | None = None  # None（没有回测数据）| "online" | "backtest"
    group: str | None = None    # 回测线的气象源组（baseline = 规则不变）
    aux: bool = False           # 回测的协变量线：网页里可开，PNG 不画

    @property
    def display(self) -> str:
        if self.variant == BACKTEST:
            return f"{self.label} (backtest{' ' + self.group if self.group else ''})"
        return f"{self.label} (online)" if self.variant == ONLINE else self.label

    @property
    def is_model(self) -> bool:
        return self.role in ("model", "metric_model")


@dataclass
class PanelData:
    panel: Panel
    lines: list
    note: str = ""


@dataclass
class Backtest:
    """一个站的回测数据：fetch(col, side) 取回测 input 的线；models = {组: {模型: Series}}；
    rules = {组: [目标规则]}（meta.json），用来给每组算自己的 general_* 线。"""
    fetch: Callable | None = None
    models: dict = field(default_factory=dict)
    rules: dict = field(default_factory=dict)

    @property
    def groups(self) -> list[str]:
        """组顺序：baseline 在前，其余按 meta 顺序。颜色按这个顺序分配，所有面板一致。"""
        order = list(dict.fromkeys([*self.rules, *self.models]))
        return sorted(order, key=lambda g: g != BASELINE)

    def rule(self, group: str, col: str) -> dict | None:
        return next((r for r in self.rules.get(group) or [] if isinstance(r, dict) and r.get("agg_output_col") == col), None)


def group_color(i: int) -> str:
    return BT_COLORS[i % len(BT_COLORS)]


def png_visible(line: Line) -> bool:
    """PNG 里回测模型线只画打分模型与集成列、不画协变量的回测线（网页里全部都有，可开关）。"""
    if line.variant != BACKTEST:
        return True
    if line.aux:
        return False
    return not (line.is_model and line.role != "metric_model" and line.label != ENSEMBLE_COL)


def _safe(fetch, col, side) -> pd.Series:
    try:
        s = fetch(col, side) if fetch else None
    except Exception as e:                                   # noqa: BLE001 —— 回测线取不到只少一条线
        print(f"  [warn] backtest line {col.name}: {type(e).__name__}: {e}")
        s = None
    return s if s is not None else EMPTY


_WARNED: set = set()                                     # 每个进程（一次分析）同一问题只提示一次


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg)


def _bt_inputs(backtest: Backtest, item: Col, side: str) -> list[Line]:
    """一个 input 列的回测线：聚合目标列每组一条（按该组规则重新聚合），其他列一条协变量虚线。"""
    label = item.label or item.name
    groups = backtest.groups
    if not any(backtest.rule(g, item.name) for g in groups):
        return [Line(label, _safe(backtest.fetch, item, side), item.role, item.color, "--", BACKTEST, aux=True)]
    out = []
    for gi, g in enumerate(groups):
        rule = backtest.rule(g, item.name)
        if rule is None:
            if g != BASELINE:
                _warn_once((g, item.name, "no-rule"),
                           f"  [warn] backtest 组 {g} 没有 {item.name} 的规则记录 -> 这组不画 {label}")
                continue
            s = _safe(backtest.fetch, item, side)            # 没记录规则的 baseline：就是回测 input 本身
        else:
            fields = weather_aggregation.rule_fields(rule)
            got = {f: _safe(backtest.fetch, Col(f), side) for f in fields}
            missing = [f for f, v in got.items() if v.empty]
            if missing:
                _warn_once((g, item.name, tuple(missing)),
                           f"  [warn] [backtest] 组 {g} 的 {item.name}：回测 input 里没有 {missing}（分析侧规则没生成？"
                           f"可设 WEATHER_RULES_* 指向线上规则）-> 只用其余字段聚合")
            s = weather_aggregation.combine(got, rule)
        out.append(Line(label, s, item.role, group_color(gi), "--", BACKTEST, g))
    return out


def _bt_models(backtest: Backtest, metric) -> list[Line]:
    out = []
    for gi, g in enumerate(backtest.groups):
        for m, s in (backtest.models.get(g) or {}).items():
            ls = "--" if m == metric else (":" if m == ENSEMBLE_COL else "-.")
            out.append(Line(m, s, "metric_model" if m == metric else "model", group_color(gi), ls, BACKTEST, g))
    return out


def build_panels(panels, fetch, models: dict, metric: str | None, backtest: Backtest | None = None) -> list[PanelData]:
    """fetch(col: Col, side: str) -> pd.Series（缺就给空 Series）；models = {模型: Series}；backtest 可选。"""
    variant = ONLINE if backtest is not None else None
    out = []
    for p in panels:
        lines = []
        for item in p.lines:
            if isinstance(item, Models):
                for m, s in models.items():
                    lines.append(Line(m, s, "metric_model" if m == metric else "model", variant=variant))
                if backtest is not None:
                    lines += _bt_models(backtest, metric)
            elif isinstance(item, Col):
                s = fetch(item, p.side)
                if item.source == GHI_REAL and not _nonempty(s):       # 缺文件、缺站：不留一条空线
                    continue
                if item.source == GHI_REAL and p.side == "hist":       # 和输入里的历史一样长
                    idx = [line.series.index for line in online_lines(lines) if _nonempty(line.series)]
                    if idx:
                        s = s[(s.index >= min(i.min() for i in idx)) & (s.index <= max(i.max() for i in idx))]
                online = item.source == "input"
                lines.append(Line(item.label or item.name, s if s is not None else EMPTY, item.role, item.color, item.ls,
                                  variant if online else None))
                if backtest is not None and online and p.row != POWER:
                    lines += _bt_inputs(backtest, item, p.side)
        if backtest is not None and p.row == POWER and p.side == "hist":
            color = next((c.color for c in p.lines if isinstance(c, Col) and c.name == BT_POWER_COL), None)
            lines.append(Line(BT_POWER_COL, _safe(backtest.fetch, Col(BT_POWER_COL), "hist"), "line", color, "--", BACKTEST))
        out.append(PanelData(p, lines))
    return out


def build_panels_or_skip_backtest(panels, fetch, models: dict, metric: str | None, backtest: Backtest | None,
                                  warn_prefix: str) -> list[PanelData]:
    """build_panels；回测数据有问题导致出错时打 [warn] 并去掉回测线重建，回测问题不算该站失败。"""
    if backtest is None:
        return build_panels(panels, fetch, models, metric)
    try:
        return build_panels(panels, fetch, models, metric, backtest)
    except Exception as e:                                   # noqa: BLE001 —— 回测只画不打分，出错只少画
        print(f"{warn_prefix}: backtest lines skipped ({type(e).__name__}: {e})")
        return build_panels(panels, fetch, models, metric)


def online_lines(lines) -> list[Line]:
    return [line for line in lines if line.variant != BACKTEST]


def _nonempty(s: pd.Series) -> bool:
    return s is not None and not s.empty and bool(np.isfinite(s.to_numpy(float)).any())


def has_data(panels) -> bool:
    """有线上数据才算有数据：只有回测线或只有实测 GHI 的站照样按“无数据”跳过。"""
    return any(_nonempty(line.series) for panel in panels for line in online_lines(panel.lines)
               if line.label != GHI_REAL)


def find(panel_data, row: str, side: str) -> PanelData | None:
    return next((p for p in panel_data if p.panel.row == row and p.panel.side == side), None)
