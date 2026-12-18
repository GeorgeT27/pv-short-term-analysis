"""按 panels.py 的配置给一个站取出每个面板要画的线。取数方式由调用方的 fetch 决定（短期 / 超短期不同）。

有回测重推（backtest）数据时，每条 input 线旁加一条同色虚线（同名，variant="backtest"），原线标 variant="online"；
Power 历史面板加 observe_power_repaired 的回测线；预测面板每组每个模型一条回测线（group=组名）。
回测线只画不打分：打分、舰队、CSV 只看 variant != "backtest" 的线。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .panels import POWER, Col, Models, Panel

ONLINE, BACKTEST = "online", "backtest"
BT_POWER_COL = "observe_power_repaired"           # 回测的历史功率（模型实际吃进去的那一列）
ENSEMBLE_COL = "observe_power_predict_update"     # 编排的集成列
BT_COLORS = ("#000000", "#6a3d9a", "#b15928", "#1b9e77", "#e7298a", "#66a61e", "#a6761d", "#666666")
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


@dataclass
class Line:
    label: str
    series: pd.Series
    role: str                  # "line" | "pred" | "truth" | "model" | "metric_model"
    color: str | None = None
    ls: str = "-"
    variant: str | None = None  # None（没有回测数据）| "online" | "backtest"
    group: str | None = None    # 回测模型线的气象源组

    @property
    def display(self) -> str:
        if self.variant == BACKTEST:
            return f"{self.label} (backtest{' @' + self.group if self.group else ''})"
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
    """一个站的回测数据：fetch(col, side) 取回测 input 的线；models = {组: {模型: Series}}。"""
    fetch: Callable | None = None
    models: dict = field(default_factory=dict)


def group_color(i: int) -> str:
    return BT_COLORS[i % len(BT_COLORS)]


def png_visible(line: Line) -> bool:
    """PNG 里回测模型线只画打分模型与集成列（网页里全部都有，可开关）。"""
    return not (line.variant == BACKTEST and line.is_model and line.role != "metric_model" and line.label != ENSEMBLE_COL)


def _safe(fetch, col, side) -> pd.Series:
    try:
        s = fetch(col, side) if fetch else None
    except Exception as e:                                   # noqa: BLE001 —— 回测线取不到只少一条线
        print(f"  [warn] backtest line {col.name}: {type(e).__name__}: {e}")
        s = None
    return s if s is not None else EMPTY


def _bt_models(backtest: Backtest, metric) -> list[Line]:
    out = []
    for gi, (g, models) in enumerate(backtest.models.items()):
        for m, s in models.items():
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
                online = item.source == "input"
                lines.append(Line(item.label or item.name, s if s is not None else EMPTY, item.role, item.color, item.ls,
                                  variant if online else None))
                if backtest is not None and online and p.row != POWER:
                    lines.append(Line(item.label or item.name, _safe(backtest.fetch, item, p.side), item.role,
                                      item.color, "--", BACKTEST))
        if backtest is not None and p.row == POWER and p.side == "hist":
            color = next((c.color for c in p.lines if isinstance(c, Col) and c.name == BT_POWER_COL), None)
            lines.append(Line(BT_POWER_COL, _safe(backtest.fetch, Col(BT_POWER_COL), "hist"), "line", color, "--", BACKTEST))
        out.append(PanelData(p, lines))
    return out


def online_lines(lines) -> list[Line]:
    return [l for l in lines if l.variant != BACKTEST]


def _nonempty(s: pd.Series) -> bool:
    return s is not None and not s.empty and bool(np.isfinite(s.to_numpy(float)).any())


def has_data(panels) -> bool:
    return any(_nonempty(line.series) for panel in panels for line in panel.lines)


def find(panel_data, row: str, side: str) -> PanelData | None:
    return next((p for p in panel_data if p.panel.row == row and p.panel.side == side), None)
