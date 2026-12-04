"""按 panels.py 的配置给一个站取出每个面板要画的线。取数方式由调用方的 fetch 决定（短期 / 超短期不同）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panels import Col, Models, Panel


@dataclass
class Line:
    label: str
    series: pd.Series
    role: str                  # "line" | "pred" | "truth" | "model" | "metric_model"
    color: str | None = None
    ls: str = "-"


@dataclass
class PanelData:
    panel: Panel
    lines: list
    note: str = ""


def build_panels(panels, fetch, models: dict, metric_model: str | None) -> list[PanelData]:
    """fetch(col: Col, side: str) -> pd.Series（缺就给空 Series）；models = {模型: Series}。"""
    out = []
    for p in panels:
        lines = []
        for item in p.lines:
            if isinstance(item, Models):
                for m, s in models.items():
                    lines.append(Line(m, s, "metric_model" if m == metric_model else "model"))
            elif isinstance(item, Col):
                s = fetch(item, p.side)
                lines.append(Line(item.label or item.name, s if s is not None else pd.Series(dtype=float, index=pd.DatetimeIndex([])),
                                  item.role, item.color, item.ls))
        out.append(PanelData(p, lines))
    return out


def _nonempty(s: pd.Series) -> bool:
    return s is not None and not s.empty and bool(np.isfinite(s.to_numpy(float)).any())


def has_data(panels) -> bool:
    return any(_nonempty(line.series) for panel in panels for line in panel.lines)


def scored_pair(pd_: PanelData):
    """面板里有非空预测（pred / metric_model）与非空真值时返回 (pred, truth)，否则 None。"""
    pred = next((l.series for l in pd_.lines if l.role in ("pred", "metric_model") and _nonempty(l.series)), None)
    truth = next((l.series for l in pd_.lines if l.role == "truth" and _nonempty(l.series)), None)
    return None if pred is None or truth is None else (pred, truth)


def find(panel_data, row: str, side: str) -> PanelData | None:
    return next((p for p in panel_data if p.panel.row == row and p.panel.side == side), None)
