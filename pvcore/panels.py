"""每站组合图的面板配置 —— 改图只改这里。

一行图 = 同一个 row 名的两个 Panel：side="hist"（左，历史到起报时刻）与 side="future"（右，未来窗口）。
  - 给 GHI 图多画一个字段：在对应 Panel 的 lines 里加一个 Col("字段名")。
  - 加一行新图：再加两个 Panel(row="新名字", ...)，网格行数自动跟着变。
  - 要画的是聚合后的新字段：先在 pvcore/weather_aggregation_rules_v2_1.py 的 RULES 里加规则，再在这里引用 agg_output_col。
Col.source：
  "input"          input 表的 list 列（hist 面板反向展开，future 面板正向展开；超短期 future 取各次起报 lead-1）
  "covariate_real" --covariate-real 旧格式 input 的 GHI_real_future
  "power_truth"    南网宽表功率真值（--hist-root）
Col.role："truth" 与 "pred" 同在一个 future 面板 -> 自动算 RMSE（Power 行走功率指标，另算）。
Models() 展开成预测表里的全部模型线（--pred-models 可筛选），打分模型画红色。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Col:
    name: str = ""
    source: str = "input"
    role: str = "line"
    label: str | None = None
    color: str | None = None
    ls: str = "-"


@dataclass(frozen=True)
class Models:
    pass


@dataclass(frozen=True)
class Panel:
    row: str
    side: str
    lines: tuple


SHORT_PANELS = (
    Panel("GHI", "hist", (Col("general_GHI"), Col("GHI_real"))),
    Panel("GHI", "future", (Col("general_GHI_predict", role="pred"),
                            Col("GHI_real_future", source="covariate_real", role="truth"))),
    Panel("TEMP", "hist", (Col("general_TEMP"),)),
    Panel("TEMP", "future", (Col("general_TEMP_predict", role="pred"),)),
    Panel("Power", "hist", (Col("observe_power_repaired"), Col("final_power"), Col("observe_power"))),
    Panel("Power", "future", (Models(), Col("power truth", source="power_truth", role="truth"))),
)

ULTRA_PANELS = SHORT_PANELS


def row_names(panels) -> list[str]:
    out = []
    for p in panels:
        if p.row not in out:
            out.append(p.row)
    return out
