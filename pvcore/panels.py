"""每站组合图的面板配置。画哪些字段由 --plot-fields 决定（日常在 start_daily.sh 的 PLOT_FIELDS 里改），这里只放解析与缺省值。

一行图 = 同一个 row 名的两个 Panel：side="hist"（左，历史到起报时刻）与 side="future"（右，未来窗口）。
字段只写历史列名 X，右图自动用 X_predict。X 可以是聚合规则的输出（agg_output_col），也可以是 input 里的原始列。
Col.source：
  "input"          input 表的 list 列（hist 面板反向展开，future 面板正向展开；超短期 future 取各次起报 lead-1）
  "power_truth"    南网宽表功率真值（--hist-root）
  "ghi_real"       场站实测 GHI（--ghi-real-root），只加在 GHI 图的右侧
Col.role："line" 历史线 / "pred" 预测线 / "truth" 真值线，只影响线型与颜色。
Models() 展开成预测表里的全部模型线（--pred-models 可筛选），打分模型画红色。
"""
from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass, replace

MAIN_COLOR = "#d62728"                             # 每行第一个字段、打分模型
CYCLE = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f")
POWER = "Power"
DEFAULT_FIELDS = {"GHI": ("general_GHI",), "TEMP": ("general_TEMP",),
                  POWER: ("observe_power_repaired", "final_power", "observe_power")}


def line_color(i: int) -> str:
    """第 i 条辅助线的颜色；用完固定色再按色相生成，同一张图里不重复。"""
    if i < len(CYCLE):
        return CYCLE[i]
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.55 + 0.4 * (i % 2), 0.45 + 0.2 * (i % 3))
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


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


def parse_plot_fields(spec: str | None) -> dict[str, tuple[str, ...]]:
    """'GHI = a, b' 每行（或用 ; 隔开）一张图；# 之后是注释；空 = 缺省字段。写法有误抛 ValueError。"""
    rows: dict[str, list[str]] = {}
    text = (spec or "").replace("；", ";").replace("，", ",").replace("＝", "=")
    for line in text.splitlines():
        for part in line.split("#", 1)[0].split(";"):
            if not part.strip():
                continue
            row, eq, names = part.partition("=")
            row = POWER if row.strip().lower() == POWER.lower() else row.strip()
            fields = [n.strip().removesuffix("_predict") for n in names.split(",") if n.strip()]
            if not eq or not row or not fields:
                raise ValueError(f"画图字段写法应为“图名 = 字段1, 字段2”，收到：{part.strip()!r}")
            if any(len(n.split()) > 1 for n in fields):
                raise ValueError(f"字段之间要用逗号隔开，收到：{part.strip()!r}")
            rows[row] = list(dict.fromkeys(rows.get(row, []) + fields))
    if not rows:
        return dict(DEFAULT_FIELDS)
    power = rows.pop(POWER, DEFAULT_FIELDS[POWER])
    return {**{k: tuple(v) for k, v in rows.items()}, POWER: tuple(power)}


def make_panels(spec: str | None = None) -> tuple[Panel, ...]:
    """每个气象图左历史 X、右预测 X_predict，同一字段两边同色；Power 固定在最后，右图是模型线与真值。"""
    out = []
    for row, names in parse_plot_fields(spec).items():
        if row == POWER:
            out += [Panel(POWER, "hist", tuple(Col(n) for n in names)),
                    Panel(POWER, "future", (Models(), Col("power truth", source="power_truth", role="truth")))]
            continue
        colors = [MAIN_COLOR] + [line_color(i) for i in range(len(names) - 1)]
        out += [Panel(row, "hist", tuple(Col(n, color=c) for n, c in zip(names, colors))),
                Panel(row, "future", tuple(Col(f"{n}_predict", role="pred", color=c) for n, c in zip(names, colors)))]
    return tuple(out)


GHI_REAL = "ghi_real"                              # 实测 GHI 的线名；网页显示成“实测”


def with_ghi_real(panels: tuple[Panel, ...]) -> tuple[Panel, ...]:
    """给 GHI 图（图名是 GHI，或画了名字带 GHI 的字段）的右侧加一条实测线。"""
    def is_ghi(p):
        return p.row != POWER and p.side == "future" and (
            p.row.upper() == "GHI" or any("GHI" in c.name.upper() for c in p.lines if isinstance(c, Col)))
    return tuple(replace(p, lines=p.lines + (Col(GHI_REAL, source=GHI_REAL, role="truth"),)) if is_ghi(p) else p
                 for p in panels)


def panels_arg(spec: str) -> tuple[Panel, ...]:
    """argparse 的 type：写法有误时直接报出原因。"""
    try:
        return make_panels(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def input_fields(panels: tuple[Panel, ...], side: str | None = None) -> list[str]:
    """面板要从 input 取的列名，去重、保持顺序。"""
    return list(dict.fromkeys(c.name for p in panels if side in (None, p.side) for c in p.lines
                              if isinstance(c, Col) and c.source == "input"))


def warn_missing(panels: tuple[Panel, ...], hist_columns, future_columns, choices: list[str]) -> list[str]:
    """选了但 input 没有的列：照常运行，图上是 no data，这里告诉用户是哪一列。缺省的历史功率列有缺是常态，不提示。"""
    asked = tuple(p for p in panels if p not in DEFAULT_PANELS or p.row != POWER)
    missing = [n for side, cols in (("hist", hist_columns), ("future", future_columns))
               for n in input_fields(asked, side) if n not in set(cols)]
    if missing:
        print(f"  [warn] 画图字段不在 input 里，图上会是空的：{', '.join(missing)}")
        print(f"         聚合生成的可选字段：{', '.join(choices)}；input 里的原始列也可以直接写")
    return missing


DEFAULT_PANELS = make_panels()


def row_names(panels) -> list[str]:
    out = []
    for p in panels:
        if p.row not in out:
            out.append(p.row)
    return out
