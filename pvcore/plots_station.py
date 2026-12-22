"""每站组合图：行 = panels 配置里的 row，左列 hist、右列 future。

每条线先放到本面板 x 范围的完整 15min 网格上（缺口留 NaN -> 断线，不填 0），空线只进图例写 (no data)，
整个面板一条线都没有就写 no data。画图失败只告警，不影响其余站。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .panel_data import BACKTEST, png_visible
from .panels import MAIN_COLOR, line_color, row_names
from .plotting import _cn_font, fmt_time_axis

STEP = pd.Timedelta(minutes=15)
TRUTH_COLOR = "#1f77b4"
BAND_COLOR = "#ff7f0e"


def _on_grid(s: pd.Series, t0, t1) -> pd.Series:
    """s 放到 [t0, t1] 的完整 15min 网格上，缺的点 NaN。"""
    grid = pd.date_range(pd.Timestamp(t0).floor("15min"), pd.Timestamp(t1), freq=STEP)
    return s[~s.index.duplicated()].reindex(grid)


def _has(s) -> bool:
    return s is not None and not s.empty and bool(np.isfinite(s.to_numpy(float)).any())


def _draw(ax, pdata, x_range, bands, tick_hours):
    p = pdata.panel
    title = f"{p.row} ({p.side})" + (f"   {pdata.note}" if pdata.note else "")
    if not any(_has(line.series) for line in pdata.lines):
        ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=18, color="#999999",
                transform=ax.transAxes)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        return
    if x_range is None:
        idx = [line.series.index for line in pdata.lines if _has(line.series)]
        x_range = (min(i.min() for i in idx), max(i.max() for i in idx))
    for b0, b1 in bands:
        ax.axvspan(pd.Timestamp(b0), pd.Timestamp(b1), color=BAND_COLOR, alpha=0.12, lw=0, zorder=0)
    k, seen = 0, {}
    for line in (line for line in pdata.lines if png_visible(line)):
        if line.color:
            color = line.color
        elif line.variant == BACKTEST and line.label in seen:      # 回测线与同名原线同色、虚线
            color = seen[line.label]
        elif line.role == "truth":
            color = TRUTH_COLOR
        elif line.role in ("metric_model", "pred"):
            color = MAIN_COLOR
        else:
            color, k = line_color(k), k + 1
        if line.variant != BACKTEST:
            seen.setdefault(line.label, color)
        lw = 1.5 if line.role in ("truth", "metric_model", "pred") else 1.1
        if not _has(line.series):
            ax.plot([], [], color=color, ls=line.ls, lw=lw, label=f"{line.display} (no data)")
            continue
        g = _on_grid(line.series, *x_range)
        ax.plot(g.index, g.to_numpy(float), color=color, ls=line.ls, lw=lw, label=line.display)
    ax.set_xlim(pd.Timestamp(x_range[0]), pd.Timestamp(x_range[1]))
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    fmt_time_axis(ax, tick_hours, pd.DatetimeIndex([x_range[0], x_range[1]]), tick_fontsize=8)


def plot_station(st, title: str, panel_data, out_path: str, tick_hours: int, future_range,
                 bands=()) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _cn_font()
        rows = row_names([p.panel for p in panel_data])
        fig, axes = plt.subplots(len(rows), 2, figsize=(22, 5.2 * len(rows)), squeeze=False)
        for pdata in panel_data:
            r = rows.index(pdata.panel.row)
            hist = pdata.panel.side == "hist"
            _draw(axes[r][0 if hist else 1], pdata, None if hist else future_range,
                  () if hist else bands, tick_hours)
        fig.suptitle(f"{st}   {title}", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=100)
        plt.close(fig)
        return out_path
    except Exception as e:                                   # noqa: BLE001
        print(f"  [warn] station {st}: plot failed ({type(e).__name__}: {e})")
        return None
