"""每站组合图：行 = panels 配置里的 row，左列 hist、右列 future。

每条线先放到本面板 x 范围的完整 15min 网格上（缺口留 NaN -> 断线，不填 0），空线只进图例写 (no data)，
整个面板一条线都没有就写 no data。画图失败只告警，不影响其余站。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .panels import row_names
from .plotting import _cn_font, fmt_time_axis

STEP = pd.Timedelta(minutes=15)
TRUTH_COLOR = "#1f77b4"
METRIC_COLOR = "#d62728"
BAND_COLOR = "#ff7f0e"
CYCLE = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f")


def _on_grid(s: pd.Series, t0, t1) -> pd.Series:
    """s 放到 [t0, t1] 的完整 15min 网格上，缺的点 NaN。"""
    grid = pd.date_range(pd.Timestamp(t0).floor("15min"), pd.Timestamp(t1), freq=STEP)
    return s[~s.index.duplicated()].reindex(grid)


def _has(s) -> bool:
    return s is not None and not s.empty and bool(np.isfinite(s.to_numpy(float)).any())


def _draw(ax, pdata, x_range, bands, tick_hours):
    p = pdata.panel
    title = f"{p.row} ({p.side})" + (f"   {pdata.note}" if pdata.note else "")
    if not any(_has(l.series) for l in pdata.lines):
        ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=18, color="#999999",
                transform=ax.transAxes)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        return
    if x_range is None:
        idx = [l.series.index for l in pdata.lines if _has(l.series)]
        x_range = (min(i.min() for i in idx), max(i.max() for i in idx))
    for b0, b1 in bands:
        ax.axvspan(pd.Timestamp(b0), pd.Timestamp(b1), color=BAND_COLOR, alpha=0.12, lw=0, zorder=0)
    k = 0
    for l in pdata.lines:
        if l.color:
            color = l.color
        elif l.role == "truth":
            color = TRUTH_COLOR
        elif l.role in ("metric_model", "pred"):
            color = METRIC_COLOR
        else:
            color, k = CYCLE[k % len(CYCLE)], k + 1
        lw = 1.5 if l.role in ("truth", "metric_model", "pred") else 1.1
        if not _has(l.series):
            ax.plot([], [], color=color, ls=l.ls, lw=lw, label=f"{l.label} (no data)")
            continue
        g = _on_grid(l.series, *x_range)
        ax.plot(g.index, g.to_numpy(float), color=color, ls=l.ls, lw=lw, label=l.label)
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
