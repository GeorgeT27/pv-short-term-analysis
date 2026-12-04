"""matplotlib 共用件：字体与时间轴。

matplotlib 一律在函数体内 import —— 不画图的跑法（--no-plots、只跑指标的单测）不该为它付启动代价。
fmt_time_axis 合并了原先短期/超短期两份几乎相同的实现，两边的字号差异走参数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _cn_font():
    import matplotlib
    try:
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


def fmt_time_axis(ax, tick_hours, times=None, ylabel=None, tick_fontsize=8, xlabel_fontsize=None):
    """刻度间隔 = max(--tick-hours, 跨度/36)：历史面板跨 7 天时自动稀疏，不至于挤成一团。
    times 省略则只按 tick_hours 定间隔；ylabel 省略则由调用方自己设。"""
    import matplotlib.dates as mdates
    step_h = max(1, int(tick_hours))
    if times is not None and len(times) > 1:
        span_h = (pd.Timestamp(times[-1]) - pd.Timestamp(times[0])).total_seconds() / 3600.0
        step_h = max(step_h, int(np.ceil(max(1.0, span_h) / 36.0)))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=step_h))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    for lb in ax.get_xticklabels():
        lb.set_rotation(90)
        lb.set_fontsize(tick_fontsize)
    ax.set_xlabel("time", **({"fontsize": xlabel_fontsize} if xlabel_fontsize else {}))
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
