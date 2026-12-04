"""短期场站总览：南网短期准确率排名和分小时准确率。"""
from __future__ import annotations

import os

import numpy as np

from .metrics import flag_outliers
from .plotting import _cn_font


def plot_dashboard(df, hourly, have_ghi, args, out_dir, focus_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _cn_font()
    col = "nanwang_official_power"
    values = df[col].astype(float)
    ranked = df[np.isfinite(values)].sort_values(col, ascending=True)
    if args.top_n:
        ranked = ranked.head(args.top_n)
    fig, axes = plt.subplots(1, 2, figsize=(20, max(6, 2 + len(ranked) * .4)))
    try:
        left, right = axes
        left.set_title("南网短期准确率排名（低准确率优先）")
        left.set_xlabel("南网短期准确率 (%)")
        right.set_title("分小时南网短期准确率（按小时重新计算）")
        right.set_xlabel("小时（00–23）")
        if ranked.empty:
            for ax in axes:
                ax.text(.5, .5, "no data", ha="center", va="center", transform=ax.transAxes)
        else:
            acc = ranked[col].to_numpy(float)
            y = np.arange(len(ranked))
            outliers = flag_outliers(-acc, args.mad_k)
            left.barh(y, acc, color=["#d62728" if v else "#4c78a8" for v in outliers])
            left.set_yticks(y, ranked.station.astype(str))
            left.invert_yaxis()
            left.set_xlim(min(0, float(acc.min()) - 10), 110)
            for i, value in enumerate(acc):
                left.text(value, i, f" {value:.1f}%", va="center", fontsize=8)
            left.grid(axis="x", alpha=.25)
            stations = [st for st in ranked.station if st in hourly]
            if stations:
                matrix = np.asarray([hourly[st] for st in stations], dtype=float)
                good = matrix[np.isfinite(matrix)]
                im = right.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="RdYlGn",
                                  vmin=min(70, float(good.min())) if good.size else 70, vmax=100)
                right.set_yticks(range(len(stations)), stations)
                right.set_xticks(range(24), range(24), fontsize=7)
                fig.colorbar(im, ax=right, label="南网短期准确率 (%)")
            else:
                right.text(.5, .5, "no data", ha="center", va="center", transform=right.transAxes)
        fig.suptitle(f"南网短期准确率 · {len(df)} 个场站" + focus_note)
        fig.tight_layout(rect=(0, 0, 1, .96))
        path = os.path.join(out_dir, "fleet_overview.png")
        fig.savefig(path, dpi=120)
        return path
    finally:
        plt.close(fig)
