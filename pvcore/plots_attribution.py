#!/usr/bin/env python3
"""归因图：attribution_budget.png（图 A，逐站四色误差预算）+ attribution_stats.png（B 分布 / C 弹性 / D 天气）。

图上文字全英文：_cn_font 只设 DejaVu Sans / Arial，没有中文字形。
颜色沿用既有图：nwp 橙 = 反事实图里「GHI 的锅」，model 灰 = 「模型的锅」，govern 紫 = 线上历史线，drift 蓝。"""
from __future__ import annotations

import os

import numpy as np

from .attribution import MIN_FIT, TERMS, WX_CLASSES, elasticity_xy
from .plotting import _cn_font

TERM_COLORS = {"nwp": "#f28e2b", "model": "#9aa0a6", "govern": "#9467bd", "drift": "#4c78a8",
               "total": "#333333", "nwp_cf": "#fdd0a2"}
TERM_NAMES = {"nwp": "nwp  log(G_p/G_t)", "model": "model  log(PR_p/PR_on)",
              "govern": "govern  log(PR_on/PR_rev)", "drift": "drift  log(PR_rev/PR_t)",
              "total": "total  log(E_p/E_t)", "nwp_cf": "nwp (counterfactual)"}
PRED_COLOR, TRUE_COLOR = "#d62728", "#1f77b4"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _cn_font()
    return plt


def _budget_rows(ok, top_n):
    """按 |total| 取最大的 top_n 站（0 = 全部），再按 total 升序排好画图（最大正偏差在顶）。"""
    d = ok.reindex(ok["total"].abs().sort_values(ascending=False).index)
    note = ""
    if top_n and len(d) > top_n:
        d = d.head(top_n)
        note = f"   [largest |total|: {top_n} of {len(ok)} stations; fleet row uses all]"
    return d.sort_values("total"), note


def plot_budget(df, summary, out_dir, top_n, slice_label):
    ok = df[df["attr_status"] == "ok"]
    if ok.empty:
        return None
    plt = _plt()
    from matplotlib.patches import Patch
    d, note = _budget_rows(ok, top_n)
    n = len(d)
    fig = plt.figure(figsize=(14, 3.2 + 0.36 * n))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.4, max(2.0, 0.36 * n)], hspace=0.35)
    axF, axS = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    ys = np.arange(len(TERMS))[::-1]
    for y, t in zip(ys, TERMS):
        s = summary["terms"][t]
        if s["n"] == 0:
            axF.text(0, y, "  n/a (no online history)", va="center", fontsize=9, color="#666")
            continue
        axF.barh(y, s["median"], color=TERM_COLORS[t],
                 xerr=[[s["median"] - s["lo"]], [s["hi"] - s["median"]]], capsize=4)
        axF.text(s["hi"], y, f"  {s['median']:+.3f}  (>0 in {s['frac_pos']:.0%}, p={s['p']:.2g})",
                 va="center", fontsize=9)
    axF.set_yticks(ys)
    axF.set_yticklabels([TERM_NAMES[t] for t in TERMS], fontsize=9)
    axF.axvline(0, color="k", lw=0.8)
    axF.set_title(f"Fleet median per term, 95% bootstrap CI  (n={summary['n_ok']} stations)", fontsize=11)

    y = np.arange(n)
    for yi, (_, r) in zip(y, d.iterrows()):
        pos = neg = 0.0
        for t in TERMS:
            v = r[t]
            if not np.isfinite(v):
                continue
            if v >= 0:
                axS.barh(yi, v, left=pos, color=TERM_COLORS[t]); pos += v
            else:
                axS.barh(yi, v, left=neg, color=TERM_COLORS[t]); neg += v
    axS.scatter(d["total"], y, color="k", s=18, zorder=3)
    labels = [f"{s}*" if h == "input" else str(s) for s, h in zip(d["station"], d["hist_source"])]
    axS.set_yticks(y)
    axS.set_yticklabels(labels, fontsize=8)
    axS.axvline(0, color="k", lw=0.8)
    axS.set_xlabel("log ratio  (~ relative bias: +0.10 ~ +10%)   * = no online history, govern n/a")
    handles = [Patch(color=TERM_COLORS[t], label=TERM_NAMES[t]) for t in TERMS]
    handles.append(axS.scatter([], [], color="k", s=18, label=TERM_NAMES["total"]))
    axS.legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle(f"Error budget per station  -  {slice_label}{note}", fontsize=13, fontweight="bold")
    path = os.path.join(out_dir, "attribution_budget.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def _panel_terms(ax, ok, summary):
    cols = [c for c in list(TERMS) + ["nwp_cf"] if c in summary["terms"]]
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols):
        x = ok[c].to_numpy(float)
        x = x[np.isfinite(x)]
        s = summary["terms"][c]
        if len(x) == 0:
            ax.text(i, 0, "n/a", ha="center", va="center", color="#666")
            continue
        ax.boxplot([x], positions=[i], widths=0.5, showfliers=False,
                   medianprops={"color": "k"}, boxprops={"color": TERM_COLORS[c]})
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(x)), x, color=TERM_COLORS[c], s=14, alpha=0.8, zorder=3)
        ax.annotate(f"med {s['median']:+.2f}\n>0 {s['frac_pos']:.0%}\np={s['p']:.2g}", (i, 0),
                    xycoords=("data", "axes fraction"), xytext=(0, -20), textcoords="offset points",
                    ha="center", va="top", fontsize=8)      # 压在刻度标签下面，不盖住项名
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([TERM_NAMES[c].split()[0] for c in cols])
    ax.set_ylabel("log ratio")
    ax.set_title("B  Term distribution (sign test vs 0)", fontsize=11)


def _panel_elasticity(ax, ok, summary):
    xm, ym, xt, yt = elasticity_xy(ok)
    for x, y, beta, color, name in ((xm, ym, summary["beta_model"], PRED_COLOR, "model (pred vs model-input hist)"),
                                    (xt, yt, summary["beta_true"], TRUE_COLOR, "actual (truth vs revised hist)")):
        good = np.isfinite(x) & np.isfinite(y)
        b, lo, hi, n = beta
        lab = f"{name}  beta={b:.2f} [{lo:.2f},{hi:.2f}]" if np.isfinite(b) else f"{name}  (not fitted, n={n})"
        ax.scatter(x[good], y[good], color=color, s=18, alpha=0.8, label=lab)
        if np.isfinite(b):
            k, c0 = np.polyfit(x[good], y[good], 1)
            xx = np.linspace(x[good].min(), x[good].max(), 2)
            ax.plot(xx, k * xx + c0, color=color, lw=1.4)
    allx = np.concatenate([xm, xt])
    allx = allx[np.isfinite(allx)]
    if len(allx):
        xx = np.linspace(allx.min(), allx.max(), 2)
        ax.plot(xx, xx, color="#888", ls="--", lw=1, label="slope 1 (follows weather fully)")
    if summary["beta_model"][3] < MIN_FIT:
        ax.text(0.5, 0.05, f"fewer than {MIN_FIT} stations: no fit", transform=ax.transAxes,
                ha="center", color="#666")
    ax.set_xlabel("log(G_day / G_hist)")
    ax.set_ylabel("log(E_day / E_hist)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("C  Weather-following elasticity", fontsize=11)


def _panel_weather(ax, ok):
    groups = [g for g in WX_CLASSES if (ok["wx_class"] == g).any()]
    if not groups:
        ax.text(0.5, 0.5, "no data\n(no LATITUDE/LONGITUDE in --info-csv)", ha="center", va="center",
                transform=ax.transAxes, fontsize=11)
        ax.set_title("D  Terms by target-day weather", fontsize=11)
        return
    w = 0.8 / len(TERMS)
    for j, t in enumerate(TERMS):
        meds = [ok.loc[ok["wx_class"] == g, t].median() for g in groups]
        ax.bar(np.arange(len(groups)) + (j - (len(TERMS) - 1) / 2) * w, meds, w, color=TERM_COLORS[t],
               label=TERM_NAMES[t].split()[0])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n={int((ok['wx_class'] == g).sum())})" for g in groups])
    ax.set_ylabel("median log ratio")
    ax.legend(fontsize=8)
    ax.set_title("D  Terms by target-day weather (K_d: clear>=0.6, overcast<0.3)", fontsize=11)


def plot_stats(df, summary, out_dir, slice_label):
    ok = df[df["attr_status"] == "ok"]
    if ok.empty:
        return None
    plt = _plt()
    fig, (axB, axC, axD) = plt.subplots(1, 3, figsize=(21, 7))
    _panel_terms(axB, ok, summary)
    _panel_elasticity(axC, ok, summary)
    _panel_weather(axD, ok)
    fig.suptitle(f"Attribution statistics  -  {slice_label}  (n={summary['n_ok']} of {summary['n_all']} stations)",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(bottom=0.2, wspace=0.28)
    path = os.path.join(out_dir, "attribution_stats.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path
