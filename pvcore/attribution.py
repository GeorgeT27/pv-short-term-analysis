#!/usr/bin/env python3
"""短期宏观归因：把每站一个切片（D+1 或 D+4）的日电量偏差恒等拆成四项，再做全场统计。

    total  = log(E_p/E_t)
    nwp    = log(G_p/G_t)          预报辐照偏差                          H2
    model  = log(PR_p/PR_on)       模型转换率 vs 模型当时看到的历史转换率   H3
    govern = log(PR_on/PR_rev)     模型看到的历史 vs 7 天后治理修订版      H4
    drift  = log(PR_rev/PR_t)      同一治理口径下预测日 vs 历史            H1
    total == nwp + model + govern + drift          （恒等式，代码里断言）

E/G 一律取公共有效时点上的逐点均值（不是求和：缺点不会把电量拉低）；夜间 GHI=0、功率≈0，不设白天掩码。
PR = E/G。无线上历史的站 PR_on := PR_rev、govern 记 NaN（不是 0 —— 0 会被读成「治理没改动」）。

纯计算，不碰 matplotlib；绘图在 plots_attribution.py。
设计：docs/superpowers/specs/2026-09-28-short-attribution-design.md
"""
from __future__ import annotations

import math
import os
from collections import Counter

import numpy as np
import pandas as pd

from .solar import clear_sky_ghi
from .timeseries import _aligned, window_mask

TERMS = ("nwp", "model", "govern", "drift")
NUM_COLS = ("total",) + TERMS + ("E_p", "E_t", "G_p", "G_t", "E_on", "G_on", "E_rev", "G_rev",
                                  "PR_p", "PR_t", "PR_on", "PR_rev")
NAN = float("nan")
MIN_DAY_COVER = 0.5          # 预测日白天点（G_t>0）至少一半四方齐全才算 ok，否则 sparse


def _nonempty(s):
    return s is not None and not s.dropna().empty


def _pair_mean(a, b, win=None):
    """a、b 公共有效时点（可再限窗）上的逐点均值 -> (mean_a, mean_b, n)；任一为空或无公共点 -> None。"""
    if not (_nonempty(a) and _nonempty(b)):
        return None
    al = _aligned(a.dropna(), b.dropna(), False, 0.0, win)
    if al is None:
        return None
    _, va, vb = al
    return float(np.mean(va)), float(np.mean(vb)), int(len(va))


def _day_means(pred, truth, g_pred, g_true, win):
    """预测日四条线在**同一批**点（四方交集 ∩ 窗口）上的均值 -> ((E_p, E_t, G_p, G_t), status)。
    E 与 G 必须同点取均值：真值功率缺一段而 GHI 不缺时，分开取会凭空造出 model/drift 两项大小相反的假信号。"""
    if _pair_mean(pred, truth, win) is None:
        return None, "no_truth"
    if not (_nonempty(g_pred) and _nonempty(g_true)):
        return None, "no_ghi"
    df = pd.concat({"p": pred.dropna(), "t": truth.dropna(), "gp": g_pred.dropna(), "gt": g_true.dropna()},
                   axis=1, join="inner")
    df = df[window_mask(df.index, win)]
    if df.empty:
        return None, "no_ghi"
    gt = g_true.dropna()
    day = int(((gt > 0) & window_mask(gt.index, win)).sum())
    if day == 0 or (df["gt"] > 0).sum() < MIN_DAY_COVER * day:
        return None, "sparse"
    return (float(df["p"].mean()), float(df["t"].mean()), float(df["gp"].mean()), float(df["gt"].mean())), "ok"


def decompose(pred, truth, g_pred, g_true, hist_pw, hist_ghi, online_pw=None, online_ghi=None, win=None) -> dict:
    """一站一切片的四项拆分。参数都是时间索引的 Series 或 None；pred/truth/g_* 按 win 限窗，历史不限窗，
    线上历史裁到修订版历史的起止（多出来的那段不是「治理差」而是「跨度差」）。"""
    has_online = _nonempty(online_pw)
    row = {"hist_source": "online" if has_online else "input", "attr_status": "ok"}
    row.update({c: NAN for c in NUM_COLS})

    if not _nonempty(pred):
        row["attr_status"] = "no_pred"
        return row
    day, status = _day_means(pred, truth, g_pred, g_true, win)
    if day is None:
        row["attr_status"] = status
        return row
    hr = _pair_mean(hist_pw, hist_ghi)
    if hr is None:
        row["attr_status"] = "no_hist"
        return row
    ho = None
    if has_online:
        lo, hi = hist_pw.dropna().index.min(), hist_pw.dropna().index.max()
        clip = lambda s: s[(s.index >= lo) & (s.index <= hi)] if _nonempty(s) else s
        ho = _pair_mean(clip(online_pw), clip(online_ghi) if _nonempty(online_ghi) else hist_ghi)
        if ho is None:                       # 线上功率与任何 GHI 都无公共点：当作没有线上历史
            row["hist_source"] = "input"

    e_p, e_t, g_p, g_t = day
    e_rev, g_rev, _ = hr
    e_on, g_on = (ho[0], ho[1]) if ho is not None else (NAN, NAN)
    need = [e_p, e_t, g_p, g_t, e_rev, g_rev] + ([e_on, g_on] if ho is not None else [])
    row.update(E_p=e_p, E_t=e_t, G_p=g_p, G_t=g_t, E_rev=e_rev, G_rev=g_rev, E_on=e_on, G_on=g_on)
    if not all(np.isfinite(v) and v > 0 for v in need):
        row["attr_status"] = "nonpositive"
        return row

    pr_p, pr_t, pr_rev = e_p / g_p, e_t / g_t, e_rev / g_rev
    pr_on = e_on / g_on if ho is not None else NAN
    base = pr_on if ho is not None else pr_rev
    row.update(PR_p=pr_p, PR_t=pr_t, PR_rev=pr_rev, PR_on=pr_on,
               total=math.log(e_p / e_t), nwp=math.log(g_p / g_t), model=math.log(pr_p / base),
               govern=math.log(pr_on / pr_rev) if ho is not None else NAN,
               drift=math.log(pr_rev / pr_t))
    parts = row["nwp"] + row["model"] + (0.0 if ho is None else row["govern"]) + row["drift"]
    assert abs(row["total"] - parts) < 1e-9, (row["total"], parts)
    return row


# ---------------------------------------------------------------- 统计检验（不引 scipy）
MIN_FIT = 5                                   # 弹性拟合的最少站数


def sign_test_p(x) -> float:
    """双侧精确符号检验：H0 = 正负各半。0 值剔除；无样本 -> NaN。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x != 0)]
    n = len(x)
    if n == 0:
        return NAN
    m = min(int((x > 0).sum()), n - int((x > 0).sum()))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def bootstrap_median_ci(x, n_boot=2000, seed=0):
    """(中位数, 2.5%, 97.5%)；固定种子保证两次运行图上数字一致。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return NAN, NAN, NAN
    med = float(np.median(x))
    if len(x) == 1:
        return med, med, med
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return med, float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def slope_ci(x, y, n_boot=2000, seed=0):
    """OLS 斜率 + 站点 bootstrap 95% CI -> (beta, lo, hi, n)。n < MIN_FIT 或 x 无变化 -> NaN。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(len(x))
    if n < MIN_FIT or np.ptp(x) == 0:
        return NAN, NAN, NAN, n
    beta = float(np.polyfit(x, y, 1)[0])
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    xs, ys = x[idx], y[idx]
    xc = xs - xs.mean(axis=1, keepdims=True)
    den = (xc ** 2).sum(axis=1)
    good = den > 0
    boots = (xc * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1)[good] / den[good]
    return beta, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n


def elasticity_xy(ok):
    """跟随弹性的两组坐标。模型侧以模型当时看到的历史为基准（无线上则退回修订版），真值侧用修订版。"""
    e_on = ok["E_on"].fillna(ok["E_rev"]).to_numpy(float)
    g_on = ok["G_on"].fillna(ok["G_rev"]).to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        xm = np.log(ok["G_p"].to_numpy(float) / g_on)
        ym = np.log(ok["E_p"].to_numpy(float) / e_on)
        xt = np.log(ok["G_t"].to_numpy(float) / ok["G_rev"].to_numpy(float))
        yt = np.log(ok["E_t"].to_numpy(float) / ok["E_rev"].to_numpy(float))
    return xm, ym, xt, yt


def fleet_summary(df) -> dict:
    """只用 attr_status == ok 的站。每项：中位数 + CI、>0 占比、符号检验 p；外加两条弹性斜率。"""
    ok = df[df["attr_status"] == "ok"]
    cols = list(TERMS) + ["total"]
    if "nwp_cf" in df.columns and df["nwp_cf"].notna().any():
        cols.append("nwp_cf")
    terms = {}
    for c in cols:
        x = ok[c].to_numpy(float) if c in ok.columns else np.array([])
        x = x[np.isfinite(x)]
        med, lo, hi = bootstrap_median_ci(x)
        terms[c] = {"n": int(len(x)), "median": med, "lo": lo, "hi": hi,
                    "frac_pos": float((x > 0).mean()) if len(x) else NAN, "p": sign_test_p(x)}
    out = {"n_ok": int(len(ok)), "n_all": int(len(df)), "terms": terms,
           "beta_model": (NAN, NAN, NAN, 0), "beta_true": (NAN, NAN, NAN, 0)}
    if len(ok):
        xm, ym, xt, yt = elasticity_xy(ok)
        out["beta_model"], out["beta_true"] = slope_ci(xm, ym), slope_ci(xt, yt)
    return out


# ---------------------------------------------------------------- 天气量（需要经纬度）
WX_CLASSES = ("clear", "partly", "overcast")
DAY = pd.Timedelta(days=1)


def wx_class(kd) -> str:
    if kd is None or not np.isfinite(kd):
        return ""
    return "clear" if kd >= 0.6 else ("partly" if kd >= 0.3 else "overcast")


def _kd(ghi, lat, lon, tz):
    """ΣGHI / ΣGHI_cs over ghi 的有效点；晴空和为 0（全夜间）-> NaN。"""
    g = ghi.dropna()
    if g.empty:
        return NAN
    cs = clear_sky_ghi(g.index, lat, lon, tz)
    den = float(cs.sum())
    return float(g.to_numpy(float).sum() / den) if den > 0 else NAN


def daily_kd(ghi, lat, lon, tz=8.0) -> pd.Series:
    """逐日 K_d，只收 96 个有效点的整天（历史窗两端的半天不算）。"""
    g = ghi.dropna()
    out = {day: _kd(s, lat, lon, tz) for day, s in g.groupby(g.index.normalize()) if len(s) >= 96}
    return pd.Series(out, dtype=float)


def weather_terms(hist_ghi, g_true, g_pred, report_day, win, lat, lon, tz=8.0) -> dict:
    """预测日真实/预报 K_d、天气类别；历史 D-6..D-1 的 K_d 标准差与预测日相对历史均值的变化。"""
    res = dict(kd_true=NAN, kd_pred=NAN, sigma_k=NAN, dk_true=NAN, dk_pred=NAN, wx_class="")
    for key, s in (("kd_true", g_true), ("kd_pred", g_pred)):
        if _nonempty(s):
            res[key] = _kd(s[window_mask(s.index, win)], lat, lon, tz)
    res["wx_class"] = wx_class(res["kd_true"])
    if _nonempty(hist_ghi):
        d0 = pd.Timestamp(report_day).normalize()
        kd_h = daily_kd(hist_ghi, lat, lon, tz)
        kd_h = kd_h[(kd_h.index >= d0 - 6 * DAY) & (kd_h.index <= d0 - DAY)].dropna()
        if len(kd_h) >= 3:
            m = float(kd_h.mean())
            res.update(sigma_k=float(kd_h.std(ddof=0)), dk_true=res["kd_true"] - m, dk_pred=res["kd_pred"] - m)
    return res


# ---------------------------------------------------------------- 逐站行 / CSV
def cf_nwp(base, cf, win) -> float:
    """反事实给出的 NWP 份额：log(本地基线均值 / 换真值均值)，同一切片公共点。与 nwp 列对照用。"""
    pm = _pair_mean(base, cf, win)
    if pm is None or not (pm[0] > 0 and pm[1] > 0):
        return NAN
    return math.log(pm[0] / pm[1])


def station_row(st, pred, truth, g_pred, g_true, hist_pw, hist_ghi, online, coords, report_day, win,
                tz=8.0, cf_pair=None) -> dict:
    on = online or {}
    row = {"station": str(st)}
    row.update(decompose(pred, truth, g_pred, g_true, hist_pw, hist_ghi, on.get("power"), on.get("ghi"), win))
    w = dict(kd_true=NAN, kd_pred=NAN, sigma_k=NAN, dk_true=NAN, dk_pred=NAN, wx_class="")
    if coords is not None:
        w = weather_terms(hist_ghi, g_true, g_pred, report_day, win, coords[0], coords[1], tz)
    row.update(w)
    if cf_pair is not None:
        row["nwp_cf"] = cf_nwp(cf_pair[0], cf_pair[1], win)
    return row


ATTR_COLS = (["report_date", "slice", "station", "hist_source", "attr_status"] + list(NUM_COLS)
             + ["sigma_k", "dk_true", "dk_pred", "kd_true", "kd_pred", "wx_class"])


def attribution_frame(rows, report_day, slice_label) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["report_date"] = f"{pd.Timestamp(report_day):%Y-%m-%d}"
    df["slice"] = slice_label
    cols = ATTR_COLS + (["nwp_cf"] if "nwp_cf" in df.columns else [])
    for c in cols:
        if c not in df.columns:
            df[c] = "" if c in ("wx_class", "hist_source") else NAN
    return df[cols].sort_values("total", ascending=False, na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------- 终端结论
TERM_TEXT = {"nwp": "NWP 预报辐照偏差 (H2)", "model": "模型转换率偏差 (H3)",
             "govern": "数据治理修订 (H4)", "drift": "预测日 vs 历史漂移 (H1)",
             "total": "总偏差 log(E_p/E_t)", "nwp_cf": "反事实 NWP 份额 log(base/cf)"}


def summary_lines(summary, pfx="") -> list:
    lines = []
    for c, s in summary["terms"].items():
        if s["n"] == 0:
            lines.append(f"  {pfx}[attr] {c:<6} {TERM_TEXT[c]}: n/a (no station has it)")
            continue
        lines.append(f"  {pfx}[attr] {c:<6} {TERM_TEXT[c]}: median {s['median']:+.3f} "
                     f"(95% CI {s['lo']:+.3f}..{s['hi']:+.3f}), >0 in {s['frac_pos']:.0%} of {s['n']}, "
                     f"sign-test p={s['p']:.3g}")
    bm, bt = summary["beta_model"], summary["beta_true"]
    if not (np.isfinite(bm[0]) and np.isfinite(bt[0])):
        lines.append(f"  {pfx}[attr] elasticity: not fitted (n={bm[3]} < {MIN_FIT} stations, or no spread)")
    else:
        if bm[2] < bt[1]:
            verdict = "模型对天气变化反应不足（锚定历史）"
        elif bm[1] > bt[2]:
            verdict = "模型对天气变化反应过度"
        else:
            verdict = "两者 CI 重叠，无显著差异"
        lines.append(f"  {pfx}[attr] elasticity: beta_model={bm[0]:.2f} [{bm[1]:.2f},{bm[2]:.2f}] vs "
                     f"beta_true={bt[0]:.2f} [{bt[1]:.2f},{bt[2]:.2f}] (n={bm[3]}) -> {verdict}")
    return lines


def report_attribution(rows, out_dir, slice_label, report_day, top_n, no_plots, pfx="") -> pd.DataFrame:
    """一个切片的归因产物：attribution.csv 恒写；有 ok 站才打印结论、出图。"""
    df = attribution_frame(rows, report_day, slice_label)
    df.to_csv(os.path.join(out_dir, "attribution.csv"), index=False)
    summ = fleet_summary(df)
    bad = Counter(df.loc[df["attr_status"] != "ok", "attr_status"])
    print(f"  {pfx}[attr] {summ['n_ok']} station(s) scored of {summ['n_all']}"
          + (f"; skipped {dict(bad)}" if bad else "") + " -> attribution.csv")
    if summ["n_ok"] == 0:
        print(f"  {pfx}[warn] --attribution: no station could be split in this slice -> no figures")
        return df
    for line in summary_lines(summ, pfx):
        print(line)
    if not no_plots:
        from .plots_attribution import plot_budget, plot_stats
        plot_budget(df, summ, out_dir, top_n, slice_label)
        plot_stats(df, summ, out_dir, slice_label)
    return df
