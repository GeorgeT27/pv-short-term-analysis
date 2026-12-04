# 短期宏观归因（`--attribution`）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 每个短期切片（D+1、D+4）对全部站把日电量偏差恒等拆成 NWP / 模型 / 数据治理 / 真实漂移四项，出 `attribution.csv` + 两张全场统计图 + 终端结论。

**Architecture:** 纯计算放新模块 `pvcore/attribution.py`（输入全是已摊平的 `pd.Series`，不碰 matplotlib），绘图放新模块 `pvcore/plots_attribution.py`，编排只在 `pvcore/short_analysis.run_analysis` 的逐站循环里多收一行、循环后调一次 `report_attribution`。`--online-hist` 的加载器扩成同时返回线上 GHI，供「模型当时看到的历史」计算转换率。

**Tech Stack:** Python 3、pandas、numpy、pyarrow、matplotlib（Agg）、pytest。**不引入 scipy**。

**Spec:** `docs/superpowers/specs/2026-09-28-short-attribution-design.md`

## Global Constraints

- 依赖只允许 `pandas / numpy / pyarrow / matplotlib`（README：「完全自包含」）；统计检验自己写（精确符号检验 + bootstrap），不用 scipy。
- 图上文字一律英文：`pvcore/plotting._cn_font()` 只设 DejaVu Sans / Arial，没有中文字形。终端与 CSV 注释可以中文。
- 四项恒等式：`total == nwp + model + govern + drift`（`govern` 为 NaN 时按 0 计），代码里断言，容差 `1e-9`。
- 无线上历史的站：`hist_source="input"`，`govern = NaN`（不是 0），`model` 以修订版历史 PR_rev 为基准。
- 天气分类：真实 K_d ≥ 0.6 → `clear`，0.3–0.6 → `partly`，< 0.3 → `overcast`，无值 → `""`。
- 历史 K_d 只用 D-6..D-1 六个完整天（每天 96 个有效点），少于 3 天 → `sigma_k/dk_*` 为 NaN。
- 弹性拟合站数 < 5 → 不拟合（返回 NaN），打印原因。bootstrap 2000 次、`seed=0`。
- `attr_status ∈ {ok, no_pred, no_truth, no_ghi, no_hist, nonpositive}`；全场统计只用 `ok`。
- 颜色：nwp `#f28e2b`、model `#9aa0a6`、govern `#9467bd`、drift `#4c78a8`；弹性图预测侧 `#d62728`、真值侧 `#1f77b4`（沿用右下面板红=预测、蓝=真值）。
- 本目录**不是 git 仓库**：各任务的「Commit」步改为「跑全套测试确认仍全绿」。
- 跑测试：`PY=<任一装了 pandas numpy pyarrow matplotlib pytest 的 python>`；本会话可用 `/private/tmp/claude-501/-Users-tqa946816-Documents-------------/a373ca4e-56d7-4bd2-b00a-91d1cf8dd58b/scratchpad/venv/bin/python`。命令统一 `$PY -m pytest -q -p no:cacheprovider <file> -k <name>`，工作目录 = 项目根 `短期分析/`。

## Review Focus

1. 某站预测日真值全 0（停机/整天缺测被治理成 0）→ 应记 `nonpositive`，不能出 `-inf`/崩溃。（Task 2 测）
2. predict 表缺某站列 → 该站 `no_pred`，其余站照算。（Task 2 单测 + Task 6 端到端）
3. 全场都没有线上历史 → `govern` 整列 NaN，箱线图/堆叠条不能因空列崩。（Task 5 测）
4. ok 站 < 5（小区域、或 D+4 大面积缺真值）→ 弹性不拟合、C 面板写原因，不崩。（Task 3 + Task 5 测）
5. 某切片全场 0 个 ok（如 D+4 无真值）→ CSV 照写（带状态），不出图，打印告警。（Task 4 测）

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `pvcore/online_hist.py`（改） | 返回 `{station: {"power": Series, "ghi": Series|None}}` |
| `pvcore/attribution.py`（新） | 四项拆分、天气量、统计检验、弹性、CSV 帧、终端结论、`report_attribution` 入口 |
| `pvcore/plots_attribution.py`（新） | `plot_budget`（图 A）、`plot_stats`（B/C/D 三宫格） |
| `pvcore/short_analysis.py`（改） | 线上历史取 `["power"]`；图例改名；逐站收归因行；循环后调 `report_attribution` |
| `station_analysis_short.py`（改） | `--attribution` 参数；线上历史加载条件；经纬度；传 `attr_coords/report_date` |
| `test_attribution.py`（新） | attribution / plots_attribution 单测 + 端到端 |
| `test_station_analysis_short.py`（改） | 线上历史返回结构变化后的既有测试 |
| `README.md`、spec（改） | 文档 |

---

### Task 1: 线上历史同时返回 GHI；图例改名

**Files:**
- Modify: `pvcore/online_hist.py:38-98`
- Modify: `pvcore/short_analysis.py`（`ONLINE_LABEL` 常量与 `hist_pw_extras` 调用处）
- Test: `test_station_analysis_short.py`（末尾「线上历史功率叠加线」一节）

**Interfaces:**
- Produces: `load_online_history(path, inp, report_date, station_col="station", win_col="timestamp_win", hist_col="observe_power", step=STEP, ghi_col="GHI_SOLARGIS") -> dict[str, dict]`，值为 `{"power": pd.Series, "ghi": pd.Series | None}`；两条 Series 都铺在同一完整 15min 网格上，缺测为 NaN。
- Produces: `short_analysis.ONLINE_LABEL == "online observe_power (model input)"`

- [ ] **Step 1: 改既有测试 + 写新测试**

在 `test_station_analysis_short.py` 中：

`test_online_hist_backprojects_and_scores_against_the_input_line` 里把
```python
    s1 = out["s1"]
```
改为
```python
    s1 = out["s1"]["power"]
```

`test_online_hist_missing_points_stay_nan_so_the_line_breaks` 里把
```python
    s1 = load_online_history(str(p), inp, pd.Timestamp("2026-07-26"))["s1"]
```
改为
```python
    s1 = load_online_history(str(p), inp, pd.Timestamp("2026-07-26"))["s1"]["power"]
```

`test_hist_pw_extras_stacks_raw_and_online_lines` 末尾追加：
```python
    assert ONLINE_LABEL == "online observe_power (model input)"
```

文件末尾追加：
```python
def test_online_hist_returns_ghi_when_the_file_has_it(hist_data):
    """归因要用「模型当时看到的」转换率 = 线上功率 / 线上 GHI，所以 GHI 也得按同一网格带回来。"""
    from pvcore.online_hist import load_online_history
    inp = pd.read_parquet(hist_data / "input.parquet")
    got = load_online_history(str(_write_online(hist_data)), inp, pd.Timestamp("2026-07-26"))["s1"]
    assert got["ghi"] is not None and len(got["ghi"]) == 672
    assert got["ghi"].index.equals(got["power"].index)


def test_online_hist_ghi_is_none_when_the_file_lacks_it(hist_data):
    from pvcore.online_hist import load_online_history
    inp = pd.read_parquet(hist_data / "input.parquet")
    p = _write_online(hist_data)
    pd.read_parquet(p).drop(columns=["GHI_SOLARGIS"]).to_parquet(p)
    got = load_online_history(str(p), inp, pd.Timestamp("2026-07-26"))["s1"]
    assert got["ghi"] is None and len(got["power"]) == 672
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_station_analysis_short.py -k "online or hist_pw_extras"`
Expected: FAIL（`Series` 不能用 `["power"]` 下标 / `ONLINE_LABEL` 不相等 / `KeyError: 'ghi'`）

- [ ] **Step 3: 实现**

`pvcore/online_hist.py`：函数签名与文档串改为
```python
def load_online_history(path, inp, report_date, station_col="station", win_col="timestamp_win",
                        hist_col="observe_power", step=STEP, ghi_col="GHI_SOLARGIS") -> dict:
    """-> {station(str): {"power": Series, "ghi": Series|None}}，只收 inp 里有的站。两条线铺在同一完整
    15min 网格上（缺测 NaN）；文件没有 ghi_col 时 ghi=None，归因退回 input 的 GHI。
    缺文件/缺功率列直接报错退出；其余问题逐站告警、照画：长度不是 672、timestamp_win 不在起报日。"""
```
把 `on = pd.read_parquet(path, columns=need)` 改为
```python
    has_ghi = ghi_col in names
    on = pd.read_parquet(path, columns=need + ([ghi_col] if has_ghi else []))
```
把
```python
        s = s.reindex(pd.date_range(t_start, t_end, freq=step))
        out[st] = s
```
改为
```python
        grid = pd.date_range(t_start, t_end, freq=step)
        s = s.reindex(grid)
        g = None
        if has_ghi:
            g = series_from_lists_history(sub[win_col].to_numpy(), sub[ghi_col].to_numpy(), step)
            g = g.reindex(grid) if not g.empty else None
        out[st] = {"power": s, "ghi": g}
```

`pvcore/short_analysis.py`：
```python
ONLINE_LABEL = "online observe_power (model input)"   # --online-hist：治理后、模型推理当时看到的历史功率
```
逐站循环里 `hist_pw_extras(...)` 调用的第三个参数由
```python
                                                    (online_hist or {}).get(str(st)), args.hist_tjlx)
```
改为
```python
                                                    ((online_hist or {}).get(str(st)) or {}).get("power"),
                                                    args.hist_tjlx)
```
`run_analysis` 文档串中 `online_hist={station: Series}` 改为 `online_hist={station: {"power","ghi"}}`。

- [ ] **Step 4: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_station_analysis_short.py -k "online or hist_pw_extras"`
Expected: 10 passed

- [ ] **Step 5: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿（165 passed）

---

### Task 2: 四项恒等拆分 `decompose`

**Files:**
- Create: `pvcore/attribution.py`
- Test: `test_attribution.py`（新建）

**Interfaces:**
- Consumes: `pvcore.timeseries._aligned(a, b, drop_night, night_end_hour, win) -> (times, a_vals, b_vals) | None`
- Produces:
  - `TERMS = ("nwp", "model", "govern", "drift")`
  - `NUM_COLS`（数值列名元组，见代码）
  - `decompose(pred, truth, g_pred, g_true, hist_pw, hist_ghi, online_pw=None, online_ghi=None, win=None) -> dict`，键 = `hist_source, attr_status` + `NUM_COLS`；失败时数值为 NaN。所有参数是 `pd.Series | None`（时间索引）。

- [ ] **Step 1: 写失败测试**

新建 `test_attribution.py`：
```python
"""pvcore.attribution / plots_attribution 单测 + --attribution 端到端。

拆分的核心是一条恒等式 log(E_p/E_t) = nwp + model + govern + drift，这里的数据都构造成能手算：
预测日 96 点、历史 672 点，功率 = PR × GHI，改 PR / GHI 的倍数就能精确控制每一项。"""
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pvcore import attribution as at

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "station_analysis_short.py")
D = pd.Timestamp("2026-07-26")
WIN = (D + pd.Timedelta(days=1), D + pd.Timedelta(days=2))


def _bell(times):
    """白天钟形、夜间 0 的 GHI（不需要真实天文，只要有正有零）。"""
    h = times.hour + times.minute / 60.0
    return pd.Series(np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 800.0, index=times)


def _case(pr_true=0.1, pr_pred=0.1, pr_rev=0.1, pr_on=None, g_bias=1.0):
    """预测日：G_t 钟形，G_p = G_t*g_bias，E_t = pr_true*G_t，E_p = pr_pred*G_p。
    历史：G_h 钟形 672 点，E_rev = pr_rev*G_h，线上 E_on = pr_on*G_h（pr_on=None -> 无线上）。"""
    day = pd.date_range(WIN[0], periods=96, freq="15min")
    hist = pd.date_range(D + pd.Timedelta("10:00:00") - pd.Timedelta(minutes=15 * 671), periods=672, freq="15min")
    g_t = _bell(day); g_p = g_t * g_bias
    g_h = _bell(hist)
    kw = dict(pred=pr_pred * g_p, truth=pr_true * g_t, g_pred=g_p, g_true=g_t,
              hist_pw=pr_rev * g_h, hist_ghi=g_h, win=WIN)
    if pr_on is not None:
        kw.update(online_pw=pr_on * g_h, online_ghi=g_h)
    return kw


def test_decompose_splits_exactly_into_four_hand_computable_terms():
    r = at.decompose(**_case(pr_true=0.08, pr_pred=0.12, pr_rev=0.09, pr_on=0.10, g_bias=1.25))
    assert r["attr_status"] == "ok" and r["hist_source"] == "online"
    assert r["nwp"] == pytest.approx(math.log(1.25))
    assert r["model"] == pytest.approx(math.log(0.12 / 0.10))
    assert r["govern"] == pytest.approx(math.log(0.10 / 0.09))
    assert r["drift"] == pytest.approx(math.log(0.09 / 0.08))
    assert r["total"] == pytest.approx(r["nwp"] + r["model"] + r["govern"] + r["drift"], abs=1e-9)


def test_decompose_without_online_history_leaves_govern_nan_and_uses_revised_history():
    r = at.decompose(**_case(pr_true=0.08, pr_pred=0.12, pr_rev=0.09, g_bias=1.25))
    assert r["hist_source"] == "input"
    assert math.isnan(r["govern"])
    assert r["model"] == pytest.approx(math.log(0.12 / 0.09))
    assert r["total"] == pytest.approx(r["nwp"] + r["model"] + r["drift"], abs=1e-9)


def test_decompose_online_power_without_online_ghi_falls_back_to_input_ghi():
    kw = _case(pr_rev=0.09, pr_on=0.10)
    kw["online_ghi"] = None
    r = at.decompose(**kw)
    assert r["hist_source"] == "online"
    assert r["govern"] == pytest.approx(math.log(0.10 / 0.09))


def test_decompose_missing_prediction_is_no_pred():
    kw = _case(); kw["pred"] = None
    r = at.decompose(**kw)
    assert r["attr_status"] == "no_pred" and math.isnan(r["total"])


def test_decompose_missing_truth_ghi_is_no_ghi():
    kw = _case(); kw["g_true"] = pd.Series(dtype=float)
    assert at.decompose(**kw)["attr_status"] == "no_ghi"


def test_decompose_missing_history_is_no_hist():
    kw = _case(); kw["hist_pw"] = None
    assert at.decompose(**kw)["attr_status"] == "no_hist"


def test_decompose_all_zero_truth_is_nonpositive_not_inf():
    """停机/整天缺测被治理成 0 的站：log(E_p/0) = inf 会把中位数和图全拖坏。"""
    kw = _case(); kw["truth"] = kw["truth"] * 0.0
    r = at.decompose(**kw)
    assert r["attr_status"] == "nonpositive"
    assert all(math.isnan(r[t]) for t in at.TERMS + ("total",))


def test_decompose_ignores_points_outside_the_window():
    kw = _case(pr_true=0.1, pr_pred=0.1)
    extra = pd.Series([1e6], index=[WIN[1] + pd.Timedelta(hours=3)])     # D+2 的离谱点
    kw["pred"] = pd.concat([kw["pred"], extra])
    kw["truth"] = pd.concat([kw["truth"], extra * 0 + 1.0])
    assert at.decompose(**kw)["total"] == pytest.approx(0.0, abs=1e-12)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: FAIL（`ImportError: cannot import name 'attribution' from 'pvcore'`）

- [ ] **Step 3: 实现**

新建 `pvcore/attribution.py`：
```python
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

import numpy as np
import pandas as pd

from .timeseries import _aligned

TERMS = ("nwp", "model", "govern", "drift")
NUM_COLS = ("total",) + TERMS + ("E_p", "E_t", "G_p", "G_t", "E_on", "G_on", "E_rev", "G_rev",
                                  "PR_p", "PR_t", "PR_on", "PR_rev")
NAN = float("nan")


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


def decompose(pred, truth, g_pred, g_true, hist_pw, hist_ghi, online_pw=None, online_ghi=None, win=None) -> dict:
    """一站一切片的四项拆分。参数都是时间索引的 Series 或 None；pred/truth/g_* 按 win 限窗，历史不限窗。"""
    has_online = _nonempty(online_pw)
    row = {"hist_source": "online" if has_online else "input", "attr_status": "ok"}
    row.update({c: NAN for c in NUM_COLS})

    if not _nonempty(pred):
        row["attr_status"] = "no_pred"
        return row
    pw = _pair_mean(pred, truth, win)
    if pw is None:
        row["attr_status"] = "no_truth"
        return row
    gh = _pair_mean(g_pred, g_true, win)
    if gh is None:
        row["attr_status"] = "no_ghi"
        return row
    hr = _pair_mean(hist_pw, hist_ghi)
    if hr is None:
        row["attr_status"] = "no_hist"
        return row
    ho = None
    if has_online:
        ho = _pair_mean(online_pw, online_ghi if _nonempty(online_ghi) else hist_ghi)
        if ho is None:                       # 线上功率与任何 GHI 都无公共点：当作没有线上历史
            row["hist_source"] = "input"

    e_p, e_t, _ = pw
    g_p, g_t, _ = gh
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: 8 passed

- [ ] **Step 5: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿

---

### Task 3: 统计检验与跟随弹性

**Files:**
- Modify: `pvcore/attribution.py`（追加）
- Test: `test_attribution.py`（追加）

**Interfaces:**
- Consumes: Task 2 的 `TERMS`、`NAN`
- Produces:
  - `sign_test_p(x) -> float`（双侧精确，0 值剔除，空 -> NaN）
  - `bootstrap_median_ci(x, n_boot=2000, seed=0) -> (median, lo, hi)`
  - `MIN_FIT = 5`
  - `slope_ci(x, y, n_boot=2000, seed=0) -> (beta, lo, hi, n)`（n < 5 或 x 无变化 -> 前三项 NaN）
  - `elasticity_xy(ok: pd.DataFrame) -> (x_model, y_model, x_true, y_true)`，四个 `np.ndarray`
  - `fleet_summary(df) -> dict`：`{"n_ok", "n_all", "terms": {col: {"n","median","lo","hi","frac_pos","p"}}, "beta_model": (b,lo,hi,n), "beta_true": (b,lo,hi,n)}`；`terms` 的列 = `TERMS + ("total",)`，df 有非空 `nwp_cf` 时再加 `"nwp_cf"`

- [ ] **Step 1: 写失败测试**

追加到 `test_attribution.py`：
```python
def test_sign_test_p_matches_the_binomial_by_hand():
    assert at.sign_test_p([1.0] * 10) == pytest.approx(2 / 1024)
    assert at.sign_test_p([1, 1, -1, -1]) == pytest.approx(1.0)
    assert at.sign_test_p([0.0, 2.0]) == pytest.approx(1.0)        # 0 剔除后 n=1
    assert math.isnan(at.sign_test_p([]))


def test_bootstrap_median_ci_brackets_the_median_and_is_reproducible():
    x = np.arange(21, dtype=float)
    med, lo, hi = at.bootstrap_median_ci(x)
    assert med == 10.0 and lo <= med <= hi
    assert at.bootstrap_median_ci(x) == (med, lo, hi)
    assert at.bootstrap_median_ci([3.0]) == (3.0, 3.0, 3.0)


def test_slope_ci_recovers_a_known_slope_and_refuses_small_samples():
    x = np.linspace(-0.5, 0.5, 12)
    b, lo, hi, n = at.slope_ci(x, 0.5 * x + 0.01 * np.sin(7 * x))
    assert b == pytest.approx(0.5, abs=0.02) and lo <= b <= hi and n == 12
    assert all(math.isnan(v) for v in at.slope_ci(x[:4], x[:4])[:3])


def _frame(n=8, pr_on=True):
    """n 个 ok 站：模型只跟随一半的天气变化（E_p/E_on = (G_p/G_on)^0.5），真值完全跟随（指数 1）。
    NWP 无偏（G_p = G_t）、历史 PR 与真值 PR 相同，所以偏差全在 model：total = model = -0.5·log r。"""
    rng = np.random.default_rng(1)
    gr = np.exp(rng.uniform(-0.6, 0.6, n))                          # 预测日/历史 辐照比
    rows = []
    for i, r in enumerate(gr):
        e_h, g_h = 10.0, 100.0
        rows.append(dict(station=f"s{i}", attr_status="ok", hist_source="online" if pr_on else "input",
                         G_p=g_h * r, G_t=g_h * r, E_p=e_h * r ** 0.5, E_t=e_h * r,
                         E_on=e_h if pr_on else np.nan, G_on=g_h if pr_on else np.nan, E_rev=e_h, G_rev=g_h,
                         nwp=0.0, model=-0.5 * math.log(r), govern=0.0 if pr_on else np.nan,
                         drift=0.0, total=-0.5 * math.log(r)))
    return pd.DataFrame(rows)


def test_fleet_summary_elasticity_shows_the_model_under_reacting():
    s = at.fleet_summary(_frame())
    assert s["beta_model"][0] == pytest.approx(0.5, abs=1e-6)
    assert s["beta_true"][0] == pytest.approx(1.0, abs=1e-6)
    assert s["n_ok"] == 8 and set(s["terms"]) == {"nwp", "model", "govern", "drift", "total"}


def test_fleet_summary_without_online_uses_revised_history_for_the_model_side():
    s = at.fleet_summary(_frame(pr_on=False))
    assert s["beta_model"][0] == pytest.approx(0.5, abs=1e-6)
    assert s["terms"]["govern"]["n"] == 0 and math.isnan(s["terms"]["govern"]["median"])


def test_fleet_summary_skips_non_ok_rows_and_small_fleets():
    df = _frame(n=4)
    df.loc[0, "attr_status"] = "no_truth"
    s = at.fleet_summary(df)
    assert s["n_ok"] == 3 and s["n_all"] == 4
    assert math.isnan(s["beta_model"][0]) and s["beta_model"][3] == 3
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: FAIL（`AttributeError: module 'pvcore.attribution' has no attribute 'sign_test_p'`）

- [ ] **Step 3: 实现**

追加到 `pvcore/attribution.py`：
```python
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: 14 passed

- [ ] **Step 5: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿

---

### Task 4: 天气量、逐站行、CSV 与终端结论（`report_attribution` 入口）

**Files:**
- Modify: `pvcore/attribution.py`（追加）
- Test: `test_attribution.py`（追加）

**Interfaces:**
- Consumes: `pvcore.solar.clear_sky_ghi(times, lat, lon, tz_offset) -> np.ndarray`；`pvcore.timeseries.window_mask(idx, win)`；Task 2/3 全部
- Produces:
  - `WX_CLASSES = ("clear", "partly", "overcast")`、`wx_class(kd) -> str`
  - `daily_kd(ghi, lat, lon, tz=8.0) -> pd.Series`（索引 = 当日 00:00，只含 96 个有效点的整天）
  - `weather_terms(hist_ghi, g_true, g_pred, report_day, win, lat, lon, tz=8.0) -> dict`，键 `kd_true, kd_pred, sigma_k, dk_true, dk_pred, wx_class`
  - `cf_nwp(base, cf, win) -> float`
  - `station_row(st, pred, truth, g_pred, g_true, hist_pw, hist_ghi, online, coords, report_day, win, tz=8.0, cf_pair=None) -> dict`；`online` 为 `{"power","ghi"}` 或 None，`coords` 为 `(lat, lon)` 或 None，`cf_pair` 为 `(base_series, cf_series)` 或 None
  - `ATTR_COLS`（CSV 列序）、`attribution_frame(rows, report_day, slice_label) -> pd.DataFrame`
  - `summary_lines(summary, pfx="") -> list[str]`
  - `report_attribution(rows, out_dir, slice_label, report_day, top_n, no_plots, pfx="") -> pd.DataFrame`（写 `attribution.csv`，打印结论，`no_plots=False` 时调 Task 5 的两个画图函数）

- [ ] **Step 1: 写失败测试**

追加到 `test_attribution.py`：
```python
LAT, LON = 22.8, 108.3                                             # 南宁


def _ghi_kt(times, kt):
    from pvcore.solar import clear_sky_ghi
    return pd.Series(clear_sky_ghi(times, LAT, LON) * kt, index=times)


def test_weather_terms_recover_a_constructed_clearness_index():
    hist = pd.date_range(D + pd.Timedelta("10:00:00") - pd.Timedelta(minutes=15 * 671), periods=672, freq="15min")
    day = pd.date_range(WIN[0], periods=96, freq="15min")
    w = at.weather_terms(_ghi_kt(hist, 0.7), _ghi_kt(day, 0.5), _ghi_kt(day, 0.65), D, WIN, LAT, LON)
    assert w["kd_true"] == pytest.approx(0.5) and w["kd_pred"] == pytest.approx(0.65)
    assert w["sigma_k"] == pytest.approx(0.0, abs=1e-12)
    assert w["dk_true"] == pytest.approx(-0.2) and w["dk_pred"] == pytest.approx(-0.05)
    assert w["wx_class"] == "partly"


def test_daily_kd_uses_only_full_days():
    hist = pd.date_range(D + pd.Timedelta("10:00:00") - pd.Timedelta(minutes=15 * 671), periods=672, freq="15min")
    kd = at.daily_kd(_ghi_kt(hist, 0.7), LAT, LON)
    assert list(kd.index) == [D - pd.Timedelta(days=k) for k in range(6, 0, -1)]      # D-6..D-1


def test_wx_class_thresholds():
    assert [at.wx_class(v) for v in (0.6, 0.59, 0.3, 0.29, float("nan"))] == \
        ["clear", "partly", "partly", "overcast", ""]


def test_station_row_without_coords_still_splits():
    kw = _case(pr_rev=0.09, pr_on=0.10)
    on = {"power": kw.pop("online_pw"), "ghi": kw.pop("online_ghi")}
    r = at.station_row("s1", kw["pred"], kw["truth"], kw["g_pred"], kw["g_true"], kw["hist_pw"],
                       kw["hist_ghi"], on, None, D, WIN)
    assert r["station"] == "s1" and r["attr_status"] == "ok" and r["wx_class"] == ""
    assert math.isnan(r["sigma_k"]) and "nwp_cf" not in r


def test_cf_nwp_is_log_of_base_over_swap():
    day = pd.date_range(WIN[0], periods=96, freq="15min")
    base = _bell(day) * 0.12
    assert at.cf_nwp(base, base / 1.2, WIN) == pytest.approx(math.log(1.2))


def test_report_attribution_writes_csv_even_when_no_station_is_ok(tmp_path, capsys):
    rows = [dict(station="s1", attr_status="no_truth", hist_source="input")]
    df = at.report_attribution(rows, str(tmp_path), "D+4", D, 30, no_plots=False)
    assert (tmp_path / "attribution.csv").exists()
    assert not (tmp_path / "attribution_budget.png").exists()
    assert list(df.columns[:5]) == ["report_date", "slice", "station", "hist_source", "attr_status"]
    assert "0 station(s) scored" in capsys.readouterr().out


def test_report_attribution_prints_one_line_per_term(tmp_path, capsys):
    rows = []
    for i, pr in enumerate(np.linspace(0.08, 0.12, 6)):
        kw = _case(pr_true=0.1, pr_pred=pr, pr_rev=0.1, pr_on=0.1, g_bias=1.0 + 0.05 * i)
        on = {"power": kw.pop("online_pw"), "ghi": kw.pop("online_ghi")}
        rows.append(at.station_row(f"s{i}", kw["pred"], kw["truth"], kw["g_pred"], kw["g_true"],
                                   kw["hist_pw"], kw["hist_ghi"], on, None, D, WIN))
    df = at.report_attribution(rows, str(tmp_path), "D+1", D, 30, no_plots=True)
    out = capsys.readouterr().out
    for t in ("nwp", "model", "govern", "drift", "total"):
        assert f"[attr] {t:<6}" in out
    assert "elasticity" in out
    assert (df["report_date"] == "2026-07-26").all() and (df["slice"] == "D+1").all()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: FAIL（`AttributeError: ... has no attribute 'weather_terms'`）

- [ ] **Step 3: 实现**

`pvcore/attribution.py` 顶部 import 增加：
```python
import os
from collections import Counter

from .solar import clear_sky_ghi
from .timeseries import _aligned, window_mask
```
（替换原来单独的 `from .timeseries import _aligned`）

追加：
```python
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
```

注意：测试里 `no_plots=False` 的那条用例全场 0 个 ok，走不到画图 import，所以 Task 5 之前就能通过。

- [ ] **Step 4: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: 21 passed

- [ ] **Step 5: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿

---

### Task 5: 归因图 `plots_attribution.py`

**Files:**
- Create: `pvcore/plots_attribution.py`
- Test: `test_attribution.py`（追加）

**Interfaces:**
- Consumes: `attribution.TERMS / WX_CLASSES / elasticity_xy / MIN_FIT`；`fleet_summary` 返回结构（Task 3）；`plotting._cn_font()`
- Produces: `plot_budget(df, summary, out_dir, top_n, slice_label) -> str | None`、`plot_stats(df, summary, out_dir, slice_label) -> str | None`（返回写出的 png 路径；无 ok 站返回 None）；`TERM_COLORS`

- [ ] **Step 1: 写失败测试**

追加到 `test_attribution.py`：
```python
def _ok_frame(n=8, online=True, coords=True):
    rows = []
    for i in range(n):
        kw = _case(pr_true=0.1, pr_pred=0.09 + 0.01 * i, pr_rev=0.1, pr_on=0.105 if online else None,
                   g_bias=0.9 + 0.05 * i)
        on = {"power": kw.pop("online_pw"), "ghi": kw.pop("online_ghi")} if online else None
        rows.append(at.station_row(f"s{i}", kw["pred"], kw["truth"], kw["g_pred"], kw["g_true"],
                                   kw["hist_pw"], kw["hist_ghi"], on, (LAT, LON) if coords else None, D, WIN))
    return at.attribution_frame(rows, D, "D+1")


def test_plots_write_both_figures(tmp_path):
    from pvcore.plots_attribution import plot_budget, plot_stats
    df = _ok_frame()
    s = at.fleet_summary(df)
    assert os.path.exists(plot_budget(df, s, str(tmp_path), 30, "D+1"))
    assert os.path.exists(plot_stats(df, s, str(tmp_path), "D+1"))


def test_plots_survive_no_online_history_no_coords_and_a_small_fleet(tmp_path):
    """govern 整列 NaN、wx_class 全空、ok 站 < 5（弹性不拟合）三件事同时发生也要出图。"""
    from pvcore.plots_attribution import plot_budget, plot_stats
    df = _ok_frame(n=3, online=False, coords=False)
    s = at.fleet_summary(df)
    assert os.path.exists(plot_budget(df, s, str(tmp_path), 30, "D+1"))
    assert os.path.exists(plot_stats(df, s, str(tmp_path), "D+1"))


def test_plot_budget_truncates_to_top_n_by_abs_total(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from pvcore.plots_attribution import _budget_rows
    df = _ok_frame(n=8)
    d, note = _budget_rows(df[df.attr_status == "ok"], 3)
    assert len(d) == 3 and "3 of 8" in note
    assert set(d["station"]) == set(df.reindex(df["total"].abs().sort_values(ascending=False).index)
                                    .head(3)["station"])
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py -k plot`
Expected: FAIL（`ModuleNotFoundError: No module named 'pvcore.plots_attribution'`）

- [ ] **Step 3: 实现**

新建 `pvcore/plots_attribution.py`：
```python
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
                    xycoords=("data", "axes fraction"), xytext=(0, -38), textcoords="offset points",
                    ha="center", fontsize=8)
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: 24 passed

- [ ] **Step 5: 目检一张图**

Run:
```bash
$PY - <<'EOF'
import sys; sys.path.insert(0, ".")
import test_attribution as T
from pvcore import attribution as at
from pvcore.plots_attribution import plot_budget, plot_stats
df = T._ok_frame(); s = at.fleet_summary(df)
print(plot_budget(df, s, "<scratch>", 30, "D+1"), plot_stats(df, s, "<scratch>", "D+1"))
EOF
```
打开两张 png 看：四色条方向正确、总偏差黑点落在条的净和处、B 面板注释不压 x 轴标签、C 两条回归线 + 斜率 1 虚线、D 分组条。
（`<scratch>` = 会话 scratchpad 目录，不要写进项目。）

- [ ] **Step 6: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿

---

### Task 6: 接入主流程（`--attribution`）

**Files:**
- Modify: `station_analysis_short.py`（参数、线上历史加载条件、经纬度、`run_analysis` 调用）
- Modify: `pvcore/short_analysis.py`（`run_analysis` 签名、逐站收行、循环后出报告）
- Test: `test_attribution.py`（追加端到端）

**Interfaces:**
- Consumes: `attribution.station_row`、`attribution.report_attribution`（Task 4）；`counterfactual.kt_coords_from_info(info_map, stations, verbose=True) -> {str: (lat, lon)}`；`counterfactual.CF_PRED_COL_TEMPLATE`
- Produces: `run_analysis(..., kt_preds=None, online_hist=None, attr_coords=None, report_date=None)`；CLI `--attribution`

- [ ] **Step 1: 写失败测试（端到端，用 make_mocks 现产数据）**

追加到 `test_attribution.py`：
```python
MOCKS = os.path.join(HERE, "make_mocks.py")


@pytest.fixture
def mock_dir(tmp_path):
    r = subprocess.run([sys.executable, MOCKS, "--out-dir", str(tmp_path), "--stations", "8"],
                       cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return tmp_path


def _run_attr(wd, extra=()):
    r = subprocess.run(
        [sys.executable, SCRIPT, "--input", str(wd / "mock_input.parquet"),
         "--predict", str(wd / "mock_predict.parquet"), "--out-dir", str(wd / "out"),
         "--attribution", "--no-station-plots"] + list(extra),
        cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def _online_scaled(wd, factor):
    """线上历史 = input 历史 × factor（不带 GHI 列 -> 退回 input GHI），govern 应恰为 log(factor)。"""
    d = pd.read_parquet(wd / "mock_input.parquet", columns=["station", "timestamp_win", "observe_power"])
    d["observe_power"] = d["observe_power"].map(lambda a: (np.asarray(a, float) * factor).tolist())
    p = wd / "online.parquet"
    d.to_parquet(p)
    return p


def test_attribution_end_to_end_both_slices(mock_dir):
    p = _online_scaled(mock_dir, 1.1)
    r = _run_attr(mock_dir, ["--info-csv", str(mock_dir / "mock_info.csv"), "--online-hist", str(p)])
    for sl in ("D+1", "D+4"):
        sub = mock_dir / "out" / "20260715" / sl
        df = pd.read_csv(sub / "attribution.csv")
        assert len(df) == 8 and (df["attr_status"] == "ok").all() and (df["slice"] == sl).all()
        assert np.allclose(df["govern"], math.log(1.1))
        assert np.allclose(df["total"], df[list(at.TERMS)].sum(axis=1), atol=1e-9)
        assert df["wx_class"].isin(at.WX_CLASSES).all()
        assert (sub / "attribution_budget.png").exists() and (sub / "attribution_stats.png").exists()
    assert r.stdout.count("[attr] nwp") == 2


def test_attribution_reads_online_history_even_with_no_plots(mock_dir):
    p = _online_scaled(mock_dir, 1.1)
    r = _run_attr(mock_dir, ["--no-plots", "--online-hist", str(p)])
    df = pd.read_csv(mock_dir / "out" / "20260715" / "D+1" / "attribution.csv")
    assert (df["hist_source"] == "online").all()
    assert not (mock_dir / "out" / "20260715" / "D+1" / "attribution_budget.png").exists()
    assert "no usable LATITUDE/LONGITUDE" in r.stdout            # 没给 --info-csv


def test_attribution_without_online_history_says_so(mock_dir):
    r = _run_attr(mock_dir, ["--no-plots"])
    assert "no --online-hist" in r.stdout
    df = pd.read_csv(mock_dir / "out" / "20260715" / "D+1" / "attribution.csv")
    assert (df["hist_source"] == "input").all() and df["govern"].isna().all()


def test_attribution_station_missing_from_predict_is_no_pred(mock_dir):
    pred = pd.read_parquet(mock_dir / "mock_predict.parquet")
    victim = [c for c in pred.columns if c != "dtime"][0]
    pred.drop(columns=[victim]).to_parquet(mock_dir / "mock_predict.parquet")
    _run_attr(mock_dir, ["--no-plots"])
    df = pd.read_csv(mock_dir / "out" / "20260715" / "D+1" / "attribution.csv")
    assert (df["attr_status"] == "no_pred").sum() == 1 and (df["attr_status"] == "ok").sum() == 7


def test_attribution_off_by_default(mock_dir):
    r = subprocess.run(
        [sys.executable, SCRIPT, "--input", str(mock_dir / "mock_input.parquet"),
         "--predict", str(mock_dir / "mock_predict.parquet"), "--out-dir", str(mock_dir / "out"), "--no-plots"],
        cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0
    assert not (mock_dir / "out" / "20260715" / "D+1" / "attribution.csv").exists()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py -k "end_to_end or no_plots or without_online or no_pred or off_by_default"`
Expected: FAIL（`unrecognized arguments: --attribution`），`test_attribution_off_by_default` 可能已通过。

- [ ] **Step 3: 实现 `station_analysis_short.py`**

在 `--online-hist` 参数之后加：
```python
    ap.add_argument("--attribution", action="store_true",
                    help="宏观归因：每个切片把每站日电量偏差恒等拆成 nwp / model / govern / drift 四项"
                         "（log(E_p/E_t) = log(G_p/G_t) + log(PR_p/PR_on) + log(PR_on/PR_rev) + log(PR_rev/PR_t)），"
                         "出 attribution.csv + attribution_budget.png + attribution_stats.png。"
                         "govern 需要 --online-hist；天气分组与 sigma_k/dk 需要 --info-csv 的经纬度")
```

把线上历史加载块整体替换为：
```python
    # 线上历史与切片无关，只读一次；画左下面板或做归因（govern 项）时才需要
    online_hist = None
    if args.online_hist and (args.attribution or not (args.no_plots or args.no_station_plots)):
        from pvcore.online_hist import load_online_history
        print(f"  [online-hist] reading {args.online_hist}")
        online_hist = load_online_history(args.online_hist, inp, pd.Timestamp(report_name),
                                          args.station_col, args.win_col, "observe_power", step)

    attr_coords = {}
    if args.attribution:
        stations_all = pd.unique(inp[args.station_col])
        attr_coords = kt_coords_from_info(info_map, stations_all, verbose=False) if info_map else {}
        if not attr_coords:
            print("  [attr] no usable LATITUDE/LONGITUDE (--info-csv) -> no K_d / weather class: panel D and "
                  "sigma_k/dk columns empty; the four-term split still runs")
        elif len(attr_coords) < len(stations_all):
            miss = sorted(str(s) for s in stations_all if str(s) not in attr_coords)
            print(f"  [attr] {len(miss)} station(s) without coordinates -> no weather columns for "
                  f"{miss[:10]}{' ...' if len(miss) > 10 else ''}")
        if not args.online_hist:
            print("  [attr] no --online-hist -> govern term n/a, model term measured against the input "
                  "(revised) history instead of what the model saw")
```

`run_analysis(...)` 调用改为：
```python
        run_analysis(inp, pred, args, step, active_pairs, have_ghi, cap_map, gccap_map, city_map,
                     sub_out, (start, end), label, cf_base, cf_swap_pred, swap_label, raw_hist,
                     kt_preds, online_hist, attr_coords=attr_coords, report_date=pd.Timestamp(report_name))
```

- [ ] **Step 4: 实现 `pvcore/short_analysis.py`**

import 区：
```python
from .attribution import report_attribution, station_row
from .counterfactual import (CF_PRED_COL_TEMPLATE, cf_kt_station, cf_report_summary, cf_station,
                             kt_report_summary, local_base_line)
```

在 `run_analysis` 定义之前新增：
```python
def _attr_row(st, sub, wins, ser, pred, col, args, step, win, online_hist, coords, report_date,
              cf_base, cf_swap_pred):
    """一站的归因输入：已有列摊平成 Series，交给 attribution.station_row 做纯计算。缺列 -> None，由它记状态。"""
    def hist(c):
        return series_from_lists_history(wins, sub[c].to_numpy(), step) if c in sub.columns else None

    def fut(c):
        return ser(c) if c in sub.columns else None

    cf_pair = None
    ccol = CF_PRED_COL_TEMPLATE.format(station=st)
    if (cf_base is not None and cf_swap_pred is not None
            and ccol in cf_base.columns and ccol in cf_swap_pred.columns):
        cf_pair = (cf_base[ccol].dropna(), cf_swap_pred[ccol].dropna())
    return station_row(st, pred[col].dropna() if col is not None else None, fut(args.power_col),
                       fut(args.ghi_pred), fut(args.ghi_true), hist("observe_power"), hist("GHI_SOLARGIS"),
                       (online_hist or {}).get(str(st)), (coords or {}).get(str(st)), report_date, win,
                       args.cf_kt_tz_offset, cf_pair)
```

签名：
```python
def run_analysis(inp, pred, args, step, active_pairs, have_ghi, cap_map, gccap_map, city_map,
                 out_dir, win, label, cf_base=None, cf_swap_pred=None, swap_label="GHI", raw_hist=None,
                 kt_preds=None, online_hist=None, attr_coords=None, report_date=None):
```
文档串末尾加一句：`args.attribution 时逐站收归因行，切片末写 attribution.csv + 两张归因图（attr_coords={站:(lat,lon)}、report_date=起报日）。`

在 `fleet_recs, hourly = [], {}` 下一行加 `attr_rows = []`。

在逐站循环里 `fleet_recs.append(rec)` 之前加：
```python
        if getattr(args, "attribution", False):
            attr_rows.append(_attr_row(st, sub, wins, ser, pred, col, args, step, win, online_hist,
                                       attr_coords, report_date, cf_base, cf_swap_pred))
```

在「K_t 乘性扫描的舰队视图」块之后、`if not power_rows and not feat_rows and fleet_img is None:` 之前加：
```python
    # ---------------- 宏观归因（全切片全站一起统计）----------------
    if attr_rows:
        report_attribution(attr_rows, out_dir, label, report_date, args.top_n, args.no_plots, pfx)
```

- [ ] **Step 5: 跑测试确认通过**

Run: `$PY -m pytest -q -p no:cacheprovider test_attribution.py`
Expected: 29 passed

- [ ] **Step 6: 全套回归 + 真跑一次 mock 看图**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿

Run:
```bash
$PY make_mocks.py --out-dir <scratch>/m && $PY station_analysis_short.py --input <scratch>/m/mock_input.parquet \
  --predict <scratch>/m/mock_predict.parquet --info-csv <scratch>/m/mock_info.csv --out-dir <scratch>/o \
  --attribution --no-station-plots
```
打开 `<scratch>/o/20260715/D+1/attribution_budget.png` 和 `attribution_stats.png` 目检。mock 每站带固定 GHI 预报乘性偏差（`make_mocks.STATIONS`，0.80–1.30），图 A 的橙色 nwp 段应当逐站可见且方向随偏差正负变化——若 nwp 全为 0，说明 G_p/G_t 取错了列。

---

### Task 7: 文档

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-09-28-short-attribution-design.md`

- [ ] **Step 1: README 加一节**

在「### ⑧ 线上历史功率叠加线」之后、「## 时间对齐」之前插入：
````markdown
### ⑨ 宏观归因（`--attribution`，模块 `pvcore/attribution.py` + `pvcore/plots_attribution.py`）

回答「全场的功率偏差主要是谁的锅」。D+1、D+4 各自全部站一起统计，每站一个切片拆一行：

```
log(E_p/E_t) = log(G_p/G_t) + log(PR_p/PR_on) + log(PR_on/PR_rev) + log(PR_rev/PR_t)
   total          nwp           model             govern             drift
```

- `E`/`G` = 公共有效时点上的功率 / GHI 逐点均值；`PR = E/G`（每单位辐照出多少电）。
- `PR_on` = 线上历史（`--online-hist`，模型推理当时看到的）；`PR_rev` = input 的 `observe_power`（7 天后治理修订版，与真值同口径）；`PR_t` = 预测日真值。
- **恒等式**：四项严格相加等于 total（代码断言）。log 比 ≈ 相对偏差，+0.10 ≈ +10%。
- **读法**：nwp = 天气预报偏（H2）；model = 模型把辐照换成功率时比它当时看到的历史高/低（H3）；govern = 数据治理事后改了历史（H4）；drift = 同一口径下预测日与历史不同（天气类型变化，H1）。
- **跟随弹性**：跨站回归 `log(E_day/E_hist)` ~ `log(G_day/G_hist)`，模型侧 β_model vs 真值侧 β_true。β_model 显著小于 β_true = 天气变了、NWP 也报了，模型却没跟上（锚定历史）。站数 < 5 不拟合。
- 无线上历史的站：`govern` 为空（不是 0），model 以修订版历史为基准，图 A 站名带 `*`。
- 需要 `--info-csv` 经纬度才有 `sigma_k`（历史 D-6..D-1 日晴空指数标准差）、`dk_true/dk_pred`（预测日相对历史均值的变化）、`wx_class`（clear ≥0.6 / partly / overcast <0.3）和图 D。
- **单日局限**：同一天全省天气同步，图 C/D 的检验效力弱；CSV 每行带 `report_date/slice`，多天拼接即可复用。

产物（每个切片目录）：`attribution.csv`（`attr_status` ∈ ok/no_pred/no_truth/no_ghi/no_hist/nonpositive）、`attribution_budget.png`（图 A：逐站四色误差预算 + 全场中位数与 CI）、`attribution_stats.png`（B 四项分布 + 符号检验，C 跟随弹性，D 按天气类型）。开了 `--counterfactual` 时 CSV 多 `nwp_cf` 列、图 B 多一列，与 nwp 对照。

```bash
./run_short.sh nanwang --attribution --online-hist /path/to/hw_nuoya_ds_..._short_....parquet
```
````

README「直接调」代码块里 `--online-hist` 那行下面加：
```
  [--attribution]                                               # 宏观归因：四项拆分 + 弹性 + 天气分组（每切片一份）
```

README「代码结构」树里 `online_hist.py` 那行改为：
```
    ├── online_hist.py     线上 ds_data_online 历史功率（`--online-hist`）
    ├── attribution.py     宏观归因：四项恒等拆分、天气量、符号检验/bootstrap、跟随弹性
    └── plots_attribution.py  归因图：误差预算条 + 分布/弹性/天气三宫格
```

- [ ] **Step 2: spec 同步实现细节**

spec「### 天气量」一节把 `wx_class：真实 K_d ≥0.6 晴 / 0.3–0.6 多云 / <0.3 阴` 改为 `wx_class：真实 K_d ≥0.6 clear / 0.3–0.6 partly / <0.3 overcast（英文：图上无中文字形）`；「## 4. 产物」中 CSV 列表替换为 `ATTR_COLS`：`report_date, slice, station, hist_source, attr_status, total, nwp, model, govern, drift, E_p, E_t, G_p, G_t, E_on, G_on, E_rev, G_rev, PR_p, PR_t, PR_on, PR_rev, sigma_k, dk_true, dk_pred, kd_true, kd_pred, wx_class[, nwp_cf]`。

- [ ] **Step 3: 全套回归**

Run: `$PY -m pytest -q -p no:cacheprovider`
Expected: 全绿
