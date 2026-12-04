# 短期分析：TXT 真值 + ds 格式多模型预测 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 右下角功率面板的真值改读南网宽表 TXT（`{hist-root}/{D+5}/IN/...`），预测改读 ds 格式 parquet（每站每模型一个 480 点 list），面板从首个预测点画到切片末、切片日橘色高亮、多模型多线；CSV 指标只用一个主模型。

**Architecture:** 新增 `pvcore/inputs.load_ds_predict` 把 ds 表转成「每模型一个 `dtime × predict_power_<站>` 帧」，主模型帧顶替现有 `pred` 的位置，下游指标 / 复现闸 / 反事实 / K_t 全部不改；真值由 `history_raw.load_raw_history(folder_date=D+5)` 读出后以 `truth_map` 传进 `run_analysis`，替换原来的 `ser(args.power_col)`。绘图层只改 `_draw_win_panel`（多一组 `bands`）与 `plot_station_combined`（三行布局）。

**Tech Stack:** Python 3.10，pandas / numpy / pyarrow / matplotlib，pytest（子进程端到端 + 纯函数单测）。

**Spec:** `docs/superpowers/specs/2026-10-12-short-txt-truth-multimodel-design.md`

## Global Constraints

- 只依赖 `pandas / numpy / pyarrow / matplotlib`，不引新库；matplotlib 只在函数体内 import。
- 列名模板 `predict_power_{station}`（`CF_PRED_COL_TEMPLATE` / `--pred-col-template`）不变。
- 起报时刻锁 10:00，list 第 k 个元素落在 `timestamp_win + 15min × (k+1)`；代码按绝对时间切，**不写死索引**。
- 真值主模型 placeholder：`METRIC_MODEL_DEFAULT = "TransformersAdaptedM1Model"`，放 `pvcore/inputs.py`。
- 颜色：真值蓝 `#1f77b4`、主模型红 `#d62728`、高亮橘 `#ff7f0e` alpha 0.12、其他模型轮换 `#2ca02c #17becf #e377c2 #bcbd22 #8c564b #7f7f7f`。
- 静默失败一个不留：缺文件夹 / 缺模型列 / 列名不在表里 → `SystemExit` 并报出实际有什么；单站缺数据 → 点名告警后继续。
- 本目录**不是 git 仓库**：没有 commit 步骤，每个 Task 以「全量测试绿」收尾。
- 跑测试统一用 `.venv/bin/python -m pytest`（Task 0 建的环境）。

## Review Focus

1. predict 表某站某模型 list 全 NaN → 该模型该站无线、warn，不崩（Task 2 `test_all_nan_cell_drops_that_station_for_that_model`；Task 5 e2e warn 行）。
2. `--pred-models` 给的集合不含 `--metric-model` → SystemExit 列出可选（Task 2 `test_metric_model_must_be_in_pred_models`）。
3. 真值文件夹存在但某站没有文件 → 该站不进 CSV、面板只画预测线、PNG 照出（Task 5 `test_station_without_truth_file_gets_prediction_only_panel`）。
4. TXT 真值里有 `null` 洞 → 洞不计分、RMSE 有限（Task 4 `test_truth_null_slot_is_not_scored`）。
5. predict 的 `timestamp_win` 是字符串 / 多行里有不在 D 的 → 统一 `to_datetime`，非 D 行忽略并告警（Task 2 `test_rows_off_the_report_day_are_ignored_with_a_warning`）。

---

### Task 0: 测试环境

**Files:**
- Create: `.venv/`（项目目录下）

本机没有任何带 pandas 的 python。`/Library/Frameworks/Python.framework/Versions/3.10/bin/python3` 是 arm64 且 pip 可用。

- [ ] **Step 1: 建 venv 并装依赖**

```bash
cd "/Users/tqa946816/Documents/华为/光伏预测/短期分析"
/Library/Frameworks/Python.framework/Versions/3.10/bin/python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q pandas numpy pyarrow matplotlib pytest
.venv/bin/python -c "import pandas, pyarrow, matplotlib, pytest; print('ok')"
```
Expected: `ok`

- [ ] **Step 2: 跑基线**

```bash
.venv/bin/python -m pytest -q
```
Expected: 全部 PASS（这是改动前的基线；若有失败先记下，不在本计划范围内修）。

---

### Task 1: `history_raw.load_raw_history` 加 `folder_date` 与 `tag`

**Files:**
- Modify: `pvcore/history_raw.py:127-180`（`load_raw_history`）、`:181-250`（`_report_area` / `_report`）
- Test: `test_history_avail_power.py`

**Interfaces:**
- Produces: `load_raw_history(root, stations, t_start, t_end, tjlx=1, verbose=True, area_id=None, folder_date=None, tag="hist-raw") -> dict`。`folder_date=None` 维持原行为（开 `t_end` 那天的文件夹）；给了就开 `{root}/{folder_date:%Y-%m-%d}/IN/`。所有日志前缀 `[hist-raw]` 变成 `[{tag}]`。

- [ ] **Step 1: 写失败测试**

在 `test_history_avail_power.py` 末尾追加：

```python
def test_load_raw_history_folder_date_opens_that_folder_not_t_end(tmp_path):
    """folder_date 显式给出时开它，而不是 t_end 那天：真值要读 D+5 的累积文件，窗口却是 D..D+5。"""
    write_wide(str(tmp_path), "2026-08-11", "1358", [(1, {c: "1.0" for c in VCOLS}, "2026-08-11")])
    write_wide(str(tmp_path), "2026-08-16", "1358",
               [(1, {c: "1.0" for c in VCOLS}, "2026-08-11"),
                (1, {c: "7.0" for c in VCOLS}, "2026-08-12")])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-13 00:00"),
                               tjlx=1, verbose=False, folder_date=pd.Timestamp("2026-08-16"))
    s = got["plant_guangfu1358"]
    assert s[pd.Timestamp("2026-08-12 12:00")] == 7.0        # 只有 08-16 那份才有 08-12 这一行


def test_load_raw_history_tag_prefixes_every_log_line(tmp_path, capsys):
    """tag 换掉日志前缀：真值那一趟打 [truth]，不能和左下角的 [hist-raw] 混在一起。"""
    write_wide(str(tmp_path), "2026-08-11", "1358", [(1, {c: "1.0" for c in VCOLS})])
    hap.load_raw_history(str(tmp_path), ["plant_guangfu1358", "plant_guangfu9999"],
                         pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-11 23:45"),
                         tjlx=1, tag="truth")
    out = capsys.readouterr().out
    assert "[truth] plant_guangfu1358: 96 pts" in out
    assert "[truth] no " in out                               # 9999 没文件，也用新前缀点名
    assert "[hist-raw]" not in out
```

- [ ] **Step 2: 跑，确认失败**

```bash
.venv/bin/python -m pytest test_history_avail_power.py -q -k "folder_date or tag_prefixes"
```
Expected: FAIL，`unexpected keyword argument 'folder_date'`。

- [ ] **Step 3: 实现**

`pvcore/history_raw.py`：

1. `load_raw_history` 签名改为
   ```python
   def load_raw_history(root, stations, t_start, t_end, tjlx: int = 1, verbose: bool = True,
                        area_id=None, folder_date=None, tag: str = "hist-raw") -> dict:
   ```
   docstring 末尾加一句：`folder_date 给出时开那个日期的文件夹（真值读 D+5 那份）；tag 是日志前缀。`
   把
   ```python
   in_dir = os.path.join(root, f"{t_end.normalize():%Y-%m-%d}", "IN")
   ```
   改成
   ```python
   day = pd.Timestamp(folder_date).normalize() if folder_date is not None else t_end.normalize()
   in_dir = os.path.join(root, f"{day:%Y-%m-%d}", "IN")
   ```
   末尾调用改为 `_report(out, in_dir, miss_station, miss_tjlx, off_window, short, t_start, t_end, tjlx, area_diag, tag)`。
2. `_report_area(in_dir, area_diag)` → `_report_area(in_dir, area_diag, tag="hist-raw")`；`_report(..., area_diag=None)` → `_report(..., area_diag=None, tag="hist-raw")`，内部 `_report_area(in_dir, area_diag, tag)`。
3. 两个函数体内 **10 处** `[hist-raw]` 字面量全部改成 `[{tag}]`（它们都已是 f-string）。改完 `grep -c "hist-raw" pvcore/history_raw.py` 应只剩签名默认值那 2 处。
4. `_report` 里「文件回溯得不够早」那句的结尾 `-> the raw line starts later than the blue one` 改成 `-> that line starts later than the window`（真值那一趟也会走到这里，不能再说「橙线比蓝线晚」）。`test_warns_when_the_file_does_not_reach_back_far_enough` 只断言前半句，不受影响。

- [ ] **Step 4: 跑全文件**

```bash
.venv/bin/python -m pytest test_history_avail_power.py -q
```
Expected: 全部 PASS。

---

### Task 2: `inputs.load_ds_predict`：ds 表 → 每模型一个 dtime×站 帧

**Files:**
- Modify: `pvcore/inputs.py`（末尾追加）
- Create: `test_ds_predict.py`

**Interfaces:**
- Produces:
  ```python
  METRIC_MODEL_DEFAULT = "TransformersAdaptedM1Model"
  def ds_model_columns(df, station_col, win_col) -> list[str]
  def load_ds_predict(path, args, report_day, step) -> tuple[dict, list, str]
      # -> (frames {model: DataFrame(index=dtime, columns=pred_col_template.format(station=st))},
      #     models [画图顺序], metric_model)
  ```
  `args` 需要 `station_col, win_col, pred_col_template, pred_models, metric_model, dtime_col`。

- [ ] **Step 1: 写失败测试**

新建 `test_ds_predict.py`：

```python
"""pvcore.inputs.load_ds_predict：ds 格式 predict 表（每站一行、每模型一个 480 点 list）→ 每模型一个 dtime×站 帧。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pvcore.inputs import METRIC_MODEL_DEFAULT, ds_model_columns, load_ds_predict

STEP = pd.Timedelta("15min")
D = pd.Timestamp("2026-10-12")
T0 = D + pd.Timedelta(hours=10)


def _args(**over):
    base = dict(station_col="station", win_col="timestamp_win", pred_col_template="predict_power_{station}",
                pred_models=None, metric_model="A", dtime_col="dtime")
    base.update(over)
    return SimpleNamespace(**base)


def _ds(wd, rows, name="pred.parquet"):
    p = wd / name
    pd.DataFrame(rows).to_parquet(p, index=False)
    return str(p)


def _lst(n=480, base=0.0):
    return [float(base + k) for k in range(n)]


def test_default_metric_model_is_the_placeholder():
    assert METRIC_MODEL_DEFAULT == "TransformersAdaptedM1Model"


def test_model_columns_are_the_list_columns_only(tmp_path):
    df = pd.DataFrame([{"station": "s1", "timestamp_win": T0, "A": _lst(), "B": _lst(), "note": "x", "cap": 1.0}])
    assert ds_model_columns(df, "station", "timestamp_win") == ["A", "B"]


def test_frames_map_index_k_to_t0_plus_15min_times_k_plus_1(tmp_path):
    """第 k 个元素落在 t0 + 15min x (k+1)：D+1 整天 = [55:151]，D+4 整天 = [343:439]。"""
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst()}])
    frames, models, metric = load_ds_predict(p, _args(), D, STEP)
    s = frames["A"]["predict_power_s1"]
    assert models == ["A"] and metric == "A"
    assert s.index[0] == T0 + STEP and s.index[-1] == T0 + 480 * STEP
    d1 = s[(s.index >= D + pd.Timedelta(days=1)) & (s.index < D + pd.Timedelta(days=2))]
    d4 = s[(s.index >= D + pd.Timedelta(days=4)) & (s.index < D + pd.Timedelta(days=5))]
    assert d1.tolist() == _lst()[55:151]
    assert d4.tolist() == _lst()[343:439]
    assert frames["A"].index.name == "dtime"


def test_each_model_gets_its_own_frame_with_a_column_per_station(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst(), "B": _lst(base=100)},
                       {"station": "s2", "timestamp_win": T0, "A": _lst(base=5), "B": _lst(base=105)}])
    frames, models, _ = load_ds_predict(p, _args(), D, STEP)
    assert models == ["A", "B"]
    assert list(frames["A"].columns) == ["predict_power_s1", "predict_power_s2"]
    assert frames["B"]["predict_power_s2"].iloc[0] == 105.0


def test_pred_models_selects_and_orders(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst(), "B": _lst(), "C": _lst()}])
    frames, models, metric = load_ds_predict(p, _args(pred_models="C,A", metric_model="A"), D, STEP)
    assert models == ["C", "A"] and set(frames) == {"C", "A"} and metric == "A"


def test_pred_models_unknown_name_lists_what_exists(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst()}])
    with pytest.raises(SystemExit) as e:
        load_ds_predict(p, _args(pred_models="A,Zed"), D, STEP)
    assert "Zed" in str(e.value) and "['A']" in str(e.value)


def test_metric_model_missing_lists_what_exists(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst()}])
    with pytest.raises(SystemExit) as e:
        load_ds_predict(p, _args(metric_model="TransformersAdaptedM1Model"), D, STEP)
    assert "--metric-model" in str(e.value) and "['A']" in str(e.value)


def test_metric_model_must_be_in_pred_models(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst(), "B": _lst()}])
    with pytest.raises(SystemExit) as e:
        load_ds_predict(p, _args(pred_models="B", metric_model="A"), D, STEP)
    assert "--metric-model" in str(e.value)


def test_no_model_column_is_a_hard_error(tmp_path):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "note": "x"}])
    with pytest.raises(SystemExit) as e:
        load_ds_predict(p, _args(), D, STEP)
    assert "no model column" in str(e.value)


def test_rows_off_the_report_day_are_ignored_with_a_warning(tmp_path, capsys):
    """同站多行：只取 timestamp_win 落在起报日的那一行，其余行告警忽略；字符串时间也要能读。"""
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": "2026-10-12 10:00:00", "A": _lst()},
                       {"station": "s1", "timestamp_win": "2026-10-11 10:00:00", "A": _lst(base=999)}])
    frames, _, _ = load_ds_predict(p, _args(), D, STEP)
    s = frames["A"]["predict_power_s1"]
    assert s.iloc[0] == 0.0 and len(s) == 480               # 10-11 那行的 999 没混进来、也没被平均
    out = capsys.readouterr().out
    assert "[predict] 1 row(s)" in out and "not on 2026-10-12" in out and "ignored" in out


def test_all_nan_cell_drops_that_station_for_that_model(tmp_path, capsys):
    p = _ds(tmp_path, [{"station": "s1", "timestamp_win": T0, "A": _lst(), "B": [float("nan")] * 480},
                       {"station": "s2", "timestamp_win": T0, "A": _lst(), "B": _lst()}])
    frames, _, _ = load_ds_predict(p, _args(), D, STEP)
    assert list(frames["B"].columns) == ["predict_power_s2"]
    assert "[predict] model 'B': no finite point for station(s) ['s1']" in capsys.readouterr().out


def test_missing_required_columns_is_a_hard_error(tmp_path):
    p = _ds(tmp_path, [{"plant": "s1", "timestamp_win": T0, "A": _lst()}])
    with pytest.raises(SystemExit) as e:
        load_ds_predict(p, _args(), D, STEP)
    assert "station" in str(e.value)
```

- [ ] **Step 2: 跑，确认失败**

```bash
.venv/bin/python -m pytest test_ds_predict.py -q
```
Expected: 全部 FAIL，`ImportError: cannot import name 'METRIC_MODEL_DEFAULT'`。

- [ ] **Step 3: 实现**

`pvcore/inputs.py` 顶部 import 补 `import numpy as np` 与 `from .timeseries import series_from_lists`，末尾追加：

```python
# ---------------------------------------------------------------- ds 格式 predict 表
METRIC_MODEL_DEFAULT = "TransformersAdaptedM1Model"   # 算 CSV 指标的模型列；placeholder，用户定了再改这里或传 --metric-model


def _is_list_cell(v) -> bool:
    return v is not None and np.ndim(v) > 0


def ds_model_columns(df, station_col, win_col) -> list:
    """ds 表里的模型列 = 除 station / timestamp_win 外、至少有一个单元格是 list 的列，按表里顺序。"""
    out = []
    for c in df.columns:
        if c in (station_col, win_col):
            continue
        if any(_is_list_cell(v) for v in df[c]):
            out.append(str(c))
    return out


def load_ds_predict(path, args, report_day, step):
    """ds 格式预测表 -> (frames, models, metric_model)。

    表：每行一个 (站, timestamp_win)，模型列每格是长 480 的 list，第 k 个元素落在 timestamp_win + step x (k+1)
    （与 input 表正向列同构，所以直接用 series_from_lists 摊平）。
    frames = {模型: DataFrame(index=dtime, columns=args.pred_col_template.format(station=站))}；
    主模型的帧就顶在现有 `pred` 的位置，下游指标 / 复现闸 / 反事实一行不改，其余模型只画线。
    只收 timestamp_win 落在 report_day 的行（其余行忽略并告警 —— 相邻起报日重叠时段若混进来会被 groupby 平均掉）。
    模型列 / --pred-models / --metric-model 对不上 -> SystemExit 并列出表里实际有哪些。"""
    df = pd.read_parquet(path)
    missing = [c for c in (args.station_col, args.win_col) if c not in df.columns]
    if missing:
        raise SystemExit(f"predict table missing column(s) {missing}; actual columns: {list(df.columns)[:30]}")
    df[args.win_col] = pd.to_datetime(df[args.win_col])
    models = ds_model_columns(df, args.station_col, args.win_col)
    if not models:
        raise SystemExit(f"predict table has no model column (a list-valued column other than "
                         f"'{args.station_col}' / '{args.win_col}'); columns: {list(df.columns)[:30]}")
    if getattr(args, "pred_models", None):
        wanted = [m.strip() for m in args.pred_models.split(",") if m.strip()]
        bad = [m for m in wanted if m not in models]
        if bad:
            raise SystemExit(f"--pred-models {bad} not in the predict table; model columns there: {models}")
        models = wanted
    metric = args.metric_model
    if metric not in models:
        raise SystemExit(f"--metric-model '{metric}' is not among the model columns to plot {models} "
                         f"(set --metric-model / --pred-models so the metric model is in the plotted set)")

    day = pd.Timestamp(report_day).normalize()
    on_day = df[args.win_col].dt.normalize() == day
    if (~on_day).any():
        print(f"  [predict] {int((~on_day).sum())} row(s) whose {args.win_col} is not on {day:%Y-%m-%d} "
              f"ignored (only the report-day 起报 is used)")
    df = df[on_day]

    frames = {}
    for m in models:
        cols, empty = {}, []
        for st, g in df.groupby(args.station_col, sort=False):
            s = series_from_lists(g[args.win_col].to_numpy(), g[m].to_numpy(), step)
            if s.empty:
                empty.append(str(st))
                continue
            cols[args.pred_col_template.format(station=st)] = s
        if empty:
            print(f"  [predict] model '{m}': no finite point for station(s) {empty[:10]}"
                  f"{' ...' if len(empty) > 10 else ''} -> no line / no score for them")
        f = pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()
        f.index.name = args.dtime_col
        frames[m] = f
    return frames, models, metric
```

- [ ] **Step 4: 跑**

```bash
.venv/bin/python -m pytest test_ds_predict.py -q
```
Expected: 全部 PASS。

---

### Task 3: 测试辅助：ds predict 与 TXT 真值的写入器

**Files:**
- Modify: `test_station_analysis_short.py:25-42`（常量与 `_run` 之后插入辅助）

**Interfaces:**
- Produces（供 Task 4 迁移全部 fixture）:
  ```python
  M1 = "M1"                                      # 测试里的缺省主模型列名
  def _ds_list(t0, points, n=480) -> list        # {时刻: 值} -> 长 n 的 list，缺的位置 NaN
  def _write_ds_predict(wd, t0, models, name="predict.parquet")   # models = {模型: {站: {时刻: 值}}}
  def _write_truth_txt(wd, D, truth, tjlx=(0, 1), folder_offset=5, root="jt", area_id="GUANGXI") -> Path
      # truth = {站: {时刻: 值}}；写到 {wd}/{root}/{D+folder_offset}/IN/{plantid}/宽表；province 站写 AREA 文件
  ```

- [ ] **Step 1: 写失败测试（辅助自身的往返）**

在 `_run` 之后插入：

```python
M1 = "M1"


def _ds_list(t0, points, n=480):
    """{绝对时刻: 值} -> 长 n 的 list，第 k 个元素落在 t0 + 15min x (k+1)；没给的时刻填 NaN（series_from_lists 会跳过）。"""
    out = [float("nan")] * n
    for t, v in points.items():
        k = int((pd.Timestamp(t) - pd.Timestamp(t0)) / pd.Timedelta("15min")) - 1
        assert 0 <= k < n, (t, k)
        out[k] = float(v)
    return out


def _write_ds_predict(wd, t0, models, name="predict.parquet"):
    """ds 格式 predict：每站一行、timestamp_win = t0、每模型一列 480 点 list。models = {模型: {站: {时刻: 值}}}。"""
    stations = []
    for per_st in models.values():
        stations += [s for s in per_st if s not in stations]
    rows = []
    for st in stations:
        row = {"station": st, "timestamp_win": pd.Timestamp(t0)}
        for m, per_st in models.items():
            row[m] = _ds_list(t0, per_st[st]) if st in per_st else None
        rows.append(row)
    pd.DataFrame(rows).to_parquet(wd / name, index=False)


def _write_truth_txt(wd, D, truth, tjlx=(0, 1), folder_offset=5, root="jt", area_id="GUANGXI"):
    """功率真值宽表：{wd}/{root}/{D+folder_offset}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt，
    每天一行、没给的槽位写 null；tjlx 里每个统计类型各写一行同值。truth = {站: {时刻: 值}}，
    plantid = 站名末尾数字（station1 -> 1，c2 -> 2）；站名带 province 的写 IN/ 下的 AREA 文件（AreaID=area_id）。
    truth 为空也要把文件夹建出来（脚本先检查文件夹存在）。返回 root 路径。"""
    from pvcore import history_raw as hap
    folder = (pd.Timestamp(D).normalize() + pd.Timedelta(days=folder_offset)).strftime("%Y-%m-%d")
    vcols = [f"V{h:02d}{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
    in_dir = wd / root / folder / "IN"
    in_dir.mkdir(parents=True, exist_ok=True)
    for st, pts in truth.items():
        area = hap.is_area_station(st)
        ident = area_id if area else hap.station_to_plant_id(st)
        path = in_dir / hap.AREA_WIDE_FILENAME if area else in_dir / ident / hap.WIDE_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        by_day = {}
        for t, v in pts.items():
            t = pd.Timestamp(t)
            by_day.setdefault(t.strftime("%Y-%m-%d"), {})[f"V{t.hour:02d}{t.minute:02d}"] = v
        lines = [" ".join(["AreaID" if area else "PlantID", "PDate", "Tjlx"] + vcols)]
        for day in sorted(by_day):
            for tj in (tjlx if isinstance(tjlx, (tuple, list)) else (tjlx,)):
                lines.append(" ".join([ident, day, str(tj)] + [str(by_day[day].get(c, "null")) for c in vcols]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wd / root


def test_ds_list_puts_each_point_at_t0_plus_15min_times_k_plus_1():
    t0 = pd.Timestamp("2026-07-15 10:00")
    lst = _ds_list(t0, {"2026-07-15 10:15": 1.0, "2026-07-16 00:00": 2.0})
    assert lst[0] == 1.0 and lst[55] == 2.0 and np.isnan(lst[1]) and len(lst) == 480


def test_write_truth_txt_round_trips_through_load_raw_history(tmp_path):
    from pvcore.history_raw import load_raw_history
    D = pd.Timestamp("2026-07-15")
    root = _write_truth_txt(tmp_path, D, {"station1": {"2026-07-16 10:15": 10.0, "2026-07-16 10:30": 20.0}})
    assert (root / "2026-07-20" / "IN" / "1" / "DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt").exists()
    got = load_raw_history(str(root), ["station1"], D, D + pd.Timedelta(days=5), tjlx=1, verbose=False,
                           folder_date=D + pd.Timedelta(days=5))["station1"].dropna()
    assert got.to_dict() == {pd.Timestamp("2026-07-16 10:15"): 10.0, pd.Timestamp("2026-07-16 10:30"): 20.0}
    got0 = load_raw_history(str(root), ["station1"], D, D + pd.Timedelta(days=5), tjlx=0, verbose=False,
                            folder_date=D + pd.Timedelta(days=5))["station1"].dropna()
    assert len(got0) == 2                                       # tjlx=(0,1) 两行同值


def test_write_truth_txt_area_station_goes_to_the_area_file(tmp_path):
    from pvcore.history_raw import AREA_WIDE_FILENAME
    root = _write_truth_txt(tmp_path, "2026-07-26", {"province_guangxi_solar": {"2026-07-27 10:15": 3.0}})
    text = (root / "2026-07-31" / "IN" / AREA_WIDE_FILENAME).read_text()
    assert text.startswith("AreaID PDate Tjlx") and "GUANGXI 2026-07-27 1 " in text
```

- [ ] **Step 2: 跑这三条**

```bash
.venv/bin/python -m pytest test_station_analysis_short.py -q -k "ds_list or write_truth_txt"
```
Expected: 3 PASS（纯辅助，没有生产代码依赖；`folder_date` 来自 Task 1）。

---

### Task 4: 换源：主脚本 + `run_analysis` + 全部 fixture 迁移 + mock

这是最大的一步，做完全量测试必须绿。先改生产代码，再逐个 fixture 迁移。

**Files:**
- Modify: `station_analysis_short.py`（参数、加载顺序、真值、predict）
- Modify: `pvcore/short_analysis.py:66-92`（`_attr_row`）、`:94-146`（`run_analysis` 签名与 truth）
- Modify: `make_mocks.py`
- Modify: `test_station_analysis_short.py`（所有写 `predict.parquet` 的 fixture，共 23 处；6 处自拼命令行）
- Modify: `test_attribution.py:269-343`

**Interfaces:**
- Consumes: Task 1 `load_raw_history(..., folder_date, tag)`；Task 2 `load_ds_predict`；Task 3 辅助。
- Produces: `run_analysis(..., report_date=None, truth_map=None, other_preds=None)`；`args.truth_day`（Timestamp）、`args.metric_model`、`args.pred_models`；`make_mocks.build(...) -> (inp, pred, info, truth)`、`make_mocks.write_hist_root(root, date, truth, stations)`；mock 产物多一棵 `mock_hist_root/`。

- [ ] **Step 1: 主脚本参数**

`station_analysis_short.py`：

1. import 行 `from pvcore.inputs import load_station_info, parse_capacity, parse_feature_pairs` 改为
   `from pvcore.inputs import (METRIC_MODEL_DEFAULT, load_ds_predict, load_station_info, parse_capacity, parse_feature_pairs)`。
2. `--predict` 的 help 改为：
   ```
   "ds 格式预测表：timestamp_win + station + 若干模型列（每格 480 点 list，首元素 = 起报+15min，与 input 正向列同构）。"
   "省略时必须开 --counterfactual，由本地基线推理顶上「预测」这一路（此时无对照物，不出复现闸列）"
   ```
3. `--predict` 之后加：
   ```python
   ap.add_argument("--metric-model", default=METRIC_MODEL_DEFAULT,
                   help="算 CSV 指标、进复现闸 / 反事实 / K_t 的那个模型列（右下面板红线）；其余模型列只画线")
   ap.add_argument("--pred-models", default=None,
                   help="逗号分隔，只画这些模型列、顺序即图例顺序；缺省 = 表里全部 list 列。--metric-model 必须在其中")
   ```
4. `--hist-root` 加 `required=True`，help 开头加 `"【必填】右下功率面板的真值也从这里读（见 --truth-date）。"`。
5. `--hist-tjlx` 之后加：
   ```python
   ap.add_argument("--truth-date", default=None,
                   help="右下真值读 {hist-root}/{truth-date}/IN/ 下的宽表；缺省 起报日+5。宽表累积、最后一行 = 文件夹当天，"
                        "起报日那份拿不到 D+1..D+4，所以要开更晚的。文件夹不存在直接报错，不退回起报日那份")
   ```
6. 删除 `ap.add_argument("--power-col", default="observe_power_future")`。
7. 第 138 行校验列表 `for c in (args.station_col, args.win_col, args.power_col)` 改为 `for c in (args.station_col, args.win_col)`。

- [ ] **Step 2: 主脚本加载顺序：真值 → predict → 反事实**

把原来 `pred = None ... pred = pred.groupby(...)` 那段（`--predict` 读表）整块删掉。在 `report_root = ...; args.report_root = report_root` 之后、反事实块之前插入：

```python
    D = pd.Timestamp(report_name)
    day = pd.Timedelta(days=1)

    # ---- 功率真值：南网宽表，文件夹 = --truth-date（缺省 D+5），裁到 [D 00:00, D+5 00:00] ----
    truth_day = pd.Timestamp(args.truth_date).normalize() if args.truth_date else D + 5 * day
    args.truth_day = truth_day
    if not os.path.isdir(args.hist_root):
        raise SystemExit(f"--hist-root not a directory: {args.hist_root}")
    truth_dir = os.path.join(args.hist_root, f"{truth_day:%Y-%m-%d}")
    if not os.path.isdir(truth_dir):
        have = sorted(x for x in os.listdir(args.hist_root) if os.path.isdir(os.path.join(args.hist_root, x)))
        raise SystemExit(f"truth folder {truth_dir} does not exist (--truth-date, default 起报日+5 = "
                         f"{D + 5 * day:%Y-%m-%d}); date folders under {args.hist_root}: "
                         f"{have[-15:]}{' (none)' if not have else ''}")
    from pvcore import history_raw
    print(f"  [truth] power truth = {truth_dir}/IN/<plant>/{history_raw.WIDE_FILENAME}  Tjlx={args.hist_tjlx}  "
          f"window {D:%Y-%m-%d} 00:00 -> {D + 5 * day:%Y-%m-%d} 00:00")
    truth_map = history_raw.load_raw_history(args.hist_root, pd.unique(inp[args.station_col]), D, D + 5 * day,
                                             args.hist_tjlx, area_id=args.hist_area_id,
                                             folder_date=truth_day, tag="truth")
    truth_map = {k: v.dropna() for k, v in truth_map.items()}      # null 洞不进交集，否则 RMSE 变 NaN

    # ---- 预测：ds 格式，主模型帧顶在 pred 的位置，其余模型只画线 ----
    pred, other_preds = None, {}
    if args.predict:
        frames, models, metric = load_ds_predict(args.predict, args, D, step)
        pred = frames[metric]
        other_preds = {m: frames[m] for m in models if m != metric}
        print(f"  [predict] metric model = {metric}; plotted models = {models}; "
              f"stations with a metric-model prediction = {pred.shape[1]}")
```

`os` 已 import。反事实块里 `if pred is None:` 分支保持不变（`pred = cf_base`，`other_preds` 留空）。

- [ ] **Step 3: 主脚本左下角橙线块：文件夹缺失只打一行**

原来
```python
    raw_hist = None
    if args.hist_root and not (args.no_plots or args.no_station_plots):   # 面板不画就别读 txt
        span = hist_span(inp, args.win_col, "observe_power", step)
        if span is None:
            ...
        else:
            from pvcore import history_raw
            ...
            raw_hist = history_raw.load_raw_history(...)
```
改成
```python
    raw_hist = None
    if not (args.no_plots or args.no_station_plots):                     # 面板不画就别读 txt
        span = hist_span(inp, args.win_col, "observe_power", step)
        day_dir = None if span is None else os.path.join(args.hist_root, f"{span[1].normalize():%Y-%m-%d}")
        if span is None:
            print("  [warn] the input table has no usable 'observe_power' history lists -> nothing to "
                  "align the raw line against, no raw line on the history panel")
        elif not os.path.isdir(day_dir):
            print(f"  [hist-raw] no {span[1]:%Y-%m-%d} folder under {args.hist_root} -> no raw line on the "
                  f"history panel (the truth was read from {truth_day:%Y-%m-%d})")
        else:
            （原 else 分支原样保留，`from pvcore import history_raw` 那行可删，前面已 import）
```

- [ ] **Step 4: 主脚本把 truth_map / other_preds 传进 run_analysis**

末尾循环改为：
```python
        run_analysis(inp, pred, args, step, active_pairs, have_ghi, cap_map, gccap_map, city_map,
                     sub_out, (start, end), label, cf_base, cf_swap_pred, swap_label, raw_hist,
                     kt_preds, online_hist, attr_coords=attr_coords, report_date=D,
                     truth_map=truth_map, other_preds=other_preds)
```
文件顶部 docstring 第一行里的「预测表 dtime 从次日 00:00 起」改成「predict 为 ds 格式（每站每模型一个 480 点 list）；功率真值来自南网宽表 TXT」。

- [ ] **Step 5: `run_analysis` 真值换源**

`pvcore/short_analysis.py`：

1. 签名 `def run_analysis(..., kt_preds=None, online_hist=None, attr_coords=None, report_date=None):` 改为 `..., report_date=None, truth_map=None, other_preds=None):`；docstring 加两行：
   ```
   truth_map={station: Series}（南网宽表读出的功率真值，已 dropna）是右下面板与全部功率指标的真值；
   other_preds={模型: dtime×predict_power_<站> 帧} 只画线（Task 5 接），不进 CSV。
   ```
2. `truth = ser(args.power_col)` → `truth = (truth_map or {}).get(str(st), pd.Series(dtype=float))`。
3. `_attr_row` 签名 `def _attr_row(st, sub, wins, ser, pred, col, args, step, win, online_hist, coords, report_date, cf_base, cf_swap_pred)` 改为在 `ser` 后加 `truth`：`def _attr_row(st, sub, wins, ser, truth, pred, col, ...)`；体内 `station_row(st, pred[col].dropna() if col is not None else None, fut(args.power_col), ...)` 的 `fut(args.power_col)` 改为 `truth`。调用处 `_attr_row(st, sub, wins, ser, pred, col, ...)` 改为 `_attr_row(st, sub, wins, ser, truth, pred, col, ...)`。
4. `grep -n "power_col" pvcore/*.py station_analysis_short.py` 应为空。

- [ ] **Step 6: make_mocks 出 ds predict + TXT 目录树**

`make_mocks.py`：

1. import 加 `from pvcore.history_raw import WIDE_FILENAME, station_to_plant_id`。
2. 常量区加 `MODELS = ("TransformersAdaptedM1Model", "MoiraiPvForecaster_pred")   # ds predict 的两个模型列；第一个 = 脚本缺省主模型`。
3. `build()`：`rows, pred_cols = [], {}` → `rows, pred_rows, truth = [], [], {}`；把
   ```python
        pred_cols[f"predict_power_{st}"] = pd.Series(_power(ghi_p, t2m_f, cap, rng), index=fut_t)
   ```
   换成
   ```python
        p1 = _power(ghi_p, t2m_f, cap, rng)                       # 模型吃预报 GHI 出的功率
        p2 = np.clip(p1 * (1.0 + _smooth_noise(rng, N_FUTURE, 0.08)), 0.0, cap).round(3)   # 第二个模型 = 加噪
        pred_rows.append({"station": st, "timestamp_win": t0, MODELS[0]: p1.tolist(), MODELS[1]: p2.tolist()})
        truth[st] = pd.concat([pd.Series(row["observe_power"], index=hist_t),
                               pd.Series(row["observe_power_future"], index=fut_t)])
   ```
   （`row["observe_power"]` 在此处仍是 ndarray，`rows.append` 那行的 tolist 不影响）。把
   ```python
    D = pd.Timestamp(date)
    dtime = pd.date_range(...)
    pred = pd.DataFrame({"dtime": dtime})
    for c, s in pred_cols.items():
        pred[c] = s.reindex(dtime).to_numpy()
   ```
   换成 `pred = pd.DataFrame(pred_rows)`；`return inp, pred, info` → `return inp, pred, info, truth`。
4. 新函数：
   ```python
   def write_hist_root(root, date, truth, stations):
       """南网宽表目录树：{root}/{D}/IN/{plant}/ 与 {root}/{D+5}/IN/{plant}/ 各一份累积宽表。
       起报日那份只到起报时刻 10:00（当天其余槽位 null，交付当天就长这样）；D+5 那份到 D+5 10:00。
       Tjlx=1 = 真值（= input 的 observe_power / observe_power_future），Tjlx=0 = 真值 x1.05 当「原始」。"""
       D = pd.Timestamp(date).normalize()
       vcols = [f"V{h:02d}{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
       for folder_day, cutoff in ((D, D + pd.Timedelta(hours=10)), (D + pd.Timedelta(days=5), None)):
           for st in stations:
               s = truth[st]
               if cutoff is not None:
                   s = s[s.index <= cutoff]
               plant = station_to_plant_id(st)
               d = os.path.join(root, f"{folder_day:%Y-%m-%d}", "IN", plant)
               os.makedirs(d, exist_ok=True)
               lines = [" ".join(["PlantID", "PDate", "Tjlx"] + vcols)]
               for day, g in s.groupby(s.index.normalize()):
                   slot = {f"V{t.hour:02d}{t.minute:02d}": v for t, v in g.items()}
                   for tjlx, k in ((0, 1.05), (1, 1.0)):
                       lines.append(" ".join([plant, f"{day:%Y-%m-%d}", str(tjlx)]
                                             + [f"{slot[c] * k:.3f}" if c in slot else "null" for c in vcols]))
               with open(os.path.join(d, WIDE_FILENAME), "w", encoding="utf-8") as f:
                   f.write("\n".join(lines) + "\n")
   ```
5. `main()`：`inp, pred, info = build(...)` → `inp, pred, info, truth = build(...)`；写完 parquet 后加
   ```python
    root = os.path.join(a.out_dir, "mock_hist_root")
    write_hist_root(root, a.date, truth, list(inp["station"]))
   ```
   把打印 `mock_predict.parquet` 那行改为
   ```python
    print(f"mock_predict.parquet  {pred.shape[0]} 行 x {pred.shape[1]} 列   ds 格式，模型列 {list(MODELS)}，"
          f"timestamp_win={pred['timestamp_win'].iloc[0]}")
    print(f"mock_hist_root/       {a.date} 与 {(pd.Timestamp(a.date) + pd.Timedelta(days=5)):%Y-%m-%d} 两个日期文件夹，"
          f"每站一份累积宽表（Tjlx 0/1）")
   ```
6. 文件顶部 docstring 里「预测表 dtime 从 D+1 00:00 排到 D+4 23:45（384 点）」改为「predict 为 ds 格式：每站一行、timestamp_win = D 10:00、两个模型列各 480 点；另出 mock_hist_root/ 宽表树供 --hist-root」。

- [ ] **Step 7: 迁移 `test_station_analysis_short.py` 的 fixture**

通用改法：input 表保留原来的行（站名、timestamp_win、GHI 列、历史列照旧；`observe_power_future` 列**删掉**），predict 用 `_write_ds_predict`，真值用 `_write_truth_txt`。`_run` 走 `--date 2026-07-15`，所以 `t0 = D15 = pd.Timestamp("2026-07-15 10:00:00")`，落在 07-16 的点索引从 96 起；`_run_short` 自动推 D = 07-26。

常量（放 `M1` 旁）：
```python
D15 = pd.Timestamp("2026-07-15 10:00:00")        # _run（--date 2026-07-15）用的起报时刻
D26 = pd.Timestamp("2026-07-26 10:00:00")        # _run_short（自动推 D）用的起报时刻


def _pts(times, vals):
    return {pd.Timestamp(t): float(v) for t, v in zip(times, vals)}


def _grid(t0, n=480):
    return [pd.Timestamp(t0) + pd.Timedelta(minutes=15 * (k + 1)) for k in range(n)]
```

`_run` 与 `_run_short` 的命令行都加 `"--hist-root", str(wd / "jt")`（放在 `--out-dir` 之后）。自拼命令行的测试（`grep -n "subprocess.run(" test_station_analysis_short.py`：第 458、475、492、920、1524、1632、1695 行附近，共 7 处；第 1343 行那处已经带 `--hist-root`）同样在 `--out-dir` 之后加 `"--hist-root", str(<同 --input 的目录变量> / "jt")`。

逐个 fixture：

```python
@pytest.fixture
def data(tmp_path):
    rows = [{"station": st, "timestamp_win": pd.Timestamp("2026-07-16 10:00:00"), "observe_power": 1.0}
            for st in ("station1", "station2", "station3")]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    t5 = pd.date_range("2026-07-16 10:15", periods=5, freq="15min")
    truth = {"station1": _pts(t5, [10, 20, 30, 40, 50]), "station2": _pts(t5[:4], [5, 15, 25, 35]),
             "station3": _pts(t5[:4], [1, 2, 3, 4])}
    _write_truth_txt(tmp_path, D15, truth)
    _write_ds_predict(tmp_path, D15, {M1: {"station1": {t: v + 2 for t, v in truth["station1"].items()},
                                          "station2": {t: v + 3 for t, v in truth["station2"].items()}}})
    return tmp_path
```
`test_rmse_and_overlap_dedupe` 改名 `test_rmse_per_station`，断言不变（station1 RMSE 2 / n 5，station2 RMSE 3 / n 4）。

```python
@pytest.fixture
def data2(tmp_path):
    def row(station, T, ghi_pred, ghi_true):
        return {"station": station, "timestamp_win": pd.Timestamp(T), "observe_power": 1.0,
                "GHI_SOLARGIS_predict": ghi_pred, "GHI_real_future": ghi_true}
    rows = [row("station1", "2026-07-16 10:00:00", [104., 114, 124, 134], [100., 110, 120, 130]),
            row("station1", "2026-07-16 10:15:00", [114., 124, 134, 144], [110., 120, 130, 140]),
            row("station1", "2026-07-16 03:00:00", None, None),
            row("station2", "2026-07-16 10:00:00", None, [1., 2, 3, 4]),
            row("station3", "2026-07-16 10:00:00", [205., 215, 225, 235], [200., 210, 220, 230])]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    day = pd.date_range("2026-07-16 10:15", periods=5, freq="15min")
    night = pd.date_range("2026-07-16 03:15", periods=4, freq="15min")
    truth = {"station1": {**_pts(day, [10, 20, 30, 40, 50]), **_pts(night, [1, 2, 3, 4])},
             "station2": _pts(day[:4], [5, 15, 25, 35]), "station3": _pts(day[:4], [1, 2, 3, 4])}
    _write_truth_txt(tmp_path, D15, truth)
    _write_ds_predict(tmp_path, D15, {M1: {"station1": {t: v + 2 for t, v in truth["station1"].items()},
                                          "station2": {t: v + 3 for t, v in truth["station2"].items()}}})
    return tmp_path
```

```python
@pytest.fixture
def fleet(tmp_path):
    rows = []
    for st in ("s1", "s2", "s3", "s4"):
        for T in ("2026-07-16 10:00:00", "2026-07-16 10:15:00"):
            rows.append({"station": st, "timestamp_win": pd.Timestamp(T), "observe_power": 10.0,
                         "GHI_SOLARGIS_predict": [101., 101, 101, 101], "GHI_real_future": [100., 100, 100, 100]})
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    t5 = pd.date_range("2026-07-16 10:15", periods=5, freq="15min")
    offs = {"s1": 0.5, "s2": 1.0, "s3": 1.0, "s4": 10.0}
    _write_truth_txt(tmp_path, D15, {st: _pts(t5, [10] * 5) for st in offs})
    _write_ds_predict(tmp_path, D15, {M1: {st: _pts(t5, [10 + off] * 5) for st, off in offs.items()}})
    return tmp_path
```

```python
@pytest.fixture
def cf_data(tmp_path):
    def ghi(v0):
        return [float(v0 + 100 * k) for k in range(4)]

    OFF = {"c1": 40.0, "c2": 20.0}
    rows = []

    def add(st, T, gt):
        rows.append({"station": st, "timestamp_win": pd.Timestamp(T), "observe_power": 1.0,
                     "GHI_SOLARGIS_predict": [g + OFF[st] for g in gt], "GHI_real_future": gt})

    add("c1", "2026-07-16 10:00:00", ghi(100)); add("c1", "2026-07-16 10:15:00", ghi(200))
    add("c2", "2026-07-16 10:00:00", ghi(100)); add("c2", "2026-07-16 10:15:00", ghi(200))
    add("c2", "2026-07-16 10:30:00", ghi(300))
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    t6 = pd.date_range("2026-07-16 10:15", periods=6, freq="15min")
    flat = {"c1": [100., 200, 300, 400, 500], "c2": [100., 200, 300, 400, 500, 600]}
    _write_truth_txt(tmp_path, D15, {st: _pts(t6[:len(v)], [g / 10 for g in v]) for st, v in flat.items()})
    _write_ds_predict(tmp_path, D15, {M1: {st: _pts(t6[:len(v)], [(g + OFF[st]) / 10 for g in v])
                                          for st, v in flat.items()}})
    return tmp_path
```

```python
@pytest.fixture
def ghi_no_truth(tmp_path):
    rows = [{"station": "station1", "timestamp_win": pd.Timestamp("2026-07-16 10:00:00"),
             "observe_power": 1.0, "GHI_SOLARGIS_predict": [104., 114, 124, 134]}]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    t4 = pd.date_range("2026-07-16 10:15", periods=4, freq="15min")
    _write_truth_txt(tmp_path, D15, {"station1": _pts(t4, [10, 20, 30, 40])})
    _write_ds_predict(tmp_path, D15, {M1: {"station1": _pts(t4, [12, 22, 32, 42])}})
    return tmp_path


@pytest.fixture
def ghi_truth_partial(tmp_path):
    def row(st, ghi_pred, ghi_true):
        return {"station": st, "timestamp_win": pd.Timestamp("2026-07-16 10:00:00"), "observe_power": 1.0,
                "GHI_SOLARGIS_predict": ghi_pred, "GHI_real_future": ghi_true}
    rows = [row("station1", [104., 114, 124, 134], [100., 110, 120, 130]),
            row("station2", [204., 214, 224, 234], None)]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    t4 = pd.date_range("2026-07-16 10:15", periods=4, freq="15min")
    _write_truth_txt(tmp_path, D15, {"station1": _pts(t4, [10, 20, 30, 40]), "station2": _pts(t4, [5, 15, 25, 35])})
    _write_ds_predict(tmp_path, D15, {M1: {"station1": _pts(t4, [12, 22, 32, 42]),
                                          "station2": _pts(t4, [8, 18, 28, 38])}})
    return tmp_path
```

`test_cf_empty_truth_series_no_crash`（原 514 行）：input 行保留（c3 的 GHI 列 None、`observe_power_future` 键删掉）；predict / 真值段换成
```python
    t6 = pd.date_range("2026-07-16 10:15", periods=6, freq="15min")
    flat = {"c1": [100., 200, 300, 400, 500], "c2": [100., 200, 300, 400, 500, 600], "c3": [0., 100, 200, 300, 400, 500]}
    _write_truth_txt(tmp_path, D15, {st: _pts(t6[:len(flat[st])], [g / 10 for g in flat[st]]) for st in ("c1", "c2")})  # c3 无真值
    _write_ds_predict(tmp_path, D15, {M1: {st: _pts(t6[:len(v)], [(g + OFF[st]) / 10 for g in v]) for st, v in flat.items()}})
```
docstring 改为「站在宽表里没有真值文件（空真值序列）-> cf_status=no_overlap、不崩溃」。

`test_cf_nan_inside_valid_length_filled_with_zero`（原 548 行）：input 行去掉 `observe_power_future`；predict / 真值段换成
```python
    t4 = pd.date_range("2026-07-16 10:15", periods=4, freq="15min")
    _write_truth_txt(tmp_path, D15, {"c1": _pts(t4, [g / 10 for g in gt])})
    _write_ds_predict(tmp_path, D15, {M1: {"c1": _pts(t4, [(g + 40.0) / 10 for g in gt])}})
```

```python
SHORT_TRUTH = {"s1": [float(10 + (k % 96)) for k in range(480)], "s2": [float(5 + (k % 96)) for k in range(480)]}
SHORT_OFF = {"s1": 2.0, "s2": 3.0}


@pytest.fixture
def short_data(tmp_path):
    """起报 D=2026-07-26 10:00, 每站一窗、480 点、15min。predict 覆盖全部 480 绝对时刻。"""
    rows = [{"station": st, "timestamp_win": D26} for st in ("s1", "s2")]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    _write_truth_txt(tmp_path, D26, {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH})
    _write_ds_predict(tmp_path, D26, {M1: {st: _pts(g, [v + SHORT_OFF[st] for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH}})
    return tmp_path
```

`test_short_date_shifts_window` 整个替换为：
```python
def test_short_date_shifts_window(short_data):
    """--date 给一个与自动推断不同的日期（07-27 vs 自动的 07-26），切片、predict 选行、真值文件夹全部跟着走。"""
    D2 = pd.Timestamp("2026-07-27 10:00:00")
    g = _grid(D2)
    _write_truth_txt(short_data, D2, {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH})     # 08-01 文件夹
    _write_ds_predict(short_data, D2, {M1: {st: _pts(g, [v + SHORT_OFF[st] for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH}})
    r = _run_short(short_data, ["--no-plots", "--pred-col-template", "{station}", "--date", "2026-07-27"])
    pw = pd.read_csv(_rep(short_data, "20260727") / "D+1" / "station_power_rmse.csv")
    assert set(pw["n_points"]) == {96}
    assert set(pw["t_start"]) == {"2026-07-28 00:00:00"}
    assert "using D" not in r.stdout
```

```python
@pytest.fixture
def short_cf_data(tmp_path):
    gt = [float(100 + k) for k in range(480)]
    pd.DataFrame([{"station": "c1", "timestamp_win": D26, "GHI_SOLARGIS_predict": [g + 40.0 for g in gt],
                   "GHI_real_future": gt}]).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    _write_truth_txt(tmp_path, D26, {"c1": _pts(g, [v / 10.0 for v in gt])})
    _write_ds_predict(tmp_path, D26, {M1: {"c1": _pts(g, [(v + 40.0) / 10.0 for v in gt])}})
    return tmp_path


@pytest.fixture
def short_data_missing_d4(tmp_path):
    rows = [{"station": st, "timestamp_win": D26} for st in ("s1", "s2")]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    cutoff = pd.Timestamp("2026-07-30 00:00:00")
    _write_truth_txt(tmp_path, D26, {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH})
    _write_ds_predict(tmp_path, D26, {M1: {st: {t: v + SHORT_OFF[st] for t, v in zip(g, SHORT_TRUTH[st]) if t < cutoff}
                                          for st in SHORT_TRUTH}})
    return tmp_path


@pytest.fixture
def hist_data(tmp_path):
    n_hist = 672
    hist_power = {"s1": [float(k) for k in range(n_hist)], "s2": [float(k + 1000) for k in range(n_hist)]}
    hist_ghi = {"s1": [float(2 * k) for k in range(n_hist)], "s2": [float(2 * k + 1) for k in range(n_hist)]}
    rows = [{"station": st, "timestamp_win": D26, "observe_power": hist_power[st], "GHI_SOLARGIS": hist_ghi[st]}
            for st in ("s1", "s2")]
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    _write_truth_txt(tmp_path, D26, {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH})
    _write_ds_predict(tmp_path, D26, {M1: {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH}})   # 预测 = 真值
    return tmp_path


@pytest.fixture
def hist_raw_cf_data(tmp_path):
    gt = [float(100 + k) for k in range(480)]
    pd.DataFrame([{"station": "c1", "timestamp_win": D26, "observe_power": [float(k % 50) for k in range(672)],
                   "GHI_SOLARGIS_predict": [g + 40.0 for g in gt], "GHI_real_future": gt}]).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    _write_truth_txt(tmp_path, D26, {"c1": _pts(g, [v / 10.0 for v in gt])})
    _write_ds_predict(tmp_path, D26, {M1: {"c1": _pts(g, [(v + 40.0) / 10.0 for v in gt])}})
    _write_raw_history(tmp_path / "jt", [f"2026-07-{d}" for d in range(19, 27)], "1", 33.0)
    return tmp_path


@pytest.fixture
def area_hist_data(tmp_path):
    st = "province_guangxi_solar"
    pd.DataFrame([{"station": st, "timestamp_win": D26, "observe_power": [float(k) for k in range(672)],
                   "GHI_SOLARGIS": [float(2 * k) for k in range(672)]}]).to_parquet(tmp_path / "input.parquet")
    g = _grid(D26)
    _write_truth_txt(tmp_path, D26, {st: _pts(g, SHORT_TRUTH["s1"])})          # AREA 文件、AreaID=GUANGXI
    _write_ds_predict(tmp_path, D26, {M1: {st: _pts(g, SHORT_TRUTH["s1"])}})
    return tmp_path


@pytest.fixture
def kt_data(tmp_path):
    rows = []
    for T, gt in (("2026-07-16 10:00:00", [100., 200, 300, 400]), ("2026-07-16 10:15:00", [200., 300, 400, 500])):
        rows.append({"station": "k1", "timestamp_win": pd.Timestamp(T), "observe_power": [1.0] * 4,
                     "GHI_SOLARGIS": _kt_hist_list(T), "GHI_SOLARGIS_predict": [g * KT_BIAS for g in gt],
                     "GHI_real_future": gt})
    pd.DataFrame(rows).to_parquet(tmp_path / "input.parquet")
    _write_truth_txt(tmp_path, D15, {"k1": {t: v / 10.0 for t, v in KT_TRUE.items()}})
    _write_ds_predict(tmp_path, D15, {M1: {"k1": {t: v * KT_BIAS / 10.0 for t, v in KT_TRUE.items()}}})
    return tmp_path
```

区域级三条测试的 `_run_short(area_hist_data, [..., "--hist-root", str(root)])` 保持；真值 AREA 文件在 07-31 文件夹、橙线 AREA 文件在 07-26 文件夹，互不干扰。`test_multi_area_file_without_hist_area_id_refuses_and_still_draws_the_figure` 的断言 `not re.search(r"\[hist-raw\] province_guangxi_solar: \d+ pts")` 仍成立（真值那趟前缀是 `[truth]`）。

删除 `test_no_hist_root_keeps_old_behaviour`，替换为：
```python
def test_hist_root_is_required(hist_data):
    """右下角真值从宽表读，--hist-root 必填：不给就是 argparse 错误，不是跑到一半才发现。"""
    r = subprocess.run([sys.executable, SCRIPT, "--input", str(hist_data / "input.parquet"),
                        "--predict", str(hist_data / "predict.parquet"), "--out-dir", str(hist_data / "out")],
                       cwd=str(hist_data), capture_output=True, text=True)
    assert r.returncode != 0 and "--hist-root" in r.stderr


def test_missing_forecast_day_folder_only_skips_the_orange_line(hist_data):
    """root 下只有真值那份（07-31），没有起报日 07-26 文件夹 -> 一行日志、不画橙线、图照出、不报错。"""
    r = _run_short(hist_data, ["--pred-col-template", "{station}", "--no-fleet"])
    assert "[hist-raw] no 2026-07-26 folder" in r.stdout
    assert not re.search(r"\[hist-raw\] s1: \d+ pts", r.stdout)
    assert (_rep(hist_data) / "D+1" / "station_s1.png").exists()


def test_truth_folder_missing_is_a_hard_error_listing_dates(short_data):
    """--truth-date 指到不存在的文件夹 -> 退出并列出 root 下实际有的日期，不退回起报日那份。"""
    r = subprocess.run([sys.executable, SCRIPT, "--input", str(short_data / "input.parquet"),
                        "--predict", str(short_data / "predict.parquet"), "--out-dir", str(short_data / "out"),
                        "--hist-root", str(short_data / "jt"), "--truth-date", "2026-09-09", "--no-plots"],
                       cwd=str(short_data), capture_output=True, text=True)
    assert r.returncode != 0
    assert "2026-09-09" in r.stderr and "2026-07-31" in r.stderr


def test_truth_date_defaults_to_d_plus_5_and_is_announced(short_data):
    r = _run_short(short_data, ["--no-plots", "--pred-col-template", "{station}"])
    assert "[truth] power truth = " in r.stdout and "/2026-07-31/IN/" in r.stdout and "Tjlx=1" in r.stdout


def test_truth_null_slot_is_not_scored(short_data):
    """宽表某个槽位 null -> 该时刻不进交集（n_points 少 1），RMSE 仍有限，不是 NaN。"""
    g = _grid(D26)
    pts = _pts(g, SHORT_TRUTH["s1"])
    del pts[pd.Timestamp("2026-07-27 12:00:00")]
    _write_truth_txt(short_data, D26, {"s1": pts, "s2": _pts(g, SHORT_TRUTH["s2"])})
    r = _run_short(short_data, ["--no-plots", "--pred-col-template", "{station}"])
    pw = pd.read_csv(_rep(short_data) / "D+1" / "station_power_rmse.csv").set_index("station")
    assert int(pw.loc["s1", "n_points"]) == 95 and pw.loc["s1", "power_rmse"] == pytest.approx(2.0)


def test_power_col_flag_is_gone(short_data):
    r = subprocess.run([sys.executable, SCRIPT, "--input", str(short_data / "input.parquet"),
                        "--predict", str(short_data / "predict.parquet"), "--out-dir", str(short_data / "out"),
                        "--hist-root", str(short_data / "jt"), "--power-col", "x"],
                       cwd=str(short_data), capture_output=True, text=True)
    assert r.returncode != 0 and "--power-col" in r.stderr
```

`test_hist_root_loads_raw_line_clipped_to_the_history_span` 等显式传 `--hist-root str(... / "jt")` 的测试不用动（和 `_run_short` 加的是同一个目录）。

模块 docstring 第 4-13 行的数据描述改为引用「真值 = `_write_truth_txt` 的宽表、预测 = `_write_ds_predict` 的 ds 表」，数值不变。

- [ ] **Step 8: 迁移 `test_attribution.py`**

1. `_run_attr` 与 `test_attribution_off_by_default` 的命令行在 `--out-dir` 之后加 `"--hist-root", str(wd / "mock_hist_root")`（后者是 `mock_dir`）。
2. `test_attribution_station_missing_from_predict_is_no_pred` 的前三行改为
   ```python
    pred = pd.read_parquet(mock_dir / "mock_predict.parquet")
    pred.iloc[1:].to_parquet(mock_dir / "mock_predict.parquet", index=False)      # 去掉第一站那一行
   ```

- [ ] **Step 9: 全量跑**

```bash
.venv/bin/python -m pytest -q
```
Expected: 全部 PASS。常见失误：
- `[truth]` 行把 `test_no_plots_skips_reading_raw_history` 的 `"[hist-raw]" not in stdout` 打破 → 说明某处前缀没换。
- `test_cf_without_predict_table` 没加 `--hist-root` → argparse 报错。
- `test_short_makes_two_folders_96pts` 的 n_points 不是 96 → `_write_truth_txt` 的槽位名或 `_ds_list` 的 k 偏移错了（第 0 个元素是 10:15，不是 10:00）。

- [ ] **Step 10: mock 端到端**

```bash
.venv/bin/python make_mocks.py --out-dir /tmp/mk && ls /tmp/mk/mock_hist_root
.venv/bin/python station_analysis_short.py --input /tmp/mk/mock_input.parquet --predict /tmp/mk/mock_predict.parquet \
  --info-csv /tmp/mk/mock_info.csv --hist-root /tmp/mk/mock_hist_root --out-dir /tmp/mk/out --no-plots | head -30
```
Expected: `2026-07-15  2026-07-20` 两个文件夹；日志含 `[truth] power truth = .../2026-07-20/IN/...`、`[predict] metric model = TransformersAdaptedM1Model; plotted models = ['TransformersAdaptedM1Model', 'MoiraiPvForecaster_pred']`；`/tmp/mk/out/20260715/D+1/fleet_ranking.csv` 存在且 `nanwang_official_power` 列有值。

---

### Task 5: 右下面板：全程 + 高亮 + 多模型线 + 无真值站

**Files:**
- Modify: `pvcore/plotting.py:78-115`（`_draw_win_panel`）
- Modify: `pvcore/short_analysis.py`（`run_analysis` 站循环 Power 段）
- Test: `test_station_analysis_short.py`

**Interfaces:**
- Consumes: Task 4 的 `other_preds`、`args.truth_day`、`args.metric_model`。
- Produces: panel 元组第 10 项 `bands=[(start, end), ...]`；`MODEL_COLORS` 常量；切片级日志行 `power panel: ... highlighted ...`。

- [ ] **Step 1: 写失败测试**

```python
# ---------------------------------------------------------------- 右下面板：全程 + 高亮 + 多模型
def test_win_panel_draws_highlight_bands_behind_the_lines():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = pd.date_range("2026-07-26 10:15", "2026-07-31 00:00", freq="15min", inclusive="left")
    y = np.ones(len(idx))
    bands = [(pd.Timestamp("2026-07-27"), pd.Timestamp("2026-07-28")), (pd.Timestamp("2026-07-30"), pd.Timestamp("2026-07-31"))]
    panel = ("Power", idx, y, y + 1, 1.0, 96, "avail power (Tjlx=1, 2026-07-31)", "M1", [], bands)
    fig, ax = plt.subplots()
    sa._draw_win_panel(ax, panel, "Power", "D+4", 1)
    assert len(ax.patches) == 2                                  # 两段 axvspan
    assert all(p.get_zorder() == 0 for p in ax.patches)         # 压在线下面
    plt.close(fig)


def test_win_panel_without_bands_draws_none():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = pd.date_range("2026-07-27 00:00", periods=4, freq="15min")
    fig, ax = plt.subplots()
    sa._draw_win_panel(ax, ("Power", idx, np.ones(4), np.ones(4), 0.0, 4, "t", "p"), "Power", "D+1", 1)
    assert len(ax.patches) == 0
    plt.close(fig)


def test_power_panel_spans_from_first_prediction_to_slice_end(short_data):
    r = _run_short(short_data, ["--pred-col-template", "{station}", "--no-fleet"])
    assert "[D+1] power panel: 2026-07-26 10:15 -> 2026-07-28 00:00, highlighted [07-27 00:00, 07-28 00:00)" in r.stdout
    assert ("[D+4] power panel: 2026-07-26 10:15 -> 2026-07-31 00:00, highlighted "
            "[07-27 00:00, 07-28 00:00), [07-30 00:00, 07-31 00:00)") in r.stdout


def test_second_model_is_drawn_and_scored_in_the_title_but_not_in_the_csv(short_data):
    g = _grid(D26)
    _write_ds_predict(short_data, D26, {M1: {st: _pts(g, [v + SHORT_OFF[st] for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH},
                                        "M2": {st: _pts(g, [v + 7.0 for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH}})
    r = _run_short(short_data, ["--pred-col-template", "{station}", "--no-fleet", "--metric-model", "M1"])
    assert "plotted models = ['M1', 'M2']" in r.stdout
    pw = pd.read_csv(_rep(short_data) / "D+1" / "station_power_rmse.csv").set_index("station")
    assert pw.loc["s1", "power_rmse"] == pytest.approx(2.0)      # 只有主模型进 CSV
    assert not [c for c in pw.columns if "M2" in c]
    assert "[D+1] s1 model lines: M2 RMSE=7.000" in r.stdout


def test_metric_model_switch_changes_the_csv(short_data):
    g = _grid(D26)
    _write_ds_predict(short_data, D26, {M1: {st: _pts(g, [v + SHORT_OFF[st] for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH},
                                        "M2": {st: _pts(g, [v + 7.0 for v in SHORT_TRUTH[st]]) for st in SHORT_TRUTH}})
    r = _run_short(short_data, ["--no-plots", "--pred-col-template", "{station}", "--metric-model", "M2"])
    pw = pd.read_csv(_rep(short_data) / "D+1" / "station_power_rmse.csv").set_index("station")
    assert pw.loc["s1", "power_rmse"] == pytest.approx(7.0) and pw.loc["s2", "power_rmse"] == pytest.approx(7.0)
    assert "metric model = M2" in r.stdout


def test_pred_models_restricts_the_plotted_set(short_data):
    g = _grid(D26)
    _write_ds_predict(short_data, D26, {M1: {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH},
                                        "M2": {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH},
                                        "M3": {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH}})
    r = _run_short(short_data, ["--no-plots", "--pred-col-template", "{station}", "--pred-models", "M3,M1"])
    assert "plotted models = ['M3', 'M1']" in r.stdout


def test_station_without_truth_file_gets_prediction_only_panel(short_data):
    """s2 在宽表里没有文件：不进 CSV、右下面板只画预测线（标题写原因）、PNG 照出、s1 不受影响。"""
    import shutil
    shutil.rmtree(short_data / "jt" / "2026-07-31" / "IN" / "2")
    r = _run_short(short_data, ["--pred-col-template", "{station}", "--no-fleet"])
    pw = pd.read_csv(_rep(short_data) / "D+1" / "station_power_rmse.csv")
    assert set(pw["station"]) == {"s1"}
    assert "[truth] no DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt for 1 station(s)" in r.stdout
    assert "station s2: no truth in the wide table -> power panel draws the prediction lines only" in r.stdout
    assert (_rep(short_data) / "D+1" / "station_s2.png").exists()


def test_model_without_prediction_for_a_station_is_skipped_with_a_warning(short_data):
    g = _grid(D26)
    _write_ds_predict(short_data, D26, {M1: {st: _pts(g, SHORT_TRUTH[st]) for st in SHORT_TRUTH},
                                        "M2": {"s1": _pts(g, SHORT_TRUTH["s1"])}})       # s2 没有 M2
    r = _run_short(short_data, ["--pred-col-template", "{station}", "--no-fleet"])
    assert "station s2: model 'M2' has no prediction -> line skipped" in r.stdout
```

- [ ] **Step 2: 跑，确认失败**

```bash
.venv/bin/python -m pytest test_station_analysis_short.py -q -k "win_panel_draws_highlight or power_panel_spans or second_model or metric_model_switch or pred_models_restricts or without_truth_file or model_without_prediction or without_bands"
```
Expected: 高亮 / 日志行 / 多模型相关 FAIL；`without_bands` PASS。

- [ ] **Step 3: `_draw_win_panel` 加 bands**

`pvcore/plotting.py` `_draw_win_panel`：docstring 的 panel 形状加 `[, extras[, bands]]`，说明 `bands=[(start, end), ...]` 是橘色背景高亮段。在 `extras = panel[8] if len(panel) > 8 else []` 后加：
```python
    bands = panel[9] if len(panel) > 9 else []
    for b0, b1 in bands:                     # 切片日的橘色背景，压在所有线下面
        ax.axvspan(pd.Timestamp(b0), pd.Timestamp(b1), color="#ff7f0e", alpha=0.12, lw=0, zorder=0)
```

- [ ] **Step 4: `run_analysis` 的 Power 段**

`pvcore/short_analysis.py`：

1. 模块常量（`ONLINE_COLOR` 旁）：
   ```python
   MODEL_COLORS = ("#2ca02c", "#17becf", "#e377c2", "#bcbd22", "#8c564b", "#7f7f7f")   # 非主模型线；避开蓝/红/橙/紫/灰(#9aa0a6)
   ```
2. 站循环**之前**（`for st in stations:` 上方）加：
   ```python
    day = pd.Timedelta(days=1)
    first_pred = pred.index.min() if len(pred.index) else win[0]
    disp_win = (first_pred, win[1])                       # 右下面板：从首个预测点画到切片末
    bands = [(win[0], win[1])]
    if report_date is not None and (report_date + day, report_date + 2 * day) != (win[0], win[1]):
        bands = [(report_date + day, report_date + 2 * day)] + bands        # D+4 图把 D+1 也高亮
    if plot_station:
        print(f"  {pfx}power panel: {disp_win[0]:%Y-%m-%d %H:%M} -> {disp_win[1]:%Y-%m-%d %H:%M}, highlighted "
              + ", ".join(f"[{a:%m-%d %H:%M}, {b:%m-%d %H:%M})" for a, b in bands))
   ```
3. 站循环里，`col = resolve_pred_col(...)` 之后、`if col is None:` 之前加：
   ```python
        tlab = (f"avail power (Tjlx={args.hist_tjlx}, {args.truth_day:%Y-%m-%d})"
                if getattr(args, "truth_day", None) is not None else "avail power")
        plab = "local baseline (original features)" if args.cf_check_tol is None else args.metric_model
        model_lines = []                                  # 非主模型：只画线、各报一个切片内 RMSE，不进 CSV
        if col is not None:
            for i, (m, frame) in enumerate((other_preds or {}).items()):
                pm = frame[col].dropna() if col in frame.columns else pd.Series(dtype=float)
                if pm.empty:
                    print(f"  {pfx}[warn] station {st}: model '{m}' has no prediction -> line skipped")
                    continue
                alm = None if truth.empty else _aligned(truth, pm, args.drop_night, args.night_end_hour, win)
                note = f"{m} RMSE={rmse(alm[2], alm[1]):.3f}" if alm is not None else f"{m} no overlap"
                model_lines.append((pm, m, MODEL_COLORS[i % len(MODEL_COLORS)], "-", note))
            if model_lines:
                print(f"  {pfx}{st} model lines: " + "; ".join(l[4] for l in model_lines))
   ```
4. `if al is None:` 分支（真值与预测无交点）里，在现有 print / `cf_status` 之后加 prediction-only 面板：
   ```python
                if plot_station:
                    disp = _display_multi(pred[col].dropna(), [e[0] for e in model_lines],
                                          args.drop_night, args.night_end_hour, disp_win)
                    why = ("no truth in the wide table" if truth.empty
                           else "truth and prediction share no time point in this window")
                    print(f"  {pfx}[warn] station {st}: {why} -> power panel draws the prediction lines only")
                    if disp is not None:
                        panels["win_pw"] = ("Power", disp[0], None, disp[1], float("nan"), 0, why, plab,
                                            [(vals, lab, color, ls, note) for vals, (_, lab, color, ls, note)
                                             in zip(disp[2], model_lines)], bands)
   ```
5. 打分分支：`extra_lines = []` → `extra_lines = list(model_lines)`；`_display_multi(truth, [...], args.drop_night, args.night_end_hour, win)` 的最后一个参数 `win` → `disp_win`；panel 元组里 `"observed power"` → `tlab`，那段三元 `"local baseline ..." if ... else "predicted power"` → `plab`，并在 extras 列表后追加第 10 项 `bands`：
   ```python
                    panels["win_pw"] = ("Power", dt_, dtruth, dothers[0], rv, int(len(times)), tlab, plab,
                                        [(vals, lab, color, ls, note) for vals, (_, lab, color, ls, note)
                                         in zip(dothers[1:], extra_lines)], bands)
   ```
6. 终端汇总里 `station_<站>.png combined 2x2 plots` 改为 `station_<站>.png combined plots`。

- [ ] **Step 5: 跑**

```bash
.venv/bin/python -m pytest test_station_analysis_short.py -q
```
Expected: 全部 PASS。`test_win_panel_draws_counterfactual_as_third_line`（原 780 行）等老面板测试用 8/9 项元组，仍兼容。

---

### Task 6: 组合图三行布局

**Files:**
- Modify: `pvcore/plots_short.py:14-33`
- Test: `test_station_analysis_short.py`

**Interfaces:**
- Produces: `_station_figure(st, win_label, hist_ghi, hist_pw, win_ghi, win_pw, tick_hours) -> fig`（4 个 axes：历史 GHI、切片 GHI、历史功率通宽、功率预测通宽）；`plot_station_combined` 签名不变。

- [ ] **Step 1: 写失败测试**

```python
def test_station_figure_is_three_rows_with_full_width_power_panels():
    """时间线拉长到 4.6 天：功率历史与功率预测各占一整行（colspan 2），整图 36x18。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pvcore import plots_short as ps
    idx = pd.date_range("2026-07-27 00:00", periods=4, freq="15min")
    win = ("Power", idx, np.ones(4), np.ones(4), 0.0, 4, "t", "p")
    fig = ps._station_figure("s1", "D+1", None, None, None, win, 1)
    assert tuple(fig.get_size_inches()) == (36.0, 18.0)
    assert len(fig.axes) == 4
    assert fig.axes[0].get_subplotspec().colspan == range(0, 1)
    assert fig.axes[1].get_subplotspec().colspan == range(1, 2)
    assert fig.axes[2].get_subplotspec().colspan == range(0, 2)
    assert fig.axes[3].get_subplotspec().colspan == range(0, 2)
    plt.close(fig)
```

- [ ] **Step 2: 跑，确认失败**

```bash
.venv/bin/python -m pytest test_station_analysis_short.py -q -k three_rows
```
Expected: FAIL，`module 'pvcore.plots_short' has no attribute '_station_figure'`。

- [ ] **Step 3: 实现**

`pvcore/plots_short.py` 把 `plot_station_combined` 换成：
```python
def _station_figure(st, win_label, hist_ghi, hist_pw, win_ghi, win_pw, tick_hours):
    """三行布局：第 1 行 GHI 历史 | GHI 切片；第 2 行功率历史通宽；第 3 行功率预测 vs 真值通宽。
    两个功率面板的时间线（7 天历史、最长 4.6 天预测）在半宽格子里挤不下，各占一整行。返回 fig，不落盘。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _cn_font()
    fig = plt.figure(figsize=(36, 18))
    gs = fig.add_gridspec(3, 2)
    ax_hg, ax_wg = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_hp, ax_wp = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
    _draw_hist_panel(ax_hg, hist_ghi, "GHI", tick_hours)
    _draw_win_panel(ax_wg, win_ghi, "GHI", win_label, tick_hours)
    _draw_hist_panel(ax_hp, hist_pw, "power", tick_hours)
    _draw_win_panel(ax_wp, win_pw, "Power", win_label, tick_hours)
    fig.suptitle(f"Station {st}  -  {win_label}", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def plot_station_combined(st, win_label, hist_ghi, hist_pw, win_ghi, win_pw, out_dir, tick_hours):
    """One PNG per station per window, saved as <out_dir>/station_<站>.png（布局见 _station_figure）。"""
    import matplotlib.pyplot as plt
    fig = _station_figure(st, win_label, hist_ghi, hist_pw, win_ghi, win_pw, tick_hours)
    path = os.path.join(out_dir, f"station_{sanitize(st)}.png")
    fig.savefig(path, dpi=110); plt.close(fig)
    return path
```
模块 docstring 「每站 2x2 组合图」改为「每站三行组合图」。

- [ ] **Step 4: 跑全量**

```bash
.venv/bin/python -m pytest -q
```
Expected: 全部 PASS。

- [ ] **Step 5: 肉眼看一张图**

```bash
.venv/bin/python make_mocks.py --out-dir /tmp/mk --stations 3
.venv/bin/python station_analysis_short.py --input /tmp/mk/mock_input.parquet --predict /tmp/mk/mock_predict.parquet \
  --info-csv /tmp/mk/mock_info.csv --hist-root /tmp/mk/mock_hist_root --out-dir /tmp/mk/out
```
用 Read 工具打开 `/tmp/mk/out/20260715/D+4/station_plant_guangfu1025.png`：第三行应有蓝色真值 + 红色 TransformersAdaptedM1Model + 绿色 MoiraiPvForecaster_pred 三条线、两段橘色背景（07-16、07-19 整天），x 轴从 07-15 10:15 到 07-20 00:00，标题含 `MoiraiPvForecaster_pred RMSE=`。第二行的橙色虚线来自 07-15 文件夹的 Tjlx=1 行，数值 = input 的 `observe_power`，所以和蓝线重合是正常的（想看它分开就加 `--hist-tjlx 0`，那行是 ×1.05 的）。

---

### Task 7: run_short.sh、README、文档收尾

**Files:**
- Modify: `run_short.sh`
- Modify: `README.md:11-16`（数据契约表）、`:40-48`（§①）、`:93-115`（§⑥）、`:236-262`（参数清单）、`:262-266`（产物）、mock 段
- Modify: `docs/superpowers/specs/2026-10-12-short-txt-truth-multimodel-design.md`（状态行）

- [ ] **Step 1: run_short.sh**

CONFIG 段：
```bash
HIST_ROOT=${HIST_ROOT:-}            # 南网宽表根目录【必填；mock 模式自动用 mock_hist_root】：左下橙线 + 右下真值都从这里读
TRUTH_DATE=${TRUTH_DATE:-}          # 右下真值读哪个日期文件夹；留空 = 起报日+5
METRIC_MODEL=${METRIC_MODEL:-}      # 算指标的模型列；留空用脚本缺省 TransformersAdaptedM1Model
PRED_MODELS=${PRED_MODELS:-}        # 只画这些模型列（逗号分隔）；留空画表里全部
```
`mock)` 分支加 `HIST_ROOT=mock_hist_root`。`need_file "$PREDICT" "predict 表"` 之后加
```bash
[ -n "$HIST_ROOT" ] || die "需要 HIST_ROOT=<南网宽表根目录>：右下角功率真值从 {HIST_ROOT}/{起报日+5}/IN/ 读"
need_file "$HIST_ROOT" "宽表根目录"
```
CMD 构造：`CMD=(... --out-dir "$OUT" --hist-root "$HIST_ROOT")`；删掉 `if [ -n "$HIST_ROOT" ]; then CMD+=(--hist-root ...)` 那行；加
```bash
if [ -n "$TRUTH_DATE" ];   then CMD+=(--truth-date "$TRUTH_DATE"); fi
if [ -n "$METRIC_MODEL" ]; then CMD+=(--metric-model "$METRIC_MODEL"); fi
if [ -n "$PRED_MODELS" ];  then CMD+=(--pred-models "$PRED_MODELS"); fi
```
头部注释的真实数据示例改为 `INPUT=/data/in.parquet PREDICT=/data/pred_ds.parquet HIST_ROOT=/data/qy/63/1002 ./run_short.sh nanwang`。

验证：
```bash
./run_short.sh 2>&1 | tail -20
```
Expected: 跑通，产物列表含 `D+1/station_plant_guangfu1025.png`。

- [ ] **Step 2: README**

1. 数据契约表：`input` 行的关键列去掉 `observe_power_future（功率真值 list）`；`predict` 行改为「ds 格式：`timestamp_win`（= 起报 D 10:00）+ `station` + 若干**模型列**（每格 480 点 list，第 k 个元素落在 `timestamp_win+15min×(k+1)`，与 input 正向列同构）。`--metric-model` 指定算指标的那一列（缺省 `TransformersAdaptedM1Model`），其余只画线；`--pred-models` 挑列。**开 `--counterfactual` 时可省略**」；表后加一行「**功率真值**：不在任何 parquet 里，从 `--hist-root` 的南网宽表读，文件夹日期 = `--truth-date`（缺省起报日+5），见 ⑥」。
2. §①：标题「每站一张 2×2 组合图」→「每站一张三行组合图」；「四个子图（尺寸 32×12…）」→「四个子图（36×18）：第一行左 GHI 历史、右 GHI 切片；第二行功率历史通宽；第三行功率预测通宽」；「右下」那条改为：
   ```
   - **第三行** —— 功率：蓝线 = 南网宽表真值（图例 `avail power (Tjlx=N, 文件夹日期)`），红线 = `--metric-model`，其余模型各一条线（绿/青/粉/黄绿/棕/灰轮换）。**从首个预测点画到切片末**：D+1 图画 D 10:15 → D+2 00:00，D+4 图画 D 10:15 → D+5 00:00；切片日用橘色背景高亮（D+4 图同时高亮 D+1 与 D+4）。标题标主模型 RMSE 与每个附加模型的 RMSE（都只在高亮的 24h 内算）。无真值的站只画预测线、标题写原因、不进 CSV。
   ```
3. §⑥ 末尾加小节：
   ```
   **右下真值也从这里读（`--truth-date`）**：宽表累积、最后一行 = 文件夹当天，起报日那份拿不到 D+1..D+4，所以真值开 `{root}/{truth-date}/IN/` 那份，缺省 `truth-date` = 起报日+5（D+4 当天那行是否满 96 点未知，保守一天）。裁到 `[D 00:00, D+5 00:00]`，Tjlx 同 `--hist-tjlx`，`null` 洞不计分。文件夹不存在 → 报错并列出 root 下有哪些日期，**不**退回起报日那份。起报日文件夹不存在 → 只不画橙线，一行日志。日志前缀：真值 `[truth]`，橙线 `[hist-raw]`。
   ```
4. 参数清单：`--power-col observe_power_future` 从那行删掉；`[--hist-root ...] [--hist-tjlx 1]` 行改为 `--hist-root .../qy/63/1002 [--hist-tjlx 1] [--truth-date YYYY-MM-DD]   # 必填：右下真值 + 左下橙线；真值文件夹缺省起报日+5`；加 `[--metric-model TransformersAdaptedM1Model] [--pred-models A,B]   # 算指标的模型列 / 只画哪些模型列`。
5. 产物：「2×2 组合图（左列…）」→「三行组合图（第一行 GHI 历史/切片，第二行功率历史通宽，第三行功率预测通宽：真值 + 多模型线 + 切片高亮）」。
6. mock 段：命令加 `--hist-root mock_hist_root`；说明 `make_mocks.py` 还生成 `mock_hist_root/{D,D+5}/IN/<plant>/` 宽表树，predict 为 ds 格式、两个模型列。
7. §⑦（反事实）若提到「predict 表 dtime×站列」，改为「主模型帧」。`grep -n "observe_power_future\|dtime×站\|2×2\|2x2" README.md` 逐条过。

- [ ] **Step 3: spec 状态行**

`docs/superpowers/specs/2026-10-12-short-txt-truth-multimodel-design.md` 第 3 行 `状态：已与用户逐节确认` → `状态：已实现（计划 docs/superpowers/plans/2026-10-12-short-txt-truth-multimodel.md）`。

- [ ] **Step 4: 最终全量**

```bash
.venv/bin/python -m pytest -q && ./run_short.sh basic 2>&1 | tail -5
```
Expected: 测试全绿；`basic` 模式因 HIST_ROOT 为空而 `die`（提示文字含 `HIST_ROOT=`），这是预期行为。再跑 `HIST_ROOT=mock_hist_root ./run_short.sh basic | tail -5` 应通过。
