# 短期预测宏观归因（`--attribution`）设计

日期：2026-09-28　状态：已与用户逐节确认

## 1. 目标

逐站 2×2 图能看出单站问题；这里要一个**全场统计**视角，回答「我们的功率预测偏差主要来自哪里」：

| 假设 | 含义 |
|---|---|
| H1 | 预测日天气与历史不同 / 历史波动大，模型跟不上（锚定历史） |
| H2 | 天气预报（NWP，非我方产品）不准 |
| H3 | 模型本身把功率报高/报低（转换率偏） |
| H4 | 数据治理：模型当时看到的历史功率与事后修订版不同 |

不在范围：限电（真值与历史均为治理后口径，用户确认不是限电问题）；原始功率线（`--hist-root`）只画图不参与归因。

## 2. 范围与数据流

- **按切片分别分析**：D+1、D+4 各自全部站一起统计，互不混合。产物落在 `<out>/<YYYYMMDD>/D+1/`、`D+4/`。
- **开关**：`--attribution`，默认关。
- **代码位置**：计算 `pvcore/attribution.py`（纯函数，不碰 matplotlib）；绘图 `pvcore/plots_attribution.py`；编排在 `run_analysis` 末尾调用（切片内全部站的逐站量先收集，再做全场统计）。
- **单日局限**：同一天全省天气同步，C/D 的相关性检验效力弱。CSV 每行带 `report_date` + `slice`，多天拼接即可复用同一套图——不为多天改架构。

### 三条历史功率的语义（用户确认）

| 来源 | 含义 | 归因中的角色 |
|---|---|---|
| `--online-hist` 的 `observe_power` | 治理后、**模型推理当时看到的**历史 | 模型项基准 PR_on |
| input 的 `observe_power` | 7 天后再治理的修订版 | 与真值同一口径 PR_rev |
| `--hist-root`（`--hist-tjlx 0`） | 原始功率 | 只画图 |

预测功率与预报天气是模型当时的输入，不变。

## 3. 指标定义（每站每切片一行）

记号：`mean(x)` 为公共有效时点上的逐点均值。用均值而非求和，缺点不会把电量拉低；夜间 GHI=0、功率≈0，不设白天掩码。

- 预测日（切片 24h，四条线**四方交集** ∩ 窗口；E 与 G 同点取均值，否则真值缺一段会造出 model/drift 假信号；白天点 G_t>0 覆盖不足一半 → `sparse`）：
  - `E_p, E_t` = 预测 / 真值功率均值（predict 表 ∩ `observe_power_future`）
  - `G_p, G_t` = `GHI_SOLARGIS_predict` / `GHI_real_future` 均值（二者交集）
- 历史（672 点，反向 list）：
  - `E_rev, G_rev` = input `observe_power` / `GHI_SOLARGIS`（二者都有值的点）
  - `E_on, G_on` = 线上 `observe_power` / 线上 `GHI_SOLARGIS`（线上文件无 GHI 列时退回 input 的，同时点；先裁到修订版历史的起止）
- input 有多个起报窗时，历史只取 `timestamp_win` 落在起报日的那一窗
- `PR_x = E_x / G_x`

### 四项恒等拆分（自然对数，≈ 相对偏差）

```
total   = log(E_p/E_t)
nwp     = log(G_p/G_t)          ① H2
model   = log(PR_p/PR_on)       ② H3
govern  = log(PR_on/PR_rev)     ③a H4
drift   = log(PR_rev/PR_t)      ③b H1
total == nwp + model + govern + drift     （代码里断言，容差 1e-9）
```

某站无线上历史 → `hist_source="input"`，PR_on := PR_rev，`govern` 置 NaN（不是 0），`model` 用 PR_rev。任一分母 ≤0 / 无点 → `attr_status` 写明原因，该站不进统计。

### 天气量（需 `--info-csv` 经纬度，`solar.clear_sky_ghi`）

- `K_d(day) = ΣGHI / ΣGHI_cs`（按日）。历史只用 D-6..D-1 六个完整天（历史窗 D-7 10:15 → D 10:00 两端是半天）。
- `sigma_k` = 六天 K_d 标准差；`dk_true` = 预测日真实 K_d − 六天均值；`dk_pred` = 预测日 NWP K_d − 六天均值。
- `wx_class`：真实 K_d ≥0.6 `clear` / 0.3–0.6 `partly` / <0.3 `overcast`（英文：绘图字体无中文字形）。
- 无坐标 → 这些列 NaN，`attr_status` 不受影响（拆分不需要坐标）。

### 跟随弹性（H1 最直接的检验，全场一个数）

- `β_model`：跨站 OLS，`log(E_p/E_on)` ~ `log(G_p/G_on)`
- `β_true`：跨站 OLS，`log(E_t/E_rev)` ~ `log(G_t/G_rev)`
- 各给站点 bootstrap 95% CI（2000 次，固定种子）。`β_model` 显著 < `β_true` ⇒ 模型跟不上天气变化、锚定历史。站数 < 5 → 不拟合，打印原因。

### 统计检验（不引入 scipy）

- 每项：中位数 + bootstrap 95% CI、`>0` 站占比、**精确符号检验**双侧 p（`math.comb`）。
- 反事实开启时：`nwp_cf = log(mean(base)/mean(cf))`（本地基线 vs 换真值，同一切片点集），与 `nwp` 并列。

## 4. 产物

- `attribution.csv`：`report_date, slice, station, hist_source, attr_status, total, nwp, model, govern, drift, E_p, E_t, G_p, G_t, E_on, G_on, E_rev, G_rev, PR_p, PR_t, PR_on, PR_rev, sigma_k, dk_true, dk_pred, kd_true, kd_pred, wx_class[, nwp_cf]`，按 `total` 降序。
- `attribution_budget.png`（图 A）：每站一根四色发散堆叠横条（nwp / model / govern / drift），黑点 = total；按 total 排序；站数 > `--top-n` 时只画 |total| 最大的 N 个（标题注明）；顶部一行 = 全场各项中位数 + CI。
- `attribution_stats.png`（三宫格）：
  - B：四项分布（箱线 + 抖动点），标中位数、`>0` 占比、精确符号检验 p（不引 scipy）；有 `nwp_cf` 时多一列。
  - C：跟随弹性——两组散点 + 两条回归线，图例带 β 与 CI；参考线斜率 1。
  - D：`wx_class` 分组 × 各项中位数（分组条），标每组站数；无坐标 → `no data`。
- 终端：每项一行结论（中位数、CI、占比、p）+ β 对比一句话。

颜色（与既有图不撞）：nwp `#f28e2b`（橙，沿用反事实图「GHI 的锅」）、model `#9aa0a6`（灰，沿用「模型的锅」）、govern `#9467bd`（紫，同线上历史线）、drift `#4c78a8`（蓝）。

## 5. 与 `--online-hist` 的衔接改动

- 加载条件：`--attribution` 开启时即使 `--no-plots` 也要读线上历史。
- 线上加载同时取 `GHI_SOLARGIS`（列存在时），返回结构扩成 `{station: {"power": Series, "ghi": Series|None}}`，左下面板仍只画功率。
- 紫线图例改为 `online observe_power (model input)`。

## 6. 鲁棒 / 不静默

- 每站独立成败，`attr_status ∈ {ok, no_pred, no_truth, no_ghi, sparse, no_hist, nonpositive}`；全场统计只用 `ok`。
- `--attribution` 但全场 0 个 ok → 告警并跳过图，CSV 照写（带状态）。
- 无经纬度 → 一次性告警「C/D 无天气分组」，A/B 照出。

## 7. 测试

- 恒等式：构造数据，断言四项之和 = total，且各项等于手算值。
- 无线上历史 → `govern` NaN、`hist_source=input`、total 仍 = 其余三项之和。
- K_d：用 `clear_sky_ghi` 造出 K_d=0.5 的 GHI，断言 `kd_true≈0.5`、`wx_class=多云`。
- 弹性：构造 `E ∝ G^0.5` 的站群，断言 β≈0.5；站数 <5 不拟合。
- 符号检验 p 值对照手算（如 n=10 全正 → p=2/1024）。
- 端到端：mock 数据 `--attribution` 出两份 CSV + 图；`--no-plots` 仍出 CSV。
