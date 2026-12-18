# 日报网页新版样稿

`index.html` 是单文件离线网页，下载后用浏览器直接打开（GitHub 上只能看到源码）。全部是模拟数据，模型名也是示例。

![当日总览](overview.png)

![单站](station.png)

- 数据来源与现有网页相同：各结果文件夹里的 `report.json`，不读 PNG。
- 每张多曲线图的名称就是开关，点一下关掉或打开；同一张图里每条线颜色不同。
- 样稿的 GHI、TEMP 图画出了各气象来源。现有 `report.json` 只存了 `general_GHI` / `general_TEMP`，正式使用前要先在 `pvcore/panels.py` 里加上来源字段并重跑分析。
- 这只是样稿，还没有接入 `generate_report.py`。
