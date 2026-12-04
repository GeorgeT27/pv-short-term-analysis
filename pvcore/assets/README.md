# Bundled report resources

`echarts-5.5.0.min.js`: Apache ECharts 5.5.0, downloaded once from
https://cdnjs.cloudflare.com/ajax/libs/echarts/5.5.0/echarts.min.js

SHA256: `42f8329d989b6f6539dd2b15bbdf0d82025762ac112fbb60dc57b27d7bcf3946`

The Apache license header is retained in the JavaScript. The license URL is included in that retained header. Runtime generation never downloads it.
All of this directory must accompany pvcore when deploying the analysis.

`report.html` is adapted from the supplied 广西光伏预测日报.html. Random data
and network fonts are removed. `report-model.js` reads the embedded JSON.
