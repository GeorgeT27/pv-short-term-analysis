/* Actual analysis snapshots only. No network access or synthetic observations. */
const PV = (() => {
  "use strict";
  const raw = JSON.parse(document.getElementById("pv-data").textContent);
  const H = 36e5, Q = 9e5, DAY = 864e5;
  const reports = (raw.reports || []).filter(r => r.schema === 1 && ["short", "ultra"].includes(r.mode));
  const T = Date.parse(raw.today + "T00:00:00Z");
  const pad = n => String(n).padStart(2, "0");
  const fmtD = t => { const d = new Date(t); return `${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`; };
  const fmtHM = t => { const d = new Date(t); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
  const fmtISO = t => new Date(t).toISOString().slice(0, 10);
  const fmtT = t => `${fmtD(t)} ${fmtHM(t)}`;
  const alias = m => m ? String(m).replace("TransformersAdapted", "").replace("Model", "").replace("observe_power_predict_update", "predict_update") : "未指定";
  const nanmean = values => { const a = values.filter(v => v != null && Number.isFinite(v)); return a.length ? a.reduce((s, v) => s + v, 0) / a.length : null; };
  const TH = {short: [82, 90], ultra: [88, 92]};
  const key = (mode, D, win) => `${mode}|${D}|${mode === "short" ? win : 1}`;
  const index = new Map();
  for (const r of reports) index.set(key(r.mode, r.D, r.win), r);
  const snapshot = (mode, D, win = 1) => index.get(key(mode, D, win));
  const report = (mode, D, win) => snapshot(mode, D, win)?.rows || [];
  // 趋势用：所选起报日及之前各日的每站准确率，不含曲线。
  const past = raw.history || [];
  const dates = mode => [...new Set(past.filter(r => r.mode === mode).map(r => r.D))].sort((a, b) => a - b);
  const history = (mode, D, win) => past.find(r => r.mode === mode && r.D === D && (mode === "ultra" || r.win === win))?.rows || [];
  const STN = [...new Map(reports.flatMap(r => r.rows || []).map(r => [r.st.id, r.st])).values()];
  const MODELS = {short: {st: [], prov: []}, ultra: {st: [], prov: []}};
  const METRIC = {short: {st: null, prov: null}, ultra: {st: null, prov: null}};
  function activate(mode, D, win) {
    const r = snapshot(mode, D, win);
    for (const kind of ["st", "prov"]) {
      MODELS[mode][kind] = [...new Set((r?.rows || []).filter(x => x.st.kind === kind).flatMap(x => x.models || []))];
      METRIC[mode][kind] = r?.metric?.[kind] || null;
    }
  }
  const ultraWin = D => {
    const r = snapshot("ultra", D), parse = s => { const [h, m] = s.split(":").map(Number); return D + h * H + m * 6e4; };
    return [parse(r?.issueStart || "02:15"), parse(r?.issueEnd || "19:45")];
  };
  function stationSeries(mode, D, st, win = 1) {
    const s = snapshot(mode, D, win)?.series?.[st.id];
    const issue = mode === "short" ? D + 10 * H : ultraWin(D)[0];
    return {Ih: s?.Ih ?? issue, fg: s?.fg || [],
      hist: {Power: [], ...s?.hist},
      future: {Power: [], ...s?.future}};
  }
  function leadDecay(D, ids, win = 1) {
    return [0, 1, 2, 3, 4].map(k => nanmean(report("short", D, win).filter(r => ids.has(r.st.id)).map(r => r.decayAcc?.[k])));
  }
  const available = r => !!r && (r.models || []).some(m => (r.by?.[m]?.pred || []).some(v => v != null && Number.isFinite(v)));
  const coverage = D => snapshot("ultra", D)?.coverage || {issues: [], rows: []};
  function health(D, mode, win) {
    const rows = report(mode, D, win), cov = coverage(D);
    return rows.map(r => {
      const same = m => m === mode ? r : report(m, D, m === "short" ? win : 1).find(x => x.st.id === r.st.id);
      const status = x => !x ? ["none", "缺失"] : available(x) ? ["good", `${x.models.length} 个模型`] : ["warn", "无有效预测"];
      const covRow = cov.rows.find(x => x.st.id === r.st.id);
      const ultra = covRow ? [covRow.ok.every(Boolean) ? "good" : "warn", `${covRow.ok.filter(Boolean).length}/${cov.issues.length} 可用起报`] : status(same("ultra"));
      return {st: r.st, items: [
        r.inputPresent ? ["good", "已读取"] : ["bad", "缺输入"], status(same("short")), ultra,
        r.truthCount ? [r.truthCount === r.grid.length ? "good" : "warn", `${r.truthCount}/${r.grid.length} 点`] : ["none", "窗口无真值"]
      ]};
    });
  }
  return {H, Q, DAY, T, STN, MODELS, METRIC, TH, fmtD, fmtHM, fmtISO, fmtT, alias,
    ultraWin, report, stationSeries, leadDecay, health, coverage, nanmean,
    raw, reports, snapshot, dates, history, activate};
})();
