"""Build a single, offline HTML file. Standard library only; never downloads."""
from __future__ import annotations

from .report_analytics import build_analytics

import hashlib
import json
import math
import os
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
ECHARTS_SHA256 = "42f8329d989b6f6539dd2b15bbdf0d82025762ac112fbb60dc57b27d7bcf3946"


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(values):
    if not isinstance(values, list):
        raise ValueError("expected numeric array")
    return [v if _number(v) else None for v in values]


def _station_row(row):
    """Validate structural fields; absent numeric observations stay null."""
    if (not isinstance(row, dict) or not isinstance(row.get("st"), dict)
            or not isinstance(row["st"].get("id"), str) or not row["st"]["id"]
            or not all(isinstance(row.get(k), list) for k in ("models", "grid", "P", "flags", "status"))
            or not isinstance(row.get("by"), dict)):
        raise ValueError("invalid station row")
    if not all(_number(t) for t in row["grid"]) or len(row["grid"]) != len(row["P"]):
        raise ValueError("invalid station time grid")
    row["P"] = _numbers(row["P"])
    row["st"]["kind"] = "prov" if row["st"].get("kind") == "prov" else "st"
    for k in ("cap", "lat", "lon"):
        if not _number(row["st"].get(k)):
            row["st"][k] = None
    for m in row["models"]:
        if not isinstance(m, str) or not isinstance(row["by"].get(m), dict):
            raise ValueError("invalid model record")
        score = row["by"][m]
        score["pred"] = _numbers(score.get("pred"))
        if len(score["pred"]) != len(row["grid"]):
            raise ValueError("prediction length differs from grid")
        for k in ("acc", "nrmse", "bias", "rmse"):
            if not _number(score.get(k)):
                score[k] = None
        score["loss"] = [v if _number(v) and v >= 0 else None for v in score.get("loss", [])] if isinstance(score.get("loss"), list) else None
        score["leadLoss"] = [[v if _number(v) and v >= 0 else None for v in part] if isinstance(part, list) else [] for part in score.get("leadLoss", [])] if isinstance(score.get("leadLoss"), list) else None
        for field in ("n", "leadN", "leadTotal", "rmseN"):
            if not _number(score.get(field)) or score[field] < 0:
                score[field] = 0
        score["leadAcc"] = _numbers(score["leadAcc"]) if isinstance(score.get("leadAcc"), list) else None
        score["leads"] = [_numbers(v) for v in score["leads"]] if isinstance(score.get("leads"), list) else None
    for k in ("acc", "nrmse", "bias", "ghi"):
        if not _number(row.get(k)):
            row[k] = None
    for k in ("hourly", "decay", "hourlyAcc", "decayAcc"):
        row[k] = _numbers(row[k]) if isinstance(row.get(k), list) else None
    if not isinstance(row.get("metric"), str):
        row["metric"] = None
    if row.get("best") not in row["models"]:
        row["best"] = None
    if len(row["status"]) != 2 or row["status"][0] not in ("good", "warn", "bad", "none"):
        row["status"] = ["none", "无法打分"]
    row["truthCount"] = sum(v is not None for v in row["P"])
    row["hasTruth"] = row["truthCount"] > 0
    return row


def _station_series(value):
    """A missing panel/line is local to that chart, never the whole HTML."""
    value = value if isinstance(value, dict) else {}
    result = {k: v for k, v in value.items() if k in ("I", "Ih") and _number(v)}
    result["fg"] = [v for v in value.get("fg", []) if _number(v)] if isinstance(value.get("fg"), list) else []
    for side in ("hist", "future"):
        result[side] = {}
        panels = value.get(side)
        for name, lines in (panels.items() if isinstance(panels, dict) else []):
            result[side][name] = []
            for line in lines if isinstance(lines, list) else []:
                if not isinstance(line, dict) or not isinstance(line.get("name"), str) or not isinstance(line.get("data"), list):
                    continue
                points = [[p[0], p[1] if _number(p[1]) else None] for p in line["data"]
                          if isinstance(p, list) and len(p) == 2 and _number(p[0])]
                result[side][name].append({"name": line["name"], "role": line.get("role"), "data": points})
    return result


def collect_reports(out_dir, today, exclude=(), warnings=None):
    root = Path(out_dir)
    end = int(datetime.combine(date.fromisoformat(today), datetime.max.time(), timezone.utc).timestamp() * 1000)
    reports = []
    paths = sorted(root.glob("short/*/D+*/report.json")) + sorted(root.glob("ultra/*/report.json"))
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if any(rel == e.strip("/") or rel.startswith(e.strip("/") + "/") for e in exclude):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("schema") != 1
                    or data.get("mode") not in ("short", "ultra")
                    or not isinstance(data.get("rows"), list) or not isinstance(data.get("series"), dict)
                    or not isinstance(data.get("D"), (int, float)) or not math.isfinite(data["D"])
                    or data.get("win") not in (1, 4)):
                raise ValueError("invalid report schema")
            rows, series, station_warnings = [], {}, []
            for i, row in enumerate(data["rows"]):
                try:
                    row = _station_row(row)
                    st = row["st"]["id"]
                    series[st] = _station_series(data["series"].get(st))
                    rows.append(row)
                except (ValueError, TypeError, KeyError) as e:
                    message = f"{rel}: 跳过不可用站点记录 #{i + 1}: {e}"
                    print(f"[html] [warn] {message}")
                    station_warnings.append(message)
                    if warnings is not None:
                        warnings.append(message)
            data["rows"], data["series"] = rows, series
            data["errors"] = (data.get("errors") if isinstance(data.get("errors"), list) else []) + station_warnings
            data["metric"] = data.get("metric") if isinstance(data.get("metric"), dict) else {}
            for k in ("st", "prov"):
                if not isinstance(data["metric"].get(k), str):
                    data["metric"][k] = None
            cov = data.get("coverage")
            if (not isinstance(cov, dict) or not isinstance(cov.get("issues"), list)
                    or not all(_number(t) for t in cov["issues"]) or not isinstance(cov.get("rows"), list)):
                cov = {"issues": [], "rows": []}
            cov["rows"] = [r for r in cov["rows"] if isinstance(r, dict)
                           and isinstance(r.get("st"), dict) and r["st"].get("id") in series
                           and isinstance(r.get("ok"), list) and len(r["ok"]) == len(cov["issues"])]
            data["coverage"] = cov
            for k, default in (("issueStart", "02:15"), ("issueEnd", "19:45")):
                if not isinstance(data.get(k), str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", data[k]):
                    data[k] = default
            if data["D"] <= end:
                reports.append(data)
        except (OSError, ValueError, TypeError) as e:
            message = f"跳过不可用快照 {rel}: {e}"
            print(f"[html] [warn] {message}")
            if warnings is not None:
                warnings.append(message)
    dates = sorted({r["D"] for r in reports})[-14:]
    return [r for r in reports if r["D"] in dates]


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_report(out_dir, today, area="province_guangxi_solar", failures=(), exclude=()):
    warnings = []
    reports = collect_reports(out_dir, today, exclude, warnings)
    if not reports:
        raise ValueError("No report.json snapshots available; run daily analysis first")
    raw = (ASSETS / "echarts-5.5.0.min.js").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ECHARTS_SHA256:
        raise ValueError("ECharts 5.5.0 SHA256 mismatch; restore the bundled asset")
    js = raw.decode("utf-8")
    if re.search(r"</script", js, re.I):
        raise ValueError("ECharts asset contains an unsafe script closing tag")
    model = (ASSETS / "report-model.js").read_text(encoding="utf-8")
    if re.search(r"</script", model, re.I):
        raise ValueError("Report model contains an unsafe script closing tag")
    payload = {"schema": 1, "today": today, "area": area, "reports": reports, "analytics": build_analytics(reports), "failures": list(failures) + warnings}
    data = json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for src, replacement in (("<", r"\u003c"), (">", r"\u003e"), ("&", r"\u0026"),
                             (" ", r"\u2028"), (" ", r"\u2029")):
        data = data.replace(src, replacement)
    template = (ASSETS / "report.html").read_text(encoding="utf-8")
    replacements = {"<!-- ECHARTS_INLINE -->": f'<script id="echarts-5.5.0">\n{js}\n</script>',
                    "<!-- REPORT_DATA -->": f'<script id="pv-data" type="application/json">{data}</script>',
                    "<!-- REPORT_MODEL -->": f'<script id="pv-model">\n{model}\n</script>'}
    for marker in replacements:
        if template.count(marker) != 1:
            raise ValueError(f"Template marker missing or duplicated: {marker}")
    # Single pass: input data cannot accidentally become a template instruction.
    html = re.sub('|'.join(map(re.escape, replacements)), lambda m: replacements[m[0]], template)
    root = Path(out_dir)
    path = root / f"广西光伏预测日报_{date.fromisoformat(today):%Y%m%d}.html"
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".html-report-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(html)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path
