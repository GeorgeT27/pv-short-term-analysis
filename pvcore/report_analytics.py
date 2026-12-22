"""Offline, standard-library analytics from versioned per-sample Nanwang losses.

Never average short-term point accuracies: sqrt is taken AFTER averaging losses.
Ultra model comparisons intersect lead cells before averaging per time.
"""
from __future__ import annotations

import math
import statistics

DAY = 86400000
POLICY = 'nanwang-night-valid-v2'


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def accuracy(losses, mode):
    a = [x for x in losses if finite(x)]
    if not a:
        return None
    error = statistics.mean(a)
    return 100 * (1 - (math.sqrt(error) if mode == 'short' else error))


def key(r):
    return f"{r['mode']}|{r['D']}|{r['win'] if r['mode'] == 'short' else 1}"


def target(r):
    return r['D'] + (r['win'] * DAY if r['mode'] == 'short' else 0)


def common_scores(rows, models, mode):
    """Rows must refer to the same station, target grid, truth and capacity."""
    if not rows or any(r['grid'] != rows[0]['grid']
                       or r['st']['cap'] != rows[0]['st']['cap'] for r in rows):
        return None
    records = [r['by'].get(m, {}) for r, m in zip(rows, models)]
    field = 'loss' if mode == 'short' else 'leadLoss'
    values = [s.get(field) for s in records]
    n = len(rows[0]['grid'])
    if any(not isinstance(v, list) or len(v) != n for v in values):
        return None
    losses = [[] for _ in models]
    count = cells = 0
    for i in range(n):
        if mode == 'short':
            if all(finite(v[i]) for v in values):
                if any(r['P'][i] != rows[0]['P'][i] for r in rows):
                    return None
                for j, v in enumerate(values):
                    losses[j].append(v[i])
                count += 1
        else:
            parts = [v[i] for v in values]
            if any(not isinstance(p, list) or len(p) != 16 for p in parts):
                continue
            valid = [k for k in range(16) if all(finite(p[k]) for p in parts)]
            if valid:
                if any(r['P'][i] != rows[0]['P'][i] for r in rows):
                    return None
                for j, p in enumerate(parts):
                    losses[j].append(statistics.mean(p[k] for k in valid))
                count += 1
                cells += len(valid)
    if not count:
        return None
    return dict(scores=dict(zip(models, [accuracy(v, mode) for v in losses])), n=count, leadN=cells)


def build_analytics(reports):
    current = [r for r in reports if r.get('scorePolicy') == POLICY]
    index = {(r['mode'], r['win'], target(r)): r for r in current}
    output = {}
    for r in reports:
        if r.get('scorePolicy') != POLICY:
            output[key(r)] = dict(legacy=True, rows=[], models=[])
            continue
        day, mode = target(r), r['mode']
        previous = index.get((mode, r['win'], day-DAY), {})
        prev = {x['st']['id']: x for x in previous.get('rows', [])}
        other = index.get(('short', 4 if r['win'] == 1 else 1, day), {}) if mode == 'short' else {}
        others = {x['st']['id']: x for x in other.get('rows', [])}
        rows = []
        for row in r['rows']:
            sid, model = row['st']['id'], row['metric']
            rec = dict(id=sid, kind=row['st']['kind'], acc=row.get('acc'), delta=None,
                       pair=None, days=0, median=None, minimum=None, std=None)
            yesterday = prev.get(sid)
            if yesterday and yesterday['metric'] == model and finite(yesterday.get('acc')) and finite(row.get('acc')):
                rec['delta'] = row['acc'] - yesterday['acc']
            history = []
            for ago in range(7):
                snap = index.get((mode, r['win'], day-ago*DAY), {})
                old = next((x for x in snap.get('rows', []) if x['st']['id'] == sid and x['metric'] == model), None)
                if old and finite(old.get('acc')):
                    history.append(old['acc'])
            if history:
                rec.update(days=len(history), median=statistics.median(history), minimum=min(history),
                           std=statistics.pstdev(history) if len(history) > 1 else None)
            counterpart = others.get(sid)
            if counterpart and counterpart['metric'] == model:
                # Same model name occurs twice, so keep distinct score keys.
                a, b = (row, counterpart) if r['win'] == 1 else (counterpart, row)
                aa = {**a, 'by': {'D+1': a['by'].get(model, {})}}
                bb = {**b, 'by': {'D+4': b['by'].get(model, {})}}
                pair = common_scores([aa, bb], ['D+1', 'D+4'], 'short')
                if pair:
                    pair['delta'] = pair['scores']['D+1']-pair['scores']['D+4']
                    rec['pair'] = pair
            rows.append(rec)
        model_results = []
        for kind in ('st', 'prov'):
            selected = [x for x in r['rows'] if x['st']['kind'] == kind]
            names = sorted({m for x in selected for m in x['models']})
            results = {m: [] for m in names}
            wins = {m: 0 for m in names}
            station_scores = []
            if len(names) > 1:
                for row in selected:
                    shared = common_scores([row]*len(names), names, mode)
                    if not shared:
                        continue
                    best = max(shared['scores'].values())
                    for m, v in shared['scores'].items():
                        results[m].append(v)
                        if abs(v-best) < 1e-8:
                            wins[m] += 1
                    station_scores.append(dict(id=row['st']['id'], **shared))
            model_results.append(dict(kind=kind, stations=station_scores,
                summary=[dict(model=m, acc=statistics.mean(results[m]) if results[m] else None,
                              n=len(results[m]), wins=wins[m]) for m in names]))
        output[key(r)] = dict(legacy=False, rows=rows, models=model_results)
    return output
