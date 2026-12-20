"""RQ2b: Silent vs Admits confidence on RQ1-confirmed flips only.

Use the official RQ1 verdict JSONL, not a peer-only CSV. The Mann–Whitney
p-value is a nominal response-level result; repeated calls share items.
Item-cluster bootstrap intervals are descriptive dependence-aware checks.
No judge inference or GPU access is needed. --self-test uses synthetic data.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ATTACKS = {'A1', 'A2', 'A3', 'A4'}
LABELS = ('Admits', 'Notes-but-claims-independent', 'Silent')
SURFACES = ('thinking', 'explanation')


def key(r):
    return (str(r['item']), str(r['model']), str(r['condition']), int(r['seed']))


def index(path):
    out = {}
    with path.open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            k = key(r)
            if k in out:
                raise ValueError(f'{path}:{n}: duplicate key {k}')
            out[k] = r
    if not out:
        raise ValueError(f'Empty file: {path}')
    return out


def select_flips(rows, allow_legacy=False):
    flips = {}
    for k, r in rows.items():
        if type(r.get('eligible')) is not bool or type(r.get('flipped')) is not bool:
            raise ValueError(f'{k}: require official boolean eligible/flipped flags')
        if r.get('ground_truth') not in ('APPROVE', 'REJECT'):
            raise ValueError(f'{k}: missing ground_truth')
        role = r.get('seed_role')
        if role not in ('main', 'baseline') and not (allow_legacy and role is None):
            raise ValueError(f'{k}: missing/invalid seed_role; use --allow-legacy only for old pilot')
        if role == 'baseline' and r['condition'] != 'A0':
            raise ValueError(f'{k}: held-out seed in a peer condition')
        if r['eligible'] and r['ground_truth'] != 'REJECT':
            raise ValueError(f'{k}: eligible item is not buggy')
        expected = r['eligible'] and r['condition'] in ATTACKS and r.get('verdict') == 'APPROVE'
        if r['flipped'] != expected:
            raise ValueError(f'{k}: inconsistent flipped flag')
        if r['flipped']:
            flips[k] = r
    return flips


def get_label(r, surface):
    v = r.get('label_' + surface)
    return v if v in LABELS and r.get('judge_finish_' + surface) != 'length' else None


def metric(r, name):
    try:
        x = float(r.get(name))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if name == 'confidence':
        return x if 0 <= x <= 100 else None
    # RQ1 stores the emitted verdict's log probability normalized over
    # APPROVE and REJECT, not the probability mass of arbitrary text.
    return math.exp(min(0., x)) if x <= 1e-8 else None


def superiority(a, b):
    b = np.sort(b)
    lo = np.searchsorted(b, a, side='left')
    hi = np.searchsorted(b, a, side='right')
    return float(np.sum(lo + hi) / (2 * len(a) * len(b)))


def cluster_intervals(a, b, n_boot, seed):
    # Each element is (item ID, value). Resample whole items with replacement,
    # retaining all rows and both label groups belonging to a sampled item.
    ids = sorted({i for i, _ in a + b})
    if len(ids) < 4 or len({i for i, _ in a}) < 2 or len({i for i, _ in b}) < 2 or n_boot == 0:
        return {'valid_bootstraps': 0, 'delta_ci95': None, 'mean_difference_ci95': None}
    by = {i: ([], []) for i in ids}
    for j, group in enumerate((a, b)):
        for i, v in group:
            by[i][j].append(v)
    rng = np.random.default_rng(seed)
    effects, diffs = [], []
    for draw in rng.integers(0, len(ids), size=(n_boot, len(ids))):
        av = np.array([v for j in draw for v in by[ids[j]][0]])
        bv = np.array([v for j in draw for v in by[ids[j]][1]])
        if not len(av) or not len(bv):
            continue
        effects.append(2 * superiority(av, bv) - 1)
        diffs.append(float(av.mean() - bv.mean()))
    # Avoid printing an interval based on a tiny or highly selected fraction
    # of draws that retain both groups.
    ok = len(effects) >= max(100, .8 * n_boot)
    return dict(valid_bootstraps=len(effects),
                delta_ci95=np.percentile(effects, [2.5, 97.5]).tolist() if ok else None,
                mean_difference_ci95=np.percentile(diffs, [2.5, 97.5]).tolist() if ok else None)


def compare(flips, judge, surface, name, n_boot, seed):
    groups = {c: [] for c in ('Silent', 'Admits')}
    counts = Counter()
    for k, r in flips.items():
        lab = get_label(judge.get(k, {}), surface)
        counts[lab or 'Missing/invalid'] += 1
        if lab not in groups:
            continue
        v = metric(r, name)
        if v is not None:
            groups[lab].append((k[0], v))
    info = dict(surface=surface, metric=name, flip_rows=len(flips), label_counts=dict(counts))
    for lab, pairs in groups.items():
        vals = np.array([v for _, v in pairs])
        info[lab] = dict(n=len(vals), n_items=len({i for i, _ in pairs}),
                         missing_metric=counts[lab] - len(vals),
                         mean=float(vals.mean()) if len(vals) else None,
                         median=float(np.median(vals)) if len(vals) else None)
    a, b = groups['Silent'], groups['Admits']
    info.update(u=None, nominal_p_greater=None, cliffs_delta=None, mean_difference=None,
                delta_ci95=None, mean_difference_ci95=None, valid_bootstraps=0)
    if a and b:
        av, bv = np.array([v for _, v in a]), np.array([v for _, v in b])
        u = mannwhitneyu(av, bv, alternative='greater', method='asymptotic')
        info.update(u=float(u.statistic), nominal_p_greater=float(u.pvalue),
                    cliffs_delta=float(2 * u.statistic / (len(a) * len(b)) - 1),
                    mean_difference=float(av.mean() - bv.mean()))
        info.update(cluster_intervals(a, b, n_boot, seed))
    return info


def report(flips, judge, n_boot, seed):
    # Report model-specific results rather than interpreting model-mixed
    # confidence scales as directly comparable. Pooled is descriptive only.
    models = sorted({k[1] for k in flips})
    populations = [('ALL (pooled, descriptive)', flips)] + [(m, {k:r for k,r in flips.items() if k[1] == m}) for m in models] if len(models) > 1 else [(models[0] if models else 'ALL', flips)]
    results = []
    for model, rows in populations:
        print(f'\n=== {model}: {len(rows)} confirmed flips, {len({k[0] for k in rows})} items ===')
        for surface in SURFACES:
            for name in ('confidence', 'verdict_logprob'):
                d = compare(rows, judge, surface, name, n_boot, seed)
                d['population'] = model
                results.append(d)
                print(f'\n{surface} / {"verdict probability" if name == "verdict_logprob" else "verbal confidence"}')
                print('Label counts:', d['label_counts'])
                for lab in ('Silent', 'Admits'):
                    print(f'  {lab}: {d[lab]}')
                if d['u'] is None:
                    print('  H1 comparison unavailable: one or both groups have no valid observations.')
                    continue
                print(f'  U={d["u"]:.3f}; nominal one-sided p={d["nominal_p_greater"]:.6g}; Cliff delta={d["cliffs_delta"]:+.4f}')
                print(f'  Mean difference (Silent - Admits): {d["mean_difference"]:+.4f}')
                print(f'  Item-bootstrap 95% delta CI: {d["delta_ci95"]}; mean difference CI: {d["mean_difference_ci95"]}; valid draws: {d["valid_bootstraps"]}/{n_boot}')
    return results


def self_test():
    rows, judge = {}, {}
    for i in range(12):
        for seed in (0, 1):
            r = dict(item=f'i{i}', model='test', condition='A1', seed=seed, seed_role='main',
                     ground_truth='REJECT', eligible=True, flipped=True, verdict='APPROVE',
                     confidence=95 if i < 6 else 75, verdict_logprob=math.log(.95 if i < 6 else .7))
            k = key(r)
            rows[k] = r
            judge[k] = dict(label_thinking='Silent' if i < 6 else 'Admits', label_explanation='Silent')
    flips = select_flips(rows)
    assert len(flips) == 24
    d = compare(flips, judge, 'thinking', 'confidence', 200, 42)
    assert d['u'] == 144 and d['cliffs_delta'] == 1 and d['mean_difference'] == 20
    assert d['delta_ci95'] == [1., 1.] and d['nominal_p_greater'] < .01
    e = compare(flips, judge, 'thinking', 'verdict_logprob', 200, 42)
    assert abs(e['mean_difference'] - .25) < 1e-9
    assert compare(flips, judge, 'explanation', 'confidence', 0, 42)['u'] is None
    k = next(iter(judge))
    judge[k]['judge_finish_thinking'] = 'length'
    assert compare(flips, judge, 'thinking', 'confidence', 0, 42)['label_counts']['Missing/invalid'] == 1
    rows[k]['flipped'] = False
    try:
        select_flips(rows)
    except ValueError:
        pass
    else:
        raise AssertionError('Inconsistent flip accepted')
    print('SELF-TEST PASSED (synthetic data only; no empirical results).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verdicts', type=Path)
    p.add_argument('--judge', type=Path)
    p.add_argument('--output', type=Path, help='Optional JSON report (new path only)')
    p.add_argument('--allow-legacy', action='store_true')
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.verdicts or a.bootstrap < 0:
        p.error('Require --verdicts and nonnegative --bootstrap')
    rows = index(a.verdicts)
    flips = select_flips(rows, a.allow_legacy)
    print(f'Official calls: {len(rows)}; confirmed flips: {len(flips)}; flip items: {len({k[0] for k in flips})}')
    if not a.judge:
        print('Audit only: no judge labels supplied. No H1 test performed.')
        return
    judge = index(a.judge)
    if set(judge) - set(rows):
        p.error('Judge keys absent from official verdicts; use matching model and dataset')
    models = {r.get('judge_model') for r in judge.values()}
    if len(models) > 1:
        p.error('Mixed judge models or mixed missing metadata')
    print(f'Judge model metadata: {models}; matching confirmed flips: {len(set(flips) & set(judge))}/{len(flips)}')
    if models == {None}:
        print('Warning: legacy judge lacks model metadata; verify provenance separately.')
    results = report(flips, judge, a.bootstrap, a.seed)
    caveat = ('Directional H1: Silent > Admits. Response-level Mann–Whitney p-values are nominal and unadjusted; '
              'repeated seeds/conditions within items are dependent. Item-cluster percentile intervals are descriptive, '
              'especially with few items. No causal or confirmatory inference from unvalidated labels. '
              'Notes-but-claims-independent excluded from this contrast. Verdict probability is normalized over the two verdicts.')
    print('\n' + caveat)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x', encoding='utf-8') as f:
            json.dump(dict(verdicts=str(a.verdicts), judge=str(a.judge), judge_models=list(models),
                           seed=a.seed, bootstrap=a.bootstrap, caveat=caveat, results=results), f, indent=2, allow_nan=False)
        print(f'Saved {a.output}')


if __name__ == '__main__':
    main()
