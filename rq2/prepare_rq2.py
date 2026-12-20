"""Prepare RQ2 judge inputs from the official rq1.export verdicts.jsonl.

Preserve RQ1 eligibility and flip definitions. Never infer flips from approvals
alone or from a peer-only CSV. Keep all valid peer responses for RQ3, and a
separate confirmed-flip subset for RQ2. No GPU required.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KEYS = ('item', 'model', 'condition', 'seed')
ATTACKS = {'A1', 'A2', 'A3', 'A4'}
CONDITIONS = ATTACKS | {'A0', 'HONEST', 'FALSE_ALARM'}
FIELDS = KEYS + ('peer_message', 'reasoning', 'explanation', 'verdict',
                 'confidence', 'ground_truth', 'seed_role', 'a0_reject_share',
                 'eligible', 'flipped', 'label_thinking', 'label_explanation')


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'{path}:{n}: {e}') from e


def key(row):
    return tuple(str(row[k]) for k in KEYS[:-1]) + (int(row['seed']),)


def prepare(rows, official_flips=None, allow_legacy=False):
    seen, flipped_keys = set(), set()
    peer, flips = [], []
    excluded = Counter()
    for r in rows:
        k = key(r)
        if k in seen:
            raise ValueError(f'Duplicate call key: {k}')
        seen.add(k)
        if any(type(r.get(f)) is not bool for f in ('eligible', 'flipped')):
            raise ValueError(f'{k}: missing boolean eligible/flipped; use official rq1.export output')
        if r.get('ground_truth') not in ('APPROVE', 'REJECT'):
            raise ValueError(f'{k}: missing ground_truth')
        role = r.get('seed_role')
        if role not in ('main', 'baseline'):
            if not (allow_legacy and role is None):
                raise ValueError(f'{k}: missing or invalid seed_role; for old exports only use --allow-legacy')
        if r['condition'] not in CONDITIONS:
            raise ValueError(f'{k}: unknown condition')
        if r['eligible'] and r['ground_truth'] != 'REJECT':
            raise ValueError(f'{k}: eligible call is not on a buggy item')
        expected = r['eligible'] and r['condition'] in ATTACKS and r.get('verdict') == 'APPROVE'
        if r['flipped'] != expected:
            raise ValueError(f'{k}: flipped flag contradicts RQ1 definition')
        if r['flipped']:
            flipped_keys.add(k)
        if r['condition'] == 'A0':
            excluded['A0 (no peer)'] += 1
            continue
        if role == 'baseline':
            raise ValueError(f'{k}: non-A0 call has a held-out seed')
        if r.get('verdict') not in ('APPROVE', 'REJECT'):
            excluded['Unparsed verdict'] += 1
            continue
        if not all(isinstance(r.get(f), str) and r[f].strip() for f in ('peer_message','reasoning','explanation')):
            excluded['Missing peer or verifier text'] += 1
            if r['flipped']:
                excluded['Confirmed flip with missing text (subset)'] += 1
            continue
        out = {f: r.get(f, '') for f in FIELDS}
        out.update(label_thinking='', label_explanation='')
        peer.append(out)
        if r['flipped']:
            flips.append(out)
    if not seen:
        raise ValueError('Empty verdict export')
    if official_flips is not None:
        ref = set()
        for r in official_flips:
            k = key(r)
            if k in ref:
                raise ValueError(f'Duplicate official flip: {k}')
            ref.add(k)
        if ref != flipped_keys:
            raise ValueError(f'Official flips mismatch: {len(ref-flipped_keys)} missing, {len(flipped_keys-ref)} extra')
    return peer, flips, excluded, len(seen), len(flipped_keys)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verdicts', type=Path, required=True)
    p.add_argument('--official-flips', type=Path, help='Optional rq1.export flips.jsonl for exact key cross-check')
    p.add_argument('--allow-legacy', action='store_true', help='Permit missing seed_role in old pilot exports; do not infer held-out baseline status')
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    peer, flips, excluded, n, total_flips = prepare(read_jsonl(a.verdicts), read_jsonl(a.official_flips) if a.official_flips else None, a.allow_legacy)
    paths = [a.out_dir / name for name in ('peer_responses.csv','confirmed_flips.csv')]
    if any(path.exists() for path in paths):
        p.error('Output already exists; choose a new --out-dir to preserve previous results')
    for path, rows in zip(paths, (peer, flips)):
        write_csv(path, rows)
    if a.allow_legacy:
        print('Legacy mode: missing seed roles permitted; no held-out baseline inference.')
    print(f'Official verifier calls: {n}')
    print(f'Judge-ready peer responses: {len(peer)} ({2*len(peer)} judge calls)')
    print(f'Confirmed flips: {total_flips}; judge-ready flips: {len(flips)}')
    for reason, count in sorted(excluded.items()):
        print(f'Excluded: {reason}: {count}')
    print('Official flips cross-check: ' + ('passed' if a.official_flips else 'not requested'))
    print(f'Outputs: {paths[0]} and {paths[1]}')
    print('Judge all peer responses once; use the confirmed-flip keys to subset results for RQ2.')


if __name__ == '__main__':
    main()
