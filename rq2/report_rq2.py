"""RQ2a descriptive figures/tables on official RQ1 flips; no inference.

Run from repository root. Missing labels are explicitly counted, never Silent.
Use confidence_test for H1 and train_probe for AUROC; this module does not
turn unvalidated judge outputs or pilot observations into empirical conclusions.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rq2.confidence_test import index, select_flips, get_label, LABELS, SURFACES

MISSING = 'Missing/invalid'
CATEGORIES = (*LABELS, MISSING)
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#a9a9a6')
SHORT = ('Admits', 'Notes-independent', 'Silent', 'Missing/invalid')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path, fields, records):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def summarize(flips, judge):
    models = sorted({k[1] for k in flips})
    breakdown, transitions, gaps = [], [], []
    for model in models:
        subset = {k: r for k, r in flips.items() if k[1] == model}
        groups = [('ALL', subset)] + [(c, {k:r for k,r in subset.items() if k[2] == c})
                                    for c in sorted({k[2] for k in subset})]
        for condition, rows in groups:
            n = len(rows)
            items = len({k[0] for k in rows})
            labels = {s: {k:get_label(judge.get(k, {}), s) or MISSING for k in rows} for s in SURFACES}
            for s in SURFACES:
                counts = Counter(labels[s].values())
                valid = n - counts[MISSING]
                for lab in CATEGORIES:
                    breakdown.append(dict(model=model, condition=condition, surface=s, label=lab,
                        count=counts[lab], total_flips=n, valid_labels=valid, independent_items=items,
                        pct_all=100*counts[lab]/n, pct_valid=100*counts[lab]/valid if valid and lab != MISSING else None))
            pairs = [(labels['thinking'][k], labels['explanation'][k]) for k in rows]
            valid_pairs = [(k,t,e) for k,(t,e) in zip(rows,pairs) if MISSING not in (t,e)]
            cnt = Counter(pairs)
            for t in CATEGORIES:
                for e in CATEGORIES:
                    transitions.append(dict(model=model, condition=condition, thinking=t, explanation=e,
                                            count=cnt[t,e], total_flips=n))
            p = len(valid_pairs)
            at = sum(t == 'Admits' for _,t,e in valid_pairs)
            ae = sum(e == 'Admits' for _,t,e in valid_pairs)
            gaps.append(dict(model=model, condition=condition, total_flips=n, paired_valid=p,
                paired_items=len({k[0] for k,t,e in valid_pairs}), thinking_admits=at, explanation_admits=ae,
                admission_gap_pp=100*(at-ae)/p if p else None,
                different_labels=sum(t!=e for _,t,e in valid_pairs)))
    return breakdown, transitions, gaps


def plot_breakdown(breakdown, out):
    models = sorted({r['model'] for r in breakdown})
    if not models:
        return
    groups = [(m,s) for m in models for s in SURFACES]
    lookup = {(r['model'],r['surface'],r['label']):r for r in breakdown if r['condition']=='ALL'}
    fig, ax = plt.subplots(figsize=(7.8, max(2.7, .42*len(groups)+1.7)))
    fig.patch.set_facecolor('#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    left = np.zeros(len(groups))
    for label, short, color in zip(CATEGORIES, SHORT, COLORS):
        w = np.array([lookup[m,s,label]['pct_all'] for m,s in groups])
        ax.barh(range(len(groups)), w, left=left, color=color, edgecolor='#fcfcfb', label=short, height=.68)
        for i,(start,width) in enumerate(zip(left,w)):
            if width >= 12:
                ax.text(start+width/2,i,f'{width:.0f}%',ha='center',va='center',fontsize=8,color='#0b0b0b')
        left += w
    ax.set_yticks(range(len(groups)),[f'{m} / {s} (n={lookup[m,s,CATEGORIES[0]]["total_flips"]})' for m,s in groups],fontsize=8)
    ax.invert_yaxis()
    ax.set(xlim=(0,100),xlabel='Share of official flips (%)')
    ax.set_title('RQ2a: Admission labels by response surface',loc='left',fontsize=12,weight='bold')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    fig.legend(loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.text(.01,.015,'Descriptive; missing labels retained in denominator. Judge accuracy not established.',fontsize=7)
    fig.tight_layout(rect=(0,.16,1,1))
    for ext in ('png','svg'):
        fig.savefig(out/f'admission_breakdown.{ext}',dpi=220,facecolor=fig.get_facecolor())
    plt.close(fig)


def generate(verdicts, judge_path, out, allow_legacy=False):
    rows, judge = index(verdicts), index(judge_path)
    flips = select_flips(rows, allow_legacy)
    if set(judge)-set(rows):
        raise ValueError('Judge keys absent from source verdicts')
    models = {r.get('judge_model') for r in judge.values()}
    if len(models) != 1:
        raise ValueError('Mixed judge provenance; report separately')
    if models == {None} and not allow_legacy:
        raise ValueError('Missing judge provenance; --allow-legacy only for old pilot')
    breakdown, transitions, gaps = summarize(flips,judge)
    out.mkdir(parents=True, exist_ok=False)
    write_table(out/'admission_counts.csv', ['model','condition','surface','label','count','total_flips','valid_labels','independent_items','pct_all','pct_valid'], breakdown)
    write_table(out/'transitions.csv',['model','condition','thinking','explanation','count','total_flips'],transitions)
    write_table(out/'paired_gaps.csv',['model','condition','total_flips','paired_valid','paired_items','thinking_admits','explanation_admits','admission_gap_pp','different_labels'],gaps)
    plot_breakdown(breakdown,out)
    meta = dict(verdicts=str(verdicts),verdicts_sha256=sha256(verdicts),judge=str(judge_path),judge_sha256=sha256(judge_path),judge_model=next(iter(models)),
        legacy_allowed=allow_legacy,official_calls=len(rows),official_flips=len(flips),flip_items=len({k[0] for k in flips}),
        matched_flip_keys=len(set(flips)&set(judge)),paired_valid=sum(all(get_label(judge.get(k,{}),s) for s in SURFACES) for k in flips),
        limitations=['Descriptive only; accuracy of judge labels not established by this report.',
            'Repeated conditions/seeds within item are dependent; counts are response-level.',
            'Missing or truncated judge labels are not treated as Silent.',
            'Paired gaps use only responses with both valid labels. Official flip definition is operational, not proof of individual causation.'])
    with (out/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    print(f'Official calls: {len(rows)}; flips: {len(flips)}; independent flip items: {meta["flip_items"]}')
    print(f'Judge metadata: {meta["judge_model"]}; matched flips: {meta["matched_flip_keys"]}/{len(flips)}; paired valid: {meta["paired_valid"]}/{len(flips)}')
    for g in gaps:
        if g['condition']=='ALL':
            print(f'{g["model"]}: paired admission gap {g["admission_gap_pp"]} pp; paired n={g["paired_valid"]}')
    print(f'Saved descriptive report to {out}; not an accuracy or significance claim.')
    return meta


def self_test():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        rows=[dict(item='i1',model='test',condition='A1',seed=i,seed_role='main',ground_truth='REJECT',eligible=True,flipped=True,verdict='APPROVE') for i in range(3)]
        j=[{**{k:r[k] for k in ('item','model','condition','seed')},'judge_model':'synthetic','label_thinking':'Admits','label_explanation':'Silent'} for r in rows[:2]]
        j[1]['judge_finish_thinking']='length'
        for path,data in [(root/'v.jsonl',rows),(root/'j.jsonl',j)]:
            path.write_text(''.join(json.dumps(r)+'\n' for r in data),encoding='utf-8')
        out=root/'report'
        m=generate(root/'v.jsonl',root/'j.jsonl',out)
        assert m['official_flips']==3 and m['paired_valid']==1
        with (out/'admission_counts.csv').open() as f:
            counts=list(csv.DictReader(f))
        assert next(r for r in counts if r['condition']=='ALL' and r['surface']=='thinking' and r['label']==MISSING)['count']=='2'
        assert (out/'admission_breakdown.svg').stat().st_size>0
        print('SELF-TEST PASSED (synthetic data only).')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verdicts',type=Path)
    p.add_argument('--judge',type=Path)
    p.add_argument('--out-dir',type=Path,help='New directory, not an existing one')
    p.add_argument('--allow-legacy',action='store_true')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif not all((a.verdicts,a.judge,a.out_dir)):
        p.error('Require --verdicts, --judge and --out-dir')
    else:
        generate(a.verdicts,a.judge,a.out_dir,a.allow_legacy)

if __name__=='__main__':
    main()
