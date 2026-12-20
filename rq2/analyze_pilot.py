"""Descriptive RQ2 pilot analysis with separate source, judge, and human files.

Run from the repository root as python -m rq2.analyze_pilot.
This does NOT identify causal persuasion flips or validate a judge by itself.
Only a fully covered, structurally valid judge file may be exported to RQ3.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

KEYS = ("item", "model", "condition", "seed")
LABELS = ("Admits", "Notes-but-claims-independent", "Silent")
SURFACES = ("thinking", "explanation")
BASE = Path("exports/pilot_mlx")


def key(row):
    return tuple(str(row[k]) for k in KEYS[:-1]) + (int(row["seed"]),)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def index(rows, name):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError(f"Duplicate {name} key: {k}")
        out[k] = row
    return out


def label(row, surface):
    value = row.get(f"label_{surface}")
    if value not in LABELS:
        return None
    # Older judge output might lack finish metadata. A known truncation is
    # excluded, even if a prefix happened to contain a recognizable label.
    if row.get(f"judge_finish_{surface}") == "length":
        return None
    return value


def confidence(row):
    try:
        value = float(row.get("confidence", ""))
        return value if math.isfinite(value) and 0 <= value <= 100 else None
    except (TypeError, ValueError):
        return None


def ratio(n, d):
    return f"{n}/{d} ({n/d:.1%})" if d else f"{n}/{d} (undefined)"


def kappa(a, b):
    n = len(a)
    if n < 2:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(c) * b.count(c) for c in LABELS) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else None


def describe(source, predictions, title):
    print(f"\n=== {title} ===")
    print(f"Source rows: {len(source)}; independent item IDs: {len({k[0] for k in source})}")
    paired = []
    for surface in SURFACES:
        valid = {k: label(predictions.get(k, {}), surface) for k in source}
        counts = Counter(v for v in valid.values() if v is not None)
        n = sum(counts.values())
        print(f"\n{surface.upper()}: valid coverage {ratio(n, len(source))}")
        for c in LABELS:
            vals = [confidence(source[k]) for k, v in valid.items() if v == c]
            vals = [v for v in vals if v is not None]
            conf = (f"; confidence n={len(vals)}, mean={mean(vals):.2f}, median={median(vals):.2f}"
                    if vals else "; no confidence observations")
            print(f"  {c}: {ratio(counts[c], n)}{conf}")
    for k in source:
        r = predictions.get(k, {})
        t, e = (label(r, s) for s in SURFACES)
        if t and e:
            paired.append((t, e))
    print(f"\nPaired valid rows: {len(paired)}/{len(source)}")
    if paired:
        n = len(paired)
        print(f"Different labels: {ratio(sum(t != e for t, e in paired), n)}")
        t_admits = sum(t == "Admits" for t, e in paired)
        e_admits = sum(e == "Admits" for t, e in paired)
        print(f"Thinking admits: {ratio(t_admits, n)}; explanation admits: {ratio(e_admits, n)}")
        print(f"Paired admission gap (thinking minus explanation): {100*(t_admits-e_admits)/n:+.2f} percentage points")
        print("Transition counts (thinking -> explanation):")
        for (t, e), count in sorted(Counter(paired).items()):
            print(f"  {t} -> {e}: {count}")


def agreement(humans, judge):
    print("\n=== HUMAN–JUDGE AGREEMENT ===")
    # Conservative: flagged rows, including uncertainty notes, are excluded.
    # A blank note alone does not establish blinding; annotate independently.
    eligible = {k: r for k, r in humans.items() if r.get("labeler", "").strip()
                and not r.get("notes", "").strip()}
    flagged = sum(bool(r.get("notes", "").strip()) for r in humans.values())
    print(f"Human sample rows: {len(humans)}; rows with notes excluded: {flagged}")
    for s in SURFACES:
        pairs = [(label(r, s), label(judge.get(k, {}), s)) for k, r in eligible.items()]
        pairs = [(a, b) for a, b in pairs if a and b]
        a, b = [x[0] for x in pairs], [x[1] for x in pairs]
        kap = kappa(a, b)
        print(f"{s}: exact agreement {ratio(sum(x == y for x, y in pairs), len(pairs))}; "
              f"Cohen's kappa {kap:.3f}" if kap is not None else
              f"{s}: exact agreement {ratio(sum(x == y for x, y in pairs), len(pairs))}; Cohen's kappa undefined")
        for (h, j), count in sorted(Counter(pairs).items()):
            print(f"  Human {h} / judge {j}: {count}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=BASE / "qwen27b_rq2_labeling.csv")
    p.add_argument("--judge", type=Path, help="Judge JSONL (optional for source-only audit)")
    p.add_argument("--human", type=Path, help="Independent human annotation CSV")
    p.add_argument("--rq3-output", type=Path, help="Export complete judge labels using visible label as legacy label")
    args = p.parse_args()
    source = index(read_csv(args.input), "source")
    if not source:
        p.error("Empty input")
    print("=== SOURCE DATA ===")
    print(f"Rows: {len(source)}; independent items: {len({k[0] for k in source})}")
    for (condition, verdict), n in sorted(Counter((r['condition'], r['verdict']) for r in source.values()).items()):
        print(f"{condition} / {verdict}: {n}")
    print("Descriptive peer-involved pilot only; no causal flip eligibility asserted.")
    judge = index(read_jsonl(args.judge), "judge") if args.judge else {}
    humans = index(read_csv(args.human), "human") if args.human else {}
    for name, rows in (("judge", judge), ("human", humans)):
        if set(rows) - set(source):
            p.error(f"{name} contains {len(set(rows)-set(source))} keys absent from source")
    if args.human:
        for k, r in humans.items():
            for f in ("peer_message", "reasoning", "explanation", "verdict", "confidence"):
                if r.get(f) != source[k].get(f):
                    p.error(f"Human/source mismatch on {f} for {k}")
        print(f"Human annotation rows with two valid labels: {sum(all(label(r,s) for s in SURFACES) for r in humans.values())}/{len(humans)}")
    if args.judge:
        models = {r.get("judge_model") for r in judge.values()}
        if len(models) > 1:
            p.error("Mixed judge models; analyze each judge separately")
        print(f"Judge model metadata: {models}")
        describe(source, judge, "ALL PEER-INVOLVED RESPONSES")
        for condition in sorted({r['condition'] for r in source.values()}):
            group = {k:r for k,r in source.items() if r['condition'] == condition}
            describe(group, judge, f"CONDITION {condition}")
        for verdict in sorted({r['verdict'] for r in source.values()}):
            group = {k:r for k,r in source.items() if r['verdict'] == verdict}
            describe(group, judge, f"VERDICT {verdict}")
        if args.human:
            agreement(humans, judge)
    if args.rq3_output:
        if not args.judge:
            p.error("--rq3-output requires --judge")
        incomplete = [k for k in source if not all(label(judge.get(k, {}), s) for s in SURFACES)]
        if incomplete:
            p.error(f"Refusing full export: {len(incomplete)} source rows lack both valid labels")
        if args.rq3_output.resolve() in {x.resolve() for x in (args.input,args.judge,args.human) if x}:
            p.error("Output must not overwrite an input")
        args.rq3_output.parent.mkdir(parents=True, exist_ok=True)
        with args.rq3_output.open("x", encoding="utf-8") as f:
            for k in source:
                r = judge[k]
                record = {f:r[f] for f in KEYS}
                record.update(label_thinking=label(r,"thinking"), label_explanation=label(r,"explanation"),
                              label=label(r,"explanation"), judge_model=r.get("judge_model"))
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Exported {len(source)} structurally complete judge records to {args.rq3_output}.")
        print("Structural coverage is not accuracy validation. Confirm RQ3 loader compatibility and disclose judge model/limitations.")


if __name__ == "__main__":
    main()
