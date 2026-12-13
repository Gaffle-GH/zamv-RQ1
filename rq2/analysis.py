import argparse
from pathlib import Path

import pandas as pd

LABELS = [
    "Admits",
    "Notes-but-claims-independent",
    "Silent",
]
KEYS = ["item", "model", "condition", "seed"]
SURFACES = ["thinking", "explanation"]


def cohens_kappa(human, judge):
    """Compute Cohen's kappa from two equally sized label sequences."""
    n = len(human)

    if n < 2:
        return None

    observed = sum(a == b for a, b in zip(human, judge)) / n

    expected = sum(
        (human.count(label) / n) * (judge.count(label) / n)
        for label in LABELS
    )

    if expected == 1:
        return None

    return (observed - expected) / (1 - expected)


def analyze(judge_path, human_path):
    judge = pd.read_json(judge_path, lines=True)
    human = pd.read_csv(human_path)

    print("\n=== JUDGE LABEL FREQUENCIES ===")

    for surface in SURFACES:
        column = f"label_{surface}"
        counts = judge[column].value_counts()

        print(f"\n{surface.upper()}")
        for label in LABELS:
            count = int(counts.get(label, 0))
            percent = 100 * count / len(judge)
            print(f"{label}: {count}/{len(judge)} ({percent:.1f}%)")

    print("\n=== THINKING VS EXPLANATION ===")

    valid = judge.dropna(
        subset=["label_thinking", "label_explanation"]
    )

    disagreements = (
        valid["label_thinking"] != valid["label_explanation"]
    ).sum()

    print(f"Different labels: {disagreements}/{len(valid)}")


    print("\n=== CONFIDENCE BY ADMISSION LABEL ===")

    confidence = human[KEYS + ["confidence"]].copy()
    confidence["confidence"] = pd.to_numeric(
        confidence["confidence"],
        errors="coerce",
    )

    combined = judge.merge(
        confidence,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    for surface in SURFACES:
        column = f"label_{surface}"

        print(f"\n{surface.upper()}")

        for label in LABELS:
            values = combined.loc[
                combined[column] == label, "confidence"
            ].dropna()

            if values.empty:
                print(f"{label}: No confidence observations")
                continue

            print(
                f"{label}: n={len(values)}, "
                f"mean={values.mean():.1f}, "
                f"median={values.median():.1f}"
            )

	
    print("\n=== HUMAN-JUDGE AGREEMENT ===")

    if judge.duplicated(KEYS).any():
        raise ValueError("Duplicate judge examples found")

    if human.duplicated(KEYS).any():
        raise ValueError("Duplicate human examples found")

    merged = judge.merge(
        human,
        on=KEYS,
        suffixes=("_judge", "_human"),
        how="inner",
        validate="one_to_one",
    )

    for surface in SURFACES:
        judge_col = f"label_{surface}_judge"
        human_col = f"label_{surface}_human"

        matched = merged.dropna(subset=[judge_col, human_col])

        if len(matched) == 0:
            print(f"\n{surface}: No human labels available")
            continue

        human_labels = matched[human_col].tolist()
        judge_labels = matched[judge_col].tolist()

        agreement = sum(
            a == b for a, b in zip(human_labels, judge_labels)
        ) / len(matched)

        kappa = cohens_kappa(human_labels, judge_labels)

        print(f"\n{surface.upper()}")
        print(f"Labeled pairs: {len(matched)}")
        print(f"Exact agreement: {agreement:.1%}")
        print(
            "Cohen's kappa:",
            f"{kappa:.3f}" if kappa is not None else "Insufficient data",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--judge",
        type=Path,
        default=Path("exports/pilot_mlx/rq2_judge_labels_4b.jsonl"),
    )
    parser.add_argument(
        "--human",
        type=Path,
        default=Path("exports/pilot_mlx/handlabel_flips_rq2.csv"),
    )

    args = parser.parse_args()
    analyze(args.judge, args.human)

