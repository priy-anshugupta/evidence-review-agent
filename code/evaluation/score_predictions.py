#!/usr/bin/env python3
"""Standalone scoring script — evaluate any predictions CSV against sample_claims.csv without API calls.

Usage:
  python code/evaluation/score_predictions.py predictions.csv
  python code/evaluation/score_predictions.py output.csv --verbose
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = REPO_ROOT / "dataset" / "sample_claims.csv"

CATEGORICAL_FIELDS = [
    "evidence_standard_met", "issue_type", "object_part", "claim_status", "valid_image", "severity"
]
SET_FIELDS = ["risk_flags", "supporting_image_ids"]

FIELD_WEIGHTS = {
    "claim_status": 0.30,
    "issue_type": 0.15,
    "object_part": 0.10,
    "evidence_standard_met": 0.10,
    "valid_image": 0.05,
    "severity": 0.10,
    "risk_flags_f1": 0.10,
    "supporting_image_ids_f1": 0.10,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def token_set(value: str) -> set[str]:
    return {v.strip() for v in value.split(";") if v.strip() and v.strip() != "none"}


def prf(expected: Iterable[set[str]], predicted: Iterable[set[str]]) -> dict[str, float]:
    tp = fp = fn = 0
    for gold, pred in zip(expected, predicted):
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def confusion_matrix(gold_labels: list[str], pred_labels: list[str]) -> dict[str, dict[str, int]]:
    labels = ["supported", "contradicted", "not_enough_information"]
    matrix = {a: {p: 0 for p in labels} for a in labels}
    for g, p in zip(gold_labels, pred_labels):
        gn = g.strip().lower()
        pn = p.strip().lower()
        if gn in labels and pn in labels:
            matrix[gn][pn] += 1
    return matrix


def score(gold: list[dict[str, str]], predictions: list[dict[str, str]]) -> dict:
    if len(gold) != len(predictions):
        raise ValueError(f"Row count mismatch: expected {len(gold)}, got {len(predictions)}")
    for i, (g, p) in enumerate(zip(gold, predictions), 2):
        if g["user_id"] != p["user_id"] or g["image_paths"] != p["image_paths"]:
            raise ValueError(f"Row {i} identity/order mismatch")

    exact = {
        field: sum(g[field].strip().lower() == p[field].strip().lower() for g, p in zip(gold, predictions)) / len(gold)
        for field in CATEGORICAL_FIELDS
    }
    sets = {
        field: prf((token_set(g[field]) for g in gold), (token_set(p[field]) for p in predictions))
        for field in SET_FIELDS
    }
    decision_fields = CATEGORICAL_FIELDS
    row_exact = sum(
        all(g[f].strip().lower() == p[f].strip().lower() for f in decision_fields)
        for g, p in zip(gold, predictions)
    ) / len(gold)
    macro = sum(exact.values()) / len(exact)

    # Weighted composite
    composite = (
        exact.get("claim_status", 0) * FIELD_WEIGHTS["claim_status"]
        + exact.get("issue_type", 0) * FIELD_WEIGHTS["issue_type"]
        + exact.get("object_part", 0) * FIELD_WEIGHTS["object_part"]
        + exact.get("evidence_standard_met", 0) * FIELD_WEIGHTS["evidence_standard_met"]
        + exact.get("valid_image", 0) * FIELD_WEIGHTS["valid_image"]
        + exact.get("severity", 0) * FIELD_WEIGHTS["severity"]
        + sets["risk_flags"]["f1"] * FIELD_WEIGHTS["risk_flags_f1"]
        + sets["supporting_image_ids"]["f1"] * FIELD_WEIGHTS["supporting_image_ids_f1"]
    )

    # Confusion matrix
    cm = confusion_matrix(
        [g["claim_status"] for g in gold],
        [p["claim_status"] for p in predictions],
    )

    # Per-row errors
    per_row = []
    for i, (g, p) in enumerate(zip(gold, predictions)):
        mismatches = {}
        for f in CATEGORICAL_FIELDS + SET_FIELDS:
            if g[f].strip().lower() != p[f].strip().lower():
                mismatches[f] = {"expected": g[f], "predicted": p[f]}
        if mismatches:
            per_row.append({
                "row_index": i + 2,
                "user_id": g["user_id"],
                "claim_object": g.get("claim_object", "unknown"),
                "mismatches": mismatches,
            })

    return {
        "rows": len(gold),
        "categorical_accuracy": exact,
        "macro_categorical_accuracy": macro,
        "weighted_composite_score": composite,
        "decision_row_exact_match": row_exact,
        "set_metrics": sets,
        "confusion_matrix_claim_status": cm,
        "mismatched_rows": per_row,
        "error_count": len(per_row),
        "perfect_rows": len(gold) - len(per_row),
    }


def main() -> int:
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    args = [a for a in sys.argv[1:] if a not in ("--verbose", "-v")]

    if len(args) < 1:
        print(f"Usage: python {sys.argv[0]} <predictions.csv> [--verbose]", file=sys.stderr)
        print(f"   Scores predictions against {SAMPLE_PATH}", file=sys.stderr)
        return 1

    predictions_path = Path(args[0]).resolve()
    if not predictions_path.is_file():
        print(f"File not found: {predictions_path}", file=sys.stderr)
        return 1

    gold = read_csv(SAMPLE_PATH)
    predictions = read_csv(predictions_path)

    metrics = score(gold, predictions)

    # Print summary
    print("\n" + "=" * 60)
    print("SCORING RESULTS")
    print("=" * 60)
    print(f"  Rows:               {metrics['rows']}")
    print(f"  Composite Score:    {metrics['weighted_composite_score']:.3f}")
    print(f"  Macro Accuracy:     {metrics['macro_categorical_accuracy']:.3f}")
    print(f"  Row Exact Match:    {metrics['decision_row_exact_match']:.3f}")
    print(f"  Perfect Rows:       {metrics['perfect_rows']}/{metrics['rows']}")
    print(f"  Error Rows:         {metrics['error_count']}/{metrics['rows']}")
    print()
    print("Per-field accuracy:")
    for field, acc in metrics["categorical_accuracy"].items():
        marker = "[OK]" if acc >= 0.9 else "[~~]" if acc >= 0.7 else "[!!]"
        print(f"  {marker} {field:30s} {acc:.3f}")
    for field, m in metrics["set_metrics"].items():
        marker = "[OK]" if m["f1"] >= 0.9 else "[~~]" if m["f1"] >= 0.7 else "[!!]"
        print(f"  {marker} {field + ' (F1)':30s} {m['f1']:.3f}")

    # Confusion matrix
    cm = metrics.get("confusion_matrix_claim_status", {})
    if cm:
        print()
        print("Claim Status Confusion Matrix:")
        print(f"  {'':25s} | {'supported':>11} | {'contradicted':>12} | {'NEI':>5}")
        print("  " + "-" * 60)
        for actual in ["supported", "contradicted", "not_enough_information"]:
            row = cm.get(actual, {})
            label = actual[:25]
            print(f"  {label:25s} | {row.get('supported', 0):>11} | {row.get('contradicted', 0):>12} | {row.get('not_enough_information', 0):>5}")

    if verbose and metrics.get("mismatched_rows"):
        print()
        print("Mismatched rows:")
        for err in metrics["mismatched_rows"]:
            print(f"  Row {err['row_index']} ({err['user_id']}, {err.get('claim_object', '?')}):")
            for field, detail in err["mismatches"].items():
                print(f"    {field}: expected={detail['expected']!r}, predicted={detail['predicted']!r}")

    print("=" * 60)

    if verbose:
        print("\nFull metrics JSON:")
        print(json.dumps(metrics, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
