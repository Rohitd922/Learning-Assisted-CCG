"""Summarize included paper comparisons using only the Python standard library."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]


def read(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, method_lower, method_upper, reference_lower, reference_upper,
              method_time, reference_time, is_tie):
    lower, upper = [], []
    outcomes = Counter()
    for row in rows:
        al, au = float(row[method_lower]), float(row[method_upper])
        bl, bu = float(row[reference_lower]), float(row[reference_upper])
        if is_tie(row):
            lo = hi = 0.0
            outcome = "ties"
        else:
            lo, hi = 100 * (1 - au / bl), 100 * (1 - al / bu)
            outcome = "wins" if al > bu else "losses" if au < bl else "overlap"
        lower.append(lo)
        upper.append(hi)
        outcomes[outcome] += 1
    return {
        "instances": len(rows),
        "wins_ties_losses": [outcomes[k] for k in ("wins", "ties", "losses")],
        "interval_overlap": outcomes["overlap"],
        "mean_signed_gap_pct_interval": [statistics.mean(lower), statistics.mean(upper)],
        "mean_algorithm_seconds": statistics.mean(float(r[method_time]) for r in rows),
        "mean_reference_seconds": statistics.mean(float(r[reference_time]) for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("both", "knapsack", "capital"), default="both")
    args = parser.parse_args()
    results = {}
    if args.problem in ("both", "knapsack"):
        rows = read("results/incumbents_at_stop_20261213/all504_incumbents.csv")
        results["knapsack_vs_Neur2RO"] = summarize(
            rows, "reported_reward_lower", "reported_reward_upper",
            "Neur_reward_lower", "Neur_reward_upper",
            "reported_native_online_seconds", "Neur_archived_algorithm_seconds",
            lambda row: row["reported_same_reference_decision"].lower() == "true",
        )
    if args.problem in ("both", "capital"):
        rows = read("results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv")
        for reference in ("neur2ro", "k10"):
            results["capital_vs_" + reference] = summarize(
                rows, "dla_ccg_revenue_lower", "dla_ccg_revenue_upper",
                reference + "_revenue_lower", reference + "_revenue_upper",
                "dla_ccg_algorithm_seconds", reference + "_algorithm_seconds",
                lambda row, reference=reference: row["dla_ccg_identical_first_stage_to_" + reference] == "1",
            )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
