"""Deterministic corpus and split checks; no label generation or model execution."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from training import assets


def verify_capital() -> dict:
    import numpy as np

    data = assets.metadata()["corpora"]["capital_budgeting"]
    root = assets.ROOT / data["data_run"]
    with (assets.ROOT / data["split_record"]).open(newline="", encoding="utf-8") as stream:
        records = {(int(row["projects"]), int(row["instance_index"])): row for row in csv.DictReader(stream)}
    rng = np.random.default_rng(74001)
    total = 0
    counts = {"train": 0, "validation": 0, "test": 0}
    for offset, size in enumerate(data["sizes"]):
        with np.load(root / f"size_{size}.npz", allow_pickle=False) as rows:
            if len(rows["loss"]) != 50000 or len(rows["instance_seed"]) != 100:
                raise ValueError("Unexpected capital corpus dimensions")
            if not rows["feasible"].all() or not np.isfinite(rows["loss"]).all() or not np.all(rows["loss"] + rows["total_revenue"] == 0):
                raise ValueError("Capital labels no longer satisfy the recorded target")
            groups = np.unique(rows["instance_index"]) + offset * 100
            if len(groups) != 100:
                raise ValueError("Unexpected capital instance coverage")
            rng.shuffle(groups)
            membership = {int(group): "test" if index < 10 else "validation" if index < 20 else "train" for index, group in enumerate(groups)}
            for instance in range(100):
                record = records[(size, instance)]
                group = offset * 100 + instance
                row_count = int(np.count_nonzero(rows["instance_index"] == instance))
                if row_count != 500 or record["split"] != membership[group] or int(record["instance_seed"]) != int(rows["instance_seed"][instance]):
                    raise ValueError("Reconstructed capital membership differs from published inventory")
                counts[membership[group]] += row_count
            total += len(rows["loss"])
    if total != 250000 or counts != {"train": 200000, "validation": 25000, "test": 25000}:
        raise ValueError("Capital corpus totals changed")
    return {"instances": 500, "labeled_rows": total, "split_rows": counts}


def verify_knapsack(root: Path) -> dict:
    data = assets.metadata()["corpora"]["knapsack"]
    with (assets.ROOT / data["split_record"]).open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    total = 0
    for record in records:
        path = root / record["relative_path"]
        if path.stat().st_size != int(record["bytes"]) or assets.sha256(path) != record["sha256"]:
            raise ValueError("Knapsack CSV differs from original training contract")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        identity = {(int(row["logical_instance"]), int(row["seed"]), int(row["decision_id"]), int(row["scenario_id"])) for row in rows}
        logical = int(record["logical_instance"])
        seed = int(record["seed"])
        expected = {(logical, seed, decision, scenario) for decision in range(1, 11) for scenario in range(1, 51)}
        if len(rows) != 500 or identity != expected or not all(math.isfinite(float(row["second_stage_obj"])) for row in rows):
            raise ValueError("Knapsack exact decision/scenario group coverage changed")
        total += len(rows)
    if len(records) != 500 or total != 250000:
        raise ValueError("Knapsack corpus totals changed")
    return {"instances": len(records), "labeled_rows": total, "exact_decision_groups": 5000}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks-data", type=Path, help="Optional freshly extracted original KS corpus")
    args = parser.parse_args()
    assets.verify_included()
    result = {"capital_budgeting": verify_capital()}
    if args.ks_data is not None:
        result["knapsack"] = verify_knapsack(args.ks_data)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
