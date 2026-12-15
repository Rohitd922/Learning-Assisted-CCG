"""Score one fixed zero decision/scenario using a released pretrained model.

This demonstration uses a benchmark input and neural inference only. It does not
train, search for scenarios, evaluate recourse, or create a mathematical program.
Predictions are estimates, not the certified objectives in the result CSVs.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def score(application: str) -> dict:
    import numpy as np

    if application == "ks":
        inventory = json.loads((ROOT / "reproduce/protocols/knapsack_primary.json").read_text())
        job = inventory["jobs"][0]
        data = json.loads((ROOT / job["input_path"]).read_text())["data"]
        path = ROOT / "experiment_knapsack/src/cnas_ks_budget_tuning_20261209_v1/neural_worker.py"
        spec = importlib.util.spec_from_file_location("public_ks_inference_worker", path)
        worker_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker_module)
        model_root = ROOT / "experiment_knapsack/artifacts/second_stage_deepset/deepset_v15p1_solver_ready/knapsack_v15p1_scaleaware_rank_20260901"
        worker = worker_module.OriginalWorker(model_root)
        n = len(data["f"])
        worker.prepare(data, [0] * n)
        try:
            result = worker.handle({"op": "outputs", "points": [[0.0] * n]})
        finally:
            worker.evaluator.close()
        return {"application": application, "benchmark_instance": job["instance_id"], "first_stage": "all zeros", "scenario": "all zeros", "predicted_total_cost": result["total_scores"][0]}
    sys.path.insert(0, str(ROOT / "experiment_capital_budgeting/src"))
    from capital_budgeting.problem import load_instance
    from capital_budgeting.surrogate import CapitalBudgetingSurrogate

    case = ROOT / "experiment_capital_budgeting/data/benchmarks/CB_n10_xi4_s1"
    instance = load_instance(case)
    artifact = ROOT / "experiment_capital_budgeting/artifacts/deepset/capital_v18_scaleaware_rank_20260918"
    model = CapitalBudgetingSurrogate(artifact, instance)
    prediction = model.predict([0] * instance.n_items, np.zeros((1, instance.xi_dim)))[0]
    return {"application": application, "benchmark_instance": case.name, "first_stage": "all zeros", "scenario": "all zeros", "predicted_adverse_loss": float(prediction), "predicted_revenue": -float(prediction)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("application", choices=("ks", "cb"))
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result = score(args.application)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
