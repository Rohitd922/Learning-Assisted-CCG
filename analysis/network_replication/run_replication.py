"""Run an original width microbenchmark into a fresh runs/ directory.

The copied historical scripts remain byte-identical. This entrypoint changes
only their checkpoint/output locations and selects the recorded five-second
MIP allowance. Importing this file performs no numerical work.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CHECKPOINT = ROOT / (
    "experiment_knapsack/artifacts/second_stage_deepset/"
    "deepset_v15p1_solver_ready/knapsack_v15p1_scaleaware_rank_20260901/"
    "size_80/best_model.pth"
)
EXPECTED_CHECKPOINT = "1c87f5edba20d8c7d5e057cb6cb2103644cdc6ddf7e89ec91b07f23845629af1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("query", "mip"))
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh destination inside this checkout's runs/ directory")
    parser.add_argument("--starts", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--steps-per-repetition", type=int, default=80)
    parser.add_argument("--time-limit", type=float, default=5.0,
                        help="MIP seconds per size/width pair; recorded experiment used 5")
    args = parser.parse_args()
    output = (args.output if args.output.is_absolute() else ROOT / args.output).resolve()
    runs = (ROOT / "runs").resolve()
    if (not runs.is_relative_to(ROOT) or not output.is_relative_to(ROOT)
            or output == runs or not output.is_relative_to(runs) or output.exists()):
        parser.error("Choose a fresh subdirectory of runs/; existing outputs are preserved")
    if min(args.starts, args.repetitions, args.steps_per_repetition) < 1 or args.time_limit <= 0:
        parser.error("Benchmark counts and time limit must be positive")
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != EXPECTED_CHECKPOINT:
        raise ValueError("Retained checkpoint differs from the original width experiment")
    provenance = json.loads((HERE / "PROVENANCE.json").read_text(encoding="utf-8"))
    for record in provenance["files"]:
        path = ROOT / record["included_relative_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Historical width source/evidence changed: " + str(path))
    # Numerical packages and the optimizer are imported only after validation.
    sys.path.insert(0, str(HERE))
    query = importlib.import_module("model_scaling_ablation")
    query.CHECKPOINT, query.OUT = CHECKPOINT, output
    output.mkdir(parents=True, exist_ok=False)
    (output / "RUN_CONFIGURATION.json").write_text(json.dumps({
        "mode": args.mode, "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "starts": args.starts, "repetitions": args.repetitions,
        "steps_per_repetition": args.steps_per_repetition,
        "mip_time_limit_seconds_per_pair": args.time_limit,
        "source_provenance": "analysis/network_replication/PROVENANCE.json",
        "scope": "Fresh width microbenchmark; no training or benchmark master campaign",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.mode == "query":
        sys.argv = [str(HERE / "model_scaling_ablation.py"),
                    "--starts", str(args.starts), "--repetitions", str(args.repetitions),
                    "--steps-per-repetition", str(args.steps_per_repetition)]
        query.main()
    else:
        mip = importlib.import_module("mip_embedding_scaling_ablation")
        mip.MIP_OUT = output
        sys.argv = [str(HERE / "mip_embedding_scaling_ablation.py"),
                    "--time-limit", str(args.time_limit)]
        mip.main()


if __name__ == "__main__":
    main()
