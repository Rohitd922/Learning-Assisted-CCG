from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capital_budgeting import (  # noqa: E402
    sample_instance,
    solve_fixed_x_recourse,
    worst_case_first_stage_cost,
)


def sample_robustly_feasible_x(instance, rng: np.random.Generator) -> np.ndarray:
    for _ in range(10_000):
        p_zero = rng.uniform(0.0, 1.0)
        x = rng.choice([0.0, 1.0], size=instance.n_items, p=[p_zero, 1.0 - p_zero])
        worst_cost, _ = worst_case_first_stage_cost(instance, x)
        if worst_cost <= instance.budget + 1e-9:
            return x
    raise RuntimeError("Unable to sample a robustly feasible x")


def shared_scenario_pool(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    corners = np.asarray(
        [[-1.0 if mask & (1 << j) == 0 else 1.0 for j in range(dim)] for mask in range(1 << dim)],
        dtype=float,
    )
    if count <= len(corners):
        return corners[:count]
    random_points = rng.uniform(-1.0, 1.0, size=(count - len(corners), dim))
    return np.vstack((corners, random_points))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def generate_size(
    size: int,
    n_instances: int,
    x_per_instance: int,
    xi_per_x: int,
    seed: int,
    output: Path,
    recourse_time_limit: float,
) -> dict:
    rng = np.random.default_rng(seed + size * 100_003)
    sample_count = n_instances * x_per_instance * xi_per_x
    x_data = np.empty((sample_count, size), dtype=np.float32)
    xi_data = np.empty((sample_count, 4), dtype=np.float32)
    loss = np.full(sample_count, np.nan, dtype=np.float64)
    total_revenue = np.full(sample_count, np.nan, dtype=np.float64)
    first_stage_cost = np.empty(sample_count, dtype=np.float64)
    feasible = np.zeros(sample_count, dtype=np.bool_)
    instance_index = np.empty(sample_count, dtype=np.int32)
    scenario_index = np.empty(sample_count, dtype=np.int32)
    c_bar = np.empty((n_instances, size), dtype=np.float64)
    r_bar = np.empty((n_instances, size), dtype=np.float64)
    phi = np.empty((n_instances, size, 4), dtype=np.float64)
    psi = np.empty((n_instances, size, 4), dtype=np.float64)
    budget = np.empty(n_instances, dtype=np.float64)
    instance_seed = np.empty(n_instances, dtype=np.int64)

    row = 0
    status_counts: dict[str, int] = {}
    for inst_id in range(n_instances):
        synthetic_seed = seed + size * 1_000_003 + inst_id
        instance = sample_instance(size, synthetic_seed)
        c_bar[inst_id] = instance.c_bar
        r_bar[inst_id] = instance.r_bar
        phi[inst_id] = instance.phi
        psi[inst_id] = instance.psi
        budget[inst_id] = instance.budget
        instance_seed[inst_id] = synthetic_seed
        xi_pool = shared_scenario_pool(rng, xi_per_x, instance.xi_dim)

        for _ in range(x_per_instance):
            x = sample_robustly_feasible_x(instance, rng)
            for scenario_id, xi in enumerate(xi_pool):
                result = solve_fixed_x_recourse(
                    instance,
                    x,
                    xi,
                    time_limit_sec=recourse_time_limit,
                )
                status_counts[result.status] = status_counts.get(result.status, 0) + 1
                x_data[row] = x
                xi_data[row] = xi
                first_stage_cost[row] = float(instance.costs(xi) @ x)
                instance_index[row] = inst_id
                scenario_index[row] = scenario_id
                if result.status == "optimal":
                    feasible[row] = True
                    loss[row] = result.loss
                    total_revenue[row] = result.total_revenue
                elif result.status != "first_stage_infeasible":
                    raise RuntimeError(
                        f"Non-exact recourse solve for size={size}, instance={inst_id}, row={row}: {result.status}"
                    )
                row += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=x_data,
        xi=xi_data,
        loss=loss,
        total_revenue=total_revenue,
        first_stage_cost=first_stage_cost,
        feasible=feasible,
        instance_index=instance_index,
        scenario_index=scenario_index,
        c_bar=c_bar,
        r_bar=r_bar,
        phi=phi,
        psi=psi,
        budget=budget,
        instance_seed=instance_seed,
        k=np.asarray([0.8], dtype=np.float64),
    )
    return {
        "size": size,
        "file": output.name,
        "sha256": digest(output),
        "synthetic_instance_count": n_instances,
        "sample_count": sample_count,
        "feasible_objective_labels": int(feasible.sum()),
        "infeasible_pairs": int((~feasible).sum()),
        "status_counts": status_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate exact capital-budgeting DeepSet labels.")
    parser.add_argument("--sizes", default="10,20,30,40,50")
    parser.add_argument("--instances", type=int, default=500)
    parser.add_argument("--x-per-instance", type=int, default=10)
    parser.add_argument("--xi-per-x", type=int, default=50)
    parser.add_argument("--seed", type=int, default=73001)
    parser.add_argument("--recourse-time-limit", type=float, default=60.0)
    parser.add_argument("--tag", default="paper_distribution_exact_total_objective")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "training")
    args = parser.parse_args()
    if min(args.instances, args.x_per_instance, args.xi_per_x) <= 0:
        raise ValueError("Sampling counts must be positive")

    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = args.output_root / f"run_{timestamp}_tag_{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    summaries = []
    for size in sizes:
        output = run_dir / f"size_{size}.npz"
        summary = generate_size(
            size,
            args.instances,
            args.x_per_instance,
            args.xi_per_x,
            args.seed,
            output,
            args.recourse_time_limit,
        )
        summaries.append(summary)
        print(
            f"[OK] size={size} samples={summary['sample_count']} "
            f"feasible={summary['feasible_objective_labels']}"
        )

    manifest = {
        "schema_version": 2,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "generator": "paper-consistent independent synthetic instances",
        "evaluation_seed_overlap": False,
        "sizes": sizes,
        "seed": args.seed,
        "instances_per_size": args.instances,
        "total_synthetic_instances": args.instances * len(sizes),
        "first_stage_samples_per_instance": args.x_per_instance,
        "uncertainty_samples_per_first_stage": args.xi_per_x,
        "uncertainty_set": {"type": "box", "dimension": 4, "lower": -1.0, "upper": 1.0},
        "prediction_target": "negative_total_revenue",
        "scenario_sampling": "shared_pool_per_instance_with_box_corners",
        "first_stage_sampling": "robustly_feasible",
        "feasibility_target": "first_stage_uncertain_cost",
        "exact_binary_recourse_required": True,
        "files": summaries,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Indexed training-data run: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





