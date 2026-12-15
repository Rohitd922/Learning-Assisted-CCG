#!/usr/bin/env python3
"""Exact-MIP counterfactual for the CNAS model-width scaling study.

For each width and set size, this script embeds the function-preserving widened
copy of the deployed ReLU uncertainty branch and value head with gurobi-ml.
The first-stage embedding is fixed, as it is in Neur2RO's adversarial model.
This isolates representation/solve scaling; it is not a Neur2RO benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import gurobipy as gp
import numpy as np
import torch
from gurobi_ml import add_predictor_constr

from model_scaling_ablation import (
    BASE,
    OUT,
    SCALES,
    SIZES,
    load_function_preserving_model,
    scaled_dims,
)


MIP_OUT = OUT / "mip_embedding"


def build_and_solve(size: int, scale: float, time_limit: float) -> dict[str, Any]:
    dims = {name: scaled_dims(values, scale) for name, values in BASE.items()}
    network = load_function_preserving_model(scale)

    build_start = time.perf_counter()
    model = gp.Model(f"relu_scale_n{size}_w{scale}")
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = 20261003
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = 1.0e-4

    # Only the first column is uncertain.  The remaining item features are
    # fixed constants, matching the fixed-instance adversarial setting.
    rng = np.random.default_rng(20261003 + size)
    fixed_features = rng.normal(size=(size, 8)).astype(np.float32)
    lower = fixed_features.copy()
    upper = fixed_features.copy()
    lower[:, 0] = 0.0
    upper[:, 0] = 1.0
    xi = model.addMVar((size, 8), lb=lower, ub=upper, name="xi_features")
    model.addConstr(xi[:, 0].sum() <= max(1.0, 0.1 * size), name="budget")

    phi_out = model.addMVar((size, dims["phi_xi"][-1]), lb=-gp.GRB.INFINITY, name="phi_out")
    add_predictor_constr(model, network.scenario_embed.phi, xi, phi_out)
    aggregate = model.addMVar(dims["phi_xi"][-1], lb=-gp.GRB.INFINITY, name="aggregate")
    model.addConstr(aggregate == phi_out.sum(axis=0), name="sum_aggregate")
    xi_embedding = model.addMVar(dims["rho_xi"][-1], lb=-gp.GRB.INFINITY, name="xi_embedding")
    add_predictor_constr(model, network.scenario_embed.rho, aggregate, xi_embedding)

    x_dim = dims["rho_x"][-1]
    head_input = model.addMVar(x_dim + dims["rho_xi"][-1], lb=-gp.GRB.INFINITY, name="head_input")
    fixed_x = rng.normal(size=x_dim).astype(np.float32)
    model.addConstr(head_input[:x_dim] == fixed_x, name="fixed_x_embedding")
    model.addConstr(head_input[x_dim:] == xi_embedding, name="join_xi_embedding")
    output = model.addMVar(1, lb=-gp.GRB.INFINITY, name="prediction")
    add_predictor_constr(model, network.value_net, head_input, output)
    model.setObjective(output[0], gp.GRB.MAXIMIZE)

    model.update()
    build_seconds = time.perf_counter() - build_start
    counts = {
        "variables": model.NumVars,
        "binary_variables": model.NumBinVars,
        "linear_constraints": model.NumConstrs,
        "general_constraints": model.NumGenConstrs,
    }
    solve_start = time.perf_counter()
    model.optimize()
    solve_seconds = time.perf_counter() - solve_start
    status_name = {
        gp.GRB.OPTIMAL: "OPTIMAL",
        gp.GRB.TIME_LIMIT: "TIME_LIMIT",
        gp.GRB.INFEASIBLE: "INFEASIBLE",
        gp.GRB.INF_OR_UNBD: "INF_OR_UNBD",
        gp.GRB.INTERRUPTED: "INTERRUPTED",
    }.get(model.Status, f"STATUS_{model.Status}")
    objective_bound = (
        model.ObjBound if model.Status not in (gp.GRB.INFEASIBLE,) else None
    )
    if objective_bound is not None and not math.isfinite(objective_bound):
        objective_bound = None
    return {
        "size": size,
        "width_scale": scale,
        **counts,
        "build_seconds": build_seconds,
        "solve_seconds": solve_seconds,
        "status": status_name,
        "solution_count": model.SolCount,
        "node_count": model.NodeCount,
        "objective": model.ObjVal if model.SolCount else None,
        "objective_bound": objective_bound,
        "mip_gap": model.MIPGap if model.SolCount else None,
        "time_limit_seconds": time_limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=10.0)
    args = parser.parse_args()
    if args.time_limit <= 0:
        raise ValueError("--time-limit must be positive")
    torch.set_num_threads(1)
    rows = [
        build_and_solve(size, scale, args.time_limit)
        for size in SIZES
        for scale in SCALES
    ]
    MIP_OUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (MIP_OUT / "per_case.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "schema": "cnas_same_network_mip_embedding_scaling_v1",
        "claim_scope": (
            "Same-function exact-MIP counterfactual using gurobi-ml. The "
            "deployed checkpoint is widened by neuron replication. This is "
            "not a Neur2RO rerun."
        ),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "gurobi": ".".join(map(str, gp.gurobi.version())),
            "threads": 1,
        },
        "settings": {
            "sizes": list(SIZES),
            "width_scales": list(SCALES),
            "time_limit_seconds": args.time_limit,
            "uncertainty": "0 <= xi_i <= 1; sum(xi) <= max(1, 0.1 n)",
            "fixed_x_embedding": True,
        },
        "rows": rows,
    }
    (MIP_OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Same-network exact-MIP embedding counterfactual",
        "",
        result["claim_scope"],
        "",
        "| Size | Width | Vars | General constraints | Solve | Status | Gap |",
        "|---:|---:|---:|---:|---:|:---|---:|",
    ]
    for row in rows:
        gap = "--" if row["mip_gap"] is None else f"{100 * row['mip_gap']:.2f}%"
        lines.append(
            f"| {row['size']} | {row['width_scale']:.1f}x | {row['variables']:,} "
            f"| {row['general_constraints']:,} | {row['solve_seconds']:.3f} s "
            f"| {row['status']} | {gap} |"
        )
    (MIP_OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
