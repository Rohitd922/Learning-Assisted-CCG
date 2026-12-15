#!/usr/bin/env python3
"""Controlled computational scaling study for CNAS-style neural separation.

The deployed ranking checkpoint is widened by exact neuron replication:
incoming weights and biases are copied and outgoing weights are divided among
the replicas.  The resulting 1x, 2x, and 4x networks implement the same
function up to floating-point tolerance.  This isolates computational scaling
while holding predictive quality fixed by construction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
OUT = HERE / "generated_data/model_scaling"
CHECKPOINT = (
    HERE.parent
    / "experiment_knapsack/artifacts/second_stage_deepset"
    / "deepset_v15p1_solver_ready/knapsack_v15p1_scaleaware_rank_20260901"
    / "size_80/best_model.pth"
)
BASE = {
    "phi_x": [48, 24],
    "rho_x": [64, 16],
    "phi_xi": [48, 24],
    "rho_xi": [64, 16],
    "value": [16],
}
SCALES = (1.0, 2.0, 4.0)
SIZES = (20, 50, 80)
STARTS = 100
REPETITIONS = 9
STEPS_PER_REPETITION = 80
WARMUP_STEPS = 12


def scaled_dims(values: list[int], scale: float) -> list[int]:
    return [max(1, int(round(value * scale))) for value in values]


def mlp(
    input_dim: int,
    widths: list[int],
    *,
    relu_last: bool = True,
    output_dim: int | None = None,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = input_dim
    for index, width in enumerate(widths):
        layers.append(nn.Linear(current, width))
        if index < len(widths) - 1 or relu_last:
            layers.append(nn.ReLU())
        current = width
    if output_dim is not None:
        layers.append(nn.Linear(current, output_dim))
    return nn.Sequential(*layers)


class SetEmbedder(nn.Module):
    def __init__(self, input_dim: int, phi: list[int], rho: list[int]) -> None:
        super().__init__()
        self.phi = mlp(input_dim, phi)
        self.rho = mlp(phi[-1], rho)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = self.phi(values) * mask.unsqueeze(-1)
        return self.rho(embedded.sum(dim=1))


class ScaledDeepSet(nn.Module):
    def __init__(self, dims: dict[str, list[int]]) -> None:
        super().__init__()
        self.first_embed = SetEmbedder(8, dims["phi_x"], dims["rho_x"])
        self.scenario_embed = SetEmbedder(8, dims["phi_xi"], dims["rho_xi"])
        self.value_net = mlp(
            dims["rho_x"][-1] + dims["rho_xi"][-1],
            dims["value"],
            output_dim=1,
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        xi: torch.Tensor,
        x_mask: torch.Tensor,
        xi_mask: torch.Tensor,
    ) -> torch.Tensor:
        x_embedding = self.first_embed(x, x_mask)
        xi_embedding = self.scenario_embed(xi, xi_mask)
        if x_embedding.shape[0] == 1 and xi_embedding.shape[0] != 1:
            x_embedding = x_embedding.expand(xi_embedding.shape[0], -1)
        return self.value_net(torch.cat((x_embedding, xi_embedding), dim=-1))


def load_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location="cpu")
    if not isinstance(raw, dict) or not raw:
        raise TypeError(f"Checkpoint is not a nonempty state dictionary: {path}")
    return {str(key): value.detach().cpu() for key, value in raw.items()}


def widen_sequential(
    source: nn.Sequential,
    target: nn.Sequential,
    factor: int,
    *,
    final_output_fixed: bool,
    initial_input_widened: bool,
) -> None:
    source_linear = [module for module in source if isinstance(module, nn.Linear)]
    target_linear = [module for module in target if isinstance(module, nn.Linear)]
    if len(source_linear) != len(target_linear):
        raise RuntimeError("Source and target networks have different depths")
    with torch.no_grad():
        for index, (old, new) in enumerate(zip(source_linear, target_linear, strict=True)):
            input_factor = (
                factor if index > 0 or initial_input_widened else 1
            )
            output_factor = (
                1
                if final_output_fixed and index == len(source_linear) - 1
                else factor
            )
            weight = old.weight.repeat_interleave(output_factor, dim=0)
            weight = weight.repeat_interleave(input_factor, dim=1) / input_factor
            bias = old.bias.repeat_interleave(output_factor)
            if weight.shape != new.weight.shape or bias.shape != new.bias.shape:
                raise RuntimeError(
                    f"Invalid widened layer shape: {weight.shape}/{bias.shape} "
                    f"!= {new.weight.shape}/{new.bias.shape}"
                )
            new.weight.copy_(weight)
            new.bias.copy_(bias)


def load_function_preserving_model(scale: float) -> ScaledDeepSet:
    factor = int(scale)
    if float(factor) != float(scale) or factor < 1:
        raise ValueError("Function-preserving widening requires a positive integer scale")
    base = ScaledDeepSet(BASE)
    base.load_state_dict(load_state(CHECKPOINT), strict=True)
    base.eval()
    if factor == 1:
        return base
    dims = {name: scaled_dims(values, scale) for name, values in BASE.items()}
    widened = ScaledDeepSet(dims)
    widen_sequential(
        base.first_embed.phi, widened.first_embed.phi, factor,
        final_output_fixed=False, initial_input_widened=False,
    )
    widen_sequential(
        base.first_embed.rho, widened.first_embed.rho, factor,
        final_output_fixed=False, initial_input_widened=True,
    )
    widen_sequential(
        base.scenario_embed.phi, widened.scenario_embed.phi, factor,
        final_output_fixed=False, initial_input_widened=False,
    )
    widen_sequential(
        base.scenario_embed.rho, widened.scenario_embed.rho, factor,
        final_output_fixed=False, initial_input_widened=True,
    )
    widen_sequential(
        base.value_net, widened.value_net, factor,
        final_output_fixed=True, initial_input_widened=True,
    )
    return widened.eval()


def synchronize() -> None:
    # CPU is the frozen deployment target.  Keep this helper explicit in case
    # the script is extended to a CUDA diagnostic later.
    return None


def median_elapsed_ms(function, calls: int) -> float:
    start = time.perf_counter_ns()
    for _ in range(calls):
        function()
    synchronize()
    return (time.perf_counter_ns() - start) / 1.0e6 / calls


def benchmark_case(
    size: int,
    scale: float,
    *,
    starts: int,
    repetitions: int,
    steps_per_repetition: int,
) -> dict[str, Any]:
    dims = {name: scaled_dims(values, scale) for name, values in BASE.items()}
    torch.manual_seed(20261003 + size + int(scale * 10))
    model = load_function_preserving_model(scale)
    base_model = load_function_preserving_model(1.0)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    x = torch.randn(1, size, 8)
    x_mask = torch.ones(1, size)
    xi_template = torch.randn(starts, size, 8)
    xi_mask = torch.ones(starts, size)

    with torch.inference_mode():
        fixed_x = model.first_embed(x, x_mask).detach()
        model_output = model(x, xi_template, x_mask, xi_mask)
        base_output = base_model(x, xi_template, x_mask, xi_mask)
        parity_max_abs = float(torch.max(torch.abs(model_output - base_output)).item())
    if parity_max_abs > 2.0e-5:
        raise RuntimeError(
            f"Function-preserving widening parity failed: n={size}, "
            f"scale={scale}, max_abs={parity_max_abs}"
        )

    def query() -> None:
        xi = xi_template.detach().clone().requires_grad_(True)
        xi_embedding = model.scenario_embed(xi, xi_mask)
        fixed = fixed_x.expand(xi_embedding.shape[0], -1)
        outputs = model.value_net(torch.cat((fixed, xi_embedding), dim=-1)).reshape(-1)
        torch.autograd.grad(outputs.sum(), xi, retain_graph=False, create_graph=False)

    def fixed_x_query() -> None:
        with torch.inference_mode():
            model.first_embed(x, x_mask)

    for _ in range(WARMUP_STEPS):
        query()
    query_ms = [
        median_elapsed_ms(query, steps_per_repetition)
        for _ in range(repetitions)
    ]
    x_ms = [
        median_elapsed_ms(fixed_x_query, steps_per_repetition)
        for _ in range(repetitions)
    ]

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    uncertainty_relu_count = (
        size * sum(dims["phi_xi"])
        + sum(dims["rho_xi"])
        + sum(dims["value"])
    )
    full_relu_count = (
        size * (sum(dims["phi_x"]) + sum(dims["phi_xi"]))
        + sum(dims["rho_x"])
        + sum(dims["rho_xi"])
        + sum(dims["value"])
    )
    return {
        "size": size,
        "width_scale": scale,
        "starts": starts,
        "parameter_count": parameter_count,
        "dims": dims,
        "cached_query_median_ms": statistics.median(query_ms),
        "cached_query_min_ms": min(query_ms),
        "cached_query_max_ms": max(query_ms),
        "one_time_x_embedding_median_ms": statistics.median(x_ms),
        "fixedx_mip_relu_upper_bound": uncertainty_relu_count,
        "full_network_relu_count": full_relu_count,
        "function_parity_max_abs": parity_max_abs,
        "relu_mip_interpretation": (
            "Each variable-input ReLU needs an exact piecewise-linear "
            "representation; this is an activation count and upper bound on "
            "binary activation indicators, not a solver-time measurement."
        ),
    }


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--steps-per-repetition", type=int, default=STEPS_PER_REPETITION)
    args = parser.parse_args()
    if min(args.starts, args.repetitions, args.steps_per_repetition) < 1:
        raise ValueError("All benchmark counts must be positive")

    # Single-thread execution avoids hidden changes in the BLAS thread pool and
    # makes the scaling curve reproducible on the paper machine.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(20261003)
    np.random.seed(20261003)

    rows = [
        benchmark_case(
            size,
            scale,
            starts=args.starts,
            repetitions=args.repetitions,
            steps_per_repetition=args.steps_per_repetition,
        )
        for size in SIZES
        for scale in SCALES
    ]
    by_size: dict[str, Any] = {}
    for size in SIZES:
        subset = [row for row in rows if row["size"] == size]
        base = next(row for row in subset if row["width_scale"] == 1.0)
        by_size[str(size)] = []
        for row in subset:
            record = dict(row)
            record["query_time_vs_base"] = (
                row["cached_query_median_ms"] / base["cached_query_median_ms"]
            )
            record["parameter_count_vs_base"] = row["parameter_count"] / base["parameter_count"]
            record["mip_relu_count_vs_base"] = (
                row["fixedx_mip_relu_upper_bound"]
                / base["fixedx_mip_relu_upper_bound"]
            )
            by_size[str(size)].append(record)

    scale_summary: dict[str, Any] = {}
    for scale in SCALES:
        selected = [
            row
            for values in by_size.values()
            for row in values
            if row["width_scale"] == scale
        ]
        scale_summary[str(scale)] = {
            "query_time_vs_base_geomean": geometric_mean(
                [row["query_time_vs_base"] for row in selected]
            ),
            "parameter_count_vs_base_geomean": geometric_mean(
                [row["parameter_count_vs_base"] for row in selected]
            ),
            "mip_relu_count_vs_base_geomean": geometric_mean(
                [row["mip_relu_count_vs_base"] for row in selected]
            ),
        }

    output = {
        "schema": "cnas_model_scaling_microbenchmark_v1",
        "claim_scope": (
            "Computational mechanism with predictive function held fixed by "
            "exact neuron replication. It is not an end-to-end solver rerun."
        ),
        "method": (
            "CPU, one thread, cached fixed-x embedding, batched forward/backward "
            "through 100 uncertainty starts."
        ),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "cuda_used": False,
            "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        },
        "settings": {
            "sizes": list(SIZES),
            "width_scales": list(SCALES),
            "starts": args.starts,
            "repetitions": args.repetitions,
            "steps_per_repetition": args.steps_per_repetition,
            "warmup_steps": WARMUP_STEPS,
        },
        "by_size": by_size,
        "scale_summary": scale_summary,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    flat = [row for values in by_size.values() for row in values]
    csv_fields = [
        "size",
        "width_scale",
        "starts",
        "parameter_count",
        "cached_query_median_ms",
        "cached_query_min_ms",
        "cached_query_max_ms",
        "one_time_x_embedding_median_ms",
        "fixedx_mip_relu_upper_bound",
        "full_network_relu_count",
        "function_parity_max_abs",
        "query_time_vs_base",
        "parameter_count_vs_base",
        "mip_relu_count_vs_base",
    ]
    with (OUT / "per_case.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({name: row[name] for name in csv_fields} for row in flat)

    lines = [
        "# Model-size scaling microbenchmark",
        "",
        output["claim_scope"],
        "",
        "| Size | Width | Parameters | Cached 100-start forward/backward | vs. base | Fixed-x MIP ReLUs | vs. base |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in flat:
        lines.append(
            f"| {row['size']} | {row['width_scale']:.1f}x | {row['parameter_count']:,} "
            f"| {row['cached_query_median_ms']:.3f} ms | {row['query_time_vs_base']:.2f}x "
            f"| {row['fixedx_mip_relu_upper_bound']:,} | {row['mip_relu_count_vs_base']:.2f}x |"
        )
    lines.extend(
        [
            "",
            "All widths implement the same deployed ranking function by neuron replication; maximum forward-pass differences are reported in per_case.csv. The ReLU column counts variable-input activations in the uncertainty branch and value head. It is a same-function exact-MIP representation-size proxy, not a measured Neur2RO runtime, and not every activation necessarily remains unfixed after bound propagation or presolve.",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(scale_summary, indent=2))


if __name__ == "__main__":
    main()
