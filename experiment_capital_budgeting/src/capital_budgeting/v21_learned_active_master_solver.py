from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .ccg_utils import (
    exact_rerank,
    objective_stopping_tolerance,
    objective_violation_exceeds_tolerance,
    routine_portfolio,
    scenario_key,
    solve_restricted_master,
)
from .lp_ascent import generate_lp_ascent_candidates
from .problem import CapitalBudgetingInstance, worst_case_first_stage_cost
from .surrogate import CapitalBudgetingSurrogate
from .v5_terminal_audit import terminal_exact_audit


@dataclass(frozen=True)
class LearnedActiveV21Settings:
    max_ccg_iterations: int = 100
    instance_time_limit_sec: float = 300.0
    master_time_limit_sec: float = 60.0
    master_relative_gap: float = 1e-3
    master_absolute_gap: float = 1e-6
    ccg_relative_tolerance: float = 1e-4
    ccg_absolute_tolerance: float = 1e-5
    num_restarts: int = 100
    lp_max_iterations: int = 300
    routine_exact_limit: int = 10
    cuts_per_iteration: int = 3
    terminal_exact_limit: int = 108
    violation_tolerance: float = 1e-6
    active_top_k: int = 2
    mandatory_recent: int = 2
    correction_batch_size: int = 3
    seed: int = 20260312


def _violations(
    records: list[dict[str, Any]],
    master_revenue: float,
    scenario_keys: set[tuple[float, ...]],
    settings: LearnedActiveV21Settings,
) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if objective_violation_exceeds_tolerance(
            master_revenue,
            float(record["exact_revenue"]),
            settings.ccg_relative_tolerance,
            settings.ccg_absolute_tolerance,
        )
        and scenario_key(record["xi"]) not in scenario_keys
    ]


def _rank_pool_once(
    surrogate: CapitalBudgetingSurrogate,
    x: Sequence[float],
    scenarios: Sequence[np.ndarray],
) -> tuple[list[float], int]:
    """Rank one finite scenario pool with exactly one cached x embedding."""

    count_before = surrogate.fixed_x_embedding_compute_count
    fixed_x_embedding = surrogate.prepare_fixed_x(x)
    with torch.no_grad():
        xi = torch.tensor(
            np.asarray(scenarios, dtype=float),
            dtype=torch.float32,
            device=surrogate.device,
        )
        scores = surrogate.loss_tensor_fixed_x(fixed_x_embedding, xi)
        values = [float(value) for value in scores.detach().cpu().numpy().tolist()]
    count_delta = surrogate.fixed_x_embedding_compute_count - count_before
    if count_delta != 1:
        raise AssertionError(
            "Learned active-master ranking requires exactly one fixed-x "
            f"embedding computation; observed {count_delta}"
        )
    return values, count_delta


def solve_certified_active_master(
    instance: CapitalBudgetingInstance,
    surrogate: CapitalBudgetingSurrogate,
    scenarios: Sequence[np.ndarray],
    ranking_x: Sequence[float],
    required_active_keys: set[tuple[float, ...]],
    time_limit_sec: float,
    settings: LearnedActiveV21Settings,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Solve a learned active RMP and certify it against the full finite pool.

    The returned solution obeys every scenario constraint in ``scenarios`` at
    the declared CCG audit tolerance.  A poor ranking can increase correction
    rounds, but it cannot bypass the omitted-scenario audit.
    """

    if not scenarios:
        raise ValueError("The accumulated scenario pool must be nonempty")
    if settings.active_top_k < 0 or settings.mandatory_recent < 1:
        raise ValueError("Invalid active-master selection settings")
    if settings.correction_batch_size < 1:
        raise ValueError("correction_batch_size must be positive")

    started = time.time()
    scores, fixed_x_count_delta = _rank_pool_once(
        surrogate, ranking_x, scenarios
    )
    keys = [scenario_key(xi) for xi in scenarios]
    mandatory = set(required_active_keys)
    mandatory.update(keys[-settings.mandatory_recent :])
    mandatory.add(keys[0])

    active_indices = {index for index, key in enumerate(keys) if key in mandatory}
    ranked_indices = sorted(
        range(len(scenarios)),
        key=lambda index: (-scores[index], keys[index]),
    )
    active_indices.update(ranked_indices[: settings.active_top_k])
    initial_active_size = len(active_indices)
    correction_rounds = 0
    audited_omitted_count = 0
    audit_seconds = 0.0
    solve_records: list[dict[str, Any]] = []
    master_calls = 0
    master_seconds_total = 0.0

    while True:
        remaining = time_limit_sec - (time.time() - started)
        if remaining <= 1.0:
            raise TimeoutError(
                "Instance time limit reached during active-master certification"
            )
        ordered_active = sorted(active_indices)
        active_scenarios = [scenarios[index] for index in ordered_active]
        x, master_revenue, master_seconds = solve_restricted_master(
            instance,
            active_scenarios,
            min(settings.master_time_limit_sec, remaining),
            settings.master_relative_gap,
            settings.master_absolute_gap,
        )
        master_calls += 1
        master_seconds_total += master_seconds

        omitted_indices = [
            index for index in range(len(scenarios)) if index not in active_indices
        ]
        if not omitted_indices:
            solve_records.append(
                {
                    "active_size": len(active_indices),
                    "omitted_count": 0,
                    "master_revenue": master_revenue,
                    "violations": 0,
                }
            )
            break

        audit_started = time.time()
        remaining = time_limit_sec - (time.time() - started)
        per_recourse_limit = max(
            1.0,
            min(60.0, remaining / max(1, len(omitted_indices))),
        )
        omitted_candidates = [
            (np.asarray(scenarios[index], dtype=float), scores[index])
            for index in omitted_indices
        ]
        audited = exact_rerank(
            instance,
            x,
            omitted_candidates,
            [],
            len(omitted_candidates),
            recourse_time_limit_sec=per_recourse_limit,
            candidate_source="active_master_omitted_audit",
        )
        audit_seconds += time.time() - audit_started
        audited_omitted_count += len(audited)
        violating = [
            record
            for record in audited
            if objective_violation_exceeds_tolerance(
                master_revenue,
                float(record["exact_revenue"]),
                settings.ccg_relative_tolerance,
                settings.ccg_absolute_tolerance,
            )
        ]
        solve_records.append(
            {
                "active_size": len(active_indices),
                "omitted_count": len(omitted_indices),
                "master_revenue": master_revenue,
                "violations": len(violating),
                "worst_omitted_revenue": (
                    float(audited[0]["exact_revenue"]) if audited else None
                ),
            }
        )
        if not violating:
            break

        additions = violating[: settings.correction_batch_size]
        added_count = 0
        for record in additions:
            key = scenario_key(record["xi"])
            index = keys.index(key)
            if index not in active_indices:
                active_indices.add(index)
                required_active_keys.add(key)
                added_count += 1
        if added_count == 0:
            raise RuntimeError(
                "Omitted-scenario audit found violations but added no new scenario"
            )
        correction_rounds += 1

    return x, master_revenue, {
        "pool_size": len(scenarios),
        "initial_active_size": initial_active_size,
        "final_active_size": len(active_indices),
        "correction_rounds": correction_rounds,
        "audited_omitted_count": audited_omitted_count,
        "audit_seconds": audit_seconds,
        "master_calls": master_calls,
        "master_seconds": master_seconds_total,
        "fixed_x_embedding_compute_count_delta": fixed_x_count_delta,
        "finite_pool_certified": True,
        "solver_tolerance_equivalent_to_full_pool": True,
        "solve_records": solve_records,
    }


def solve_v21_learned_active_master(
    instance: CapitalBudgetingInstance,
    surrogate: CapitalBudgetingSurrogate,
    settings: LearnedActiveV21Settings = LearnedActiveV21Settings(),
) -> dict[str, Any]:
    """Certified learned active master plus the V20 adversarial procedure."""

    started = time.time()
    scenarios = [np.zeros(instance.xi_dim, dtype=float)]
    scenario_keys = {scenario_key(scenarios[0])}
    required_active_keys = {scenario_key(scenarios[0])}
    ranking_x = np.zeros(instance.n_items, dtype=float)
    iterations: list[dict[str, Any]] = []
    broad_audited_x: set[tuple[float, ...]] = set()
    last_state: dict[str, Any] | None = None
    stop_reason = "iteration_limit"
    master_calls = 0
    master_seconds_total = 0.0
    master_audit_seconds_total = 0.0

    def append_timed(record: dict[str, Any]) -> None:
        """Attach a monotone wall-clock checkpoint without changing decisions."""
        record["elapsed_seconds"] = time.time() - started
        iterations.append(record)

    for iteration in range(1, settings.max_ccg_iterations + 1):
        remaining = settings.instance_time_limit_sec - (time.time() - started)
        if remaining <= 1.0:
            stop_reason = "instance_time_limit_last_evaluated_iterate"
            break
        try:
            x, master_revenue, master_info = solve_certified_active_master(
                instance,
                surrogate,
                scenarios,
                ranking_x,
                required_active_keys,
                remaining,
                settings,
            )
        except (RuntimeError, TimeoutError) as exc:
            if last_state is None:
                raise
            iterations.append(
                {
                    "iteration": iteration,
                    "action": "master_failed_reuse_last_evaluated_iterate",
                    "error": str(exc),
                    "scenario_count": len(scenarios),
                    "elapsed_seconds": time.time() - started,
                }
            )
            stop_reason = "active_master_failed_last_evaluated_iterate"
            break
        ranking_x = x.copy()
        master_calls += int(master_info["master_calls"])
        master_seconds_total += float(master_info["master_seconds"])
        master_audit_seconds_total += float(master_info["audit_seconds"])
        worst_cost, feasibility_xi = worst_case_first_stage_cost(instance, x)
        record: dict[str, Any] = {
            "iteration": iteration,
            "master_revenue": master_revenue,
            "master_seconds": master_info["master_seconds"],
            "master_active_set": master_info,
            "first_stage_decision": x.tolist(),
            "worst_first_stage_cost": worst_cost,
            "scenario_count": len(scenarios),
        }
        if worst_cost > instance.budget + settings.violation_tolerance:
            key = scenario_key(feasibility_xi)
            if key in scenario_keys:
                raise RuntimeError(
                    "Certified active master violates robust budget at an "
                    "already enforced scenario"
                )
            scenarios.append(np.asarray(feasibility_xi, dtype=float))
            scenario_keys.add(key)
            required_active_keys.add(key)
            record.update(action="add_exact_feasibility_scenario", cuts_added=1)
            append_timed(record)
            continue

        candidates = generate_lp_ascent_candidates(
            surrogate,
            x,
            num_restarts=settings.num_restarts,
            max_iterations=settings.lp_max_iterations,
            seed=settings.seed + iteration * 1009,
        )
        last_state = {
            "x": x.copy(),
            "master_revenue": master_revenue,
            "master_seconds": master_info["master_seconds"],
            "worst_cost": worst_cost,
            "feasibility_xi": np.asarray(feasibility_xi, dtype=float).copy(),
            "candidates": candidates,
            "scenario_count": len(scenarios),
        }
        routine = exact_rerank(
            instance,
            x,
            routine_portfolio(candidates),
            scenarios[-2:],
            settings.routine_exact_limit,
            recourse_time_limit_sec=60.0,
        )
        routine_worst = float(routine[0]["exact_revenue"])
        record.update(
            routine_worst_revenue=routine_worst,
            candidate_objective_gap=max(0.0, master_revenue - routine_worst),
            objective_stopping_tolerance=objective_stopping_tolerance(
                master_revenue,
                settings.ccg_relative_tolerance,
                settings.ccg_absolute_tolerance,
            ),
        )
        violating = _violations(routine, master_revenue, scenario_keys, settings)
        if violating:
            added = violating[: settings.cuts_per_iteration]
            for candidate in added:
                xi = np.asarray(candidate["xi"], dtype=float)
                scenarios.append(xi)
                key = scenario_key(xi)
                scenario_keys.add(key)
                required_active_keys.add(key)
            record.update(action="add_objective_scenarios", cuts_added=len(added))
            append_timed(record)
            continue

        x_key = tuple(np.rint(np.asarray(x, dtype=float)).tolist())
        if x_key not in broad_audited_x:
            broad_audited_x.add(x_key)
            broad = exact_rerank(
                instance,
                x,
                candidates,
                scenarios[-8:],
                settings.terminal_exact_limit,
                recourse_time_limit_sec=60.0,
            )
            rescue = next(
                iter(_violations(broad, master_revenue, scenario_keys, settings)),
                None,
            )
            if rescue is not None:
                xi = np.asarray(rescue["xi"], dtype=float)
                scenarios.append(xi)
                key = scenario_key(xi)
                scenario_keys.add(key)
                required_active_keys.add(key)
                record.update(
                    action="add_broad_rescue_scenario",
                    rescue_worst_revenue=rescue["exact_revenue"],
                    cuts_added=1,
                )
                append_timed(record)
                continue

        record["action"] = "no_actionable_candidate"
        append_timed(record)
        stop_reason = "no_actionable_candidate"
        break

    if last_state is None:
        raise TimeoutError("No evaluated robustly feasible certified-master iterate")
    audit = terminal_exact_audit(
        instance,
        last_state["x"],
        last_state["candidates"],
        scenarios[-8:],
        exact_eval_limit=settings.terminal_exact_limit,
    )
    return {
        "result_schema_version": 1,
        "algorithm": "capital_budgeting_v21_learned_active_exact_master_fixedx_ranking_lp_ascent",
        "stop_reason": stop_reason,
        "terminal_state_source": (
            "converged_iteration_reuse"
            if stop_reason == "no_actionable_candidate"
            else "last_evaluated_iterate"
        ),
        "runtime_seconds": time.time() - started,
        "settings": asdict(settings),
        "first_stage_decision": last_state["x"].tolist(),
        "terminal_master_revenue": last_state["master_revenue"],
        "terminal_master_seconds": last_state["master_seconds"],
        "terminal_worst_first_stage_cost": last_state["worst_cost"],
        "terminal_feasibility_scenario": last_state["feasibility_xi"].tolist(),
        "terminal_scenario_count_at_evaluation": last_state["scenario_count"],
        "scenario_count": len(scenarios),
        "master_scenarios": [
            np.asarray(xi, dtype=float).tolist() for xi in scenarios
        ],
        "iterations": iterations,
        "exact_master_calls": master_calls,
        "exact_master_seconds": master_seconds_total,
        "exact_master_omitted_audit_seconds": master_audit_seconds_total,
        "terminal_audit": audit,
        "recommended_revenue_field": (
            "terminal_audit.selected_candidate_total_revenue"
        ),
        "strict_fixed_x_embedding": True,
        "finite_accumulated_pool_master_certified": True,
        "adversarial_oracle_certified": False,
        "certified_optimality_gap": None,
    }
