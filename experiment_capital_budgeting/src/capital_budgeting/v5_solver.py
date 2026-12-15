from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .lp_ascent import generate_lp_ascent_candidates
from .problem import CapitalBudgetingInstance, worst_case_first_stage_cost
from .surrogate import CapitalBudgetingSurrogate
from .v5_terminal_audit import terminal_exact_audit
from .ccg_utils import (
    exact_rerank,
    objective_violation_exceeds_tolerance,
    routine_portfolio,
    scenario_key,
    solve_restricted_master,
)


@dataclass(frozen=True)
class V5Settings:
    max_ccg_iterations: int = 100
    instance_time_limit_sec: float = 1800.0
    master_time_limit_sec: float = 600.0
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
    seed: int = 20260312


def solve_v5_exact_master(
    instance: CapitalBudgetingInstance,
    surrogate: CapitalBudgetingSurrogate,
    settings: V5Settings = V5Settings(),
) -> dict[str, Any]:
    started = time.time()
    scenarios = [np.zeros(instance.xi_dim, dtype=float)]
    scenario_keys = {scenario_key(scenarios[0])}
    iterations, rescue_used = [], False
    last_robust_feasible_state: dict[str, Any] | None = None
    stop_reason = "iteration_limit"

    for iteration in range(1, settings.max_ccg_iterations + 1):
        elapsed = time.time() - started
        if elapsed >= settings.instance_time_limit_sec:
            stop_reason = "instance_time_limit"
            break

        x, master_revenue, master_seconds = solve_restricted_master(
            instance,
            scenarios,
            min(settings.master_time_limit_sec, settings.instance_time_limit_sec - elapsed),
            settings.master_relative_gap,
            settings.master_absolute_gap,
        )
        worst_cost, feasibility_xi = worst_case_first_stage_cost(instance, x)
        record = {
            "iteration": iteration,
            "master_revenue": master_revenue,
            "master_seconds": master_seconds,
            "first_stage_decision": x.tolist(),
            "worst_first_stage_cost": worst_cost,
            "scenario_count": len(scenarios),
        }

        if worst_cost > instance.budget + settings.violation_tolerance:
            key = scenario_key(feasibility_xi)
            if key in scenario_keys:
                stop_reason = "repeated_feasibility_scenario"
                iterations.append(record)
                break
            scenarios.append(feasibility_xi)
            scenario_keys.add(key)
            record["action"] = "add_exact_feasibility_scenario"
            iterations.append(record)
            continue

        candidates = generate_lp_ascent_candidates(
            surrogate,
            x,
            num_restarts=settings.num_restarts,
            max_iterations=settings.lp_max_iterations,
            seed=settings.seed + iteration * 1009,
        )
        last_robust_feasible_state = {
            'x': x.copy(),
            'master_revenue': master_revenue,
            'master_seconds': master_seconds,
            'worst_cost': worst_cost,
            'feasibility_xi': feasibility_xi.copy(),
            'candidates': candidates,
            'scenario_count': len(scenarios),
        }
        routine = exact_rerank(
            instance,
            x,
            routine_portfolio(candidates),
            scenarios[-2:],
            settings.routine_exact_limit,
            recourse_time_limit_sec=60.0,
        )

        violating = [
            candidate for candidate in routine
            if objective_violation_exceeds_tolerance(
                master_revenue,
                candidate["exact_revenue"],
                settings.ccg_relative_tolerance,
                settings.ccg_absolute_tolerance,
            )
            and scenario_key(candidate["xi"]) not in scenario_keys
        ]

        if violating:
            added = violating[: settings.cuts_per_iteration]
            for candidate in added:
                xi = np.asarray(candidate["xi"], dtype=float)
                scenarios.append(xi)
                scenario_keys.add(scenario_key(xi))
            record.update(
                action="add_objective_scenarios",
                cuts_added=len(added),
                routine_worst_revenue=routine[0]["exact_revenue"],
            )
            iterations.append(record)
            continue

        if not rescue_used:
            rescue_used = True
            broad = exact_rerank(
                instance,
                x,
                candidates,
                scenarios[-8:],
                settings.terminal_exact_limit,
                recourse_time_limit_sec=60.0,
            )
            rescue = next(
                (
                    candidate
                    for candidate in broad
                    if objective_violation_exceeds_tolerance(
                        master_revenue,
                        candidate["exact_revenue"],
                        settings.ccg_relative_tolerance,
                        settings.ccg_absolute_tolerance,
                    )
                    and scenario_key(candidate["xi"]) not in scenario_keys
                ),
                None,
            )
            if rescue is not None:
                xi = np.asarray(rescue["xi"], dtype=float)
                scenarios.append(xi)
                scenario_keys.add(scenario_key(xi))
                record.update(
                    action="add_broad_rescue_scenario",
                    rescue_worst_revenue=rescue["exact_revenue"],
                )
                iterations.append(record)
                continue

        record["action"] = "no_actionable_candidate"
        iterations.append(record)
        stop_reason = "no_actionable_candidate"
        break

    if last_robust_feasible_state is not None:
        terminal_state = last_robust_feasible_state
        x_terminal = terminal_state['x']
        master_revenue = terminal_state['master_revenue']
        terminal_master_seconds = terminal_state['master_seconds']
        worst_cost = terminal_state['worst_cost']
        feasibility_xi = terminal_state['feasibility_xi']
        candidates = terminal_state['candidates']
        audit = terminal_exact_audit(
            instance,
            x_terminal,
            candidates,
            scenarios[-8:],
            exact_eval_limit=settings.terminal_exact_limit,
        )
        terminal_state_source = (
            'converged_iteration_reuse'
            if stop_reason == 'no_actionable_candidate'
            else 'last_robust_feasible_iterate_reuse'
        )
        return {
            'result_schema_version': 1,
            'algorithm': 'capital_budgeting_v5_exact_master_lp_ascent',
            'stop_reason': stop_reason,
            'terminal_state_source': terminal_state_source,
            'runtime_seconds': time.time() - started,
            'settings': asdict(settings),
            'first_stage_decision': x_terminal.tolist(),
            'terminal_master_revenue': master_revenue,
            'terminal_master_seconds': terminal_master_seconds,
            'terminal_worst_first_stage_cost': worst_cost,
            'terminal_feasibility_scenario': feasibility_xi.tolist(),
            'terminal_scenario_count_at_evaluation': terminal_state['scenario_count'],
            'scenario_count': len(scenarios),
            'iterations': iterations,
            'terminal_audit': audit,
            'recommended_revenue_field': 'terminal_audit.selected_candidate_total_revenue',
            'adversarial_oracle_certified': False,
            'certified_optimality_gap': None,
        }

    remaining = max(1.0, settings.instance_time_limit_sec - (time.time() - started))
    x_terminal, master_revenue, terminal_master_seconds = solve_restricted_master(
        instance,
        scenarios,
        min(settings.master_time_limit_sec, remaining),
        settings.master_relative_gap,
        settings.master_absolute_gap,
    )
    worst_cost, feasibility_xi = worst_case_first_stage_cost(instance, x_terminal)
    if worst_cost > instance.budget + settings.violation_tolerance:
        raise RuntimeError("Terminal decision is not robustly feasible")

    candidates = generate_lp_ascent_candidates(
        surrogate,
        x_terminal,
        num_restarts=settings.num_restarts,
        max_iterations=settings.lp_max_iterations,
        seed=settings.seed + 999_983,
    )
    audit = terminal_exact_audit(
        instance,
        x_terminal,
        candidates,
        scenarios[-8:],
        exact_eval_limit=settings.terminal_exact_limit,
    )

    return {
        "result_schema_version": 1,
        "algorithm": "capital_budgeting_v5_exact_master_lp_ascent",
        "stop_reason": stop_reason,
        "runtime_seconds": time.time() - started,
        "settings": asdict(settings),
        "first_stage_decision": x_terminal.tolist(),
        "terminal_master_revenue": master_revenue,
        "terminal_master_seconds": terminal_master_seconds,
        "terminal_worst_first_stage_cost": worst_cost,
        "terminal_feasibility_scenario": feasibility_xi.tolist(),
        "scenario_count": len(scenarios),
        "iterations": iterations,
        "terminal_audit": audit,
        "recommended_revenue_field": "terminal_audit.selected_candidate_total_revenue",
        "adversarial_oracle_certified": False,
        "certified_optimality_gap": None,
    }
