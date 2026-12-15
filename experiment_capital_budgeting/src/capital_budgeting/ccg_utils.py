from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from .problem import CapitalBudgetingInstance, solve_fixed_x_recourse


DEFAULT_RESTRICTED_MASTER_RELATIVE_GAP = 1e-3
DEFAULT_RESTRICTED_MASTER_ABSOLUTE_GAP = 1e-6


def restricted_master_gap_is_acceptable(
    relative_gap: float,
    absolute_gap: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> bool:
    """Return whether an incumbent satisfies either declared master-gap limit."""
    tolerances = (relative_tolerance, absolute_tolerance)
    if not all(np.isfinite(value) and value >= 0.0 for value in tolerances):
        raise ValueError("restricted-master gap tolerances must be finite and nonnegative")
    relative_ok = np.isfinite(relative_gap) and relative_gap <= relative_tolerance + 1e-12
    absolute_ok = np.isfinite(absolute_gap) and absolute_gap <= absolute_tolerance + 1e-12
    return bool(relative_ok or absolute_ok)


def scenario_key(xi: Sequence[float], digits: int = 8) -> tuple[float, ...]:
    return tuple(np.round(np.asarray(xi, dtype=float), decimals=digits).tolist())


def objective_stopping_tolerance(
    reference_objective: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> float:
    """Return a scale-aware absolute stopping tolerance for a CCG objective."""
    values = (reference_objective, relative_tolerance, absolute_tolerance)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("objective and CCG tolerances must be finite")
    if relative_tolerance < 0.0 or absolute_tolerance < 0.0:
        raise ValueError("CCG tolerances must be nonnegative")
    return float(
        max(
            absolute_tolerance,
            relative_tolerance * max(1.0, abs(reference_objective)),
        )
    )


def objective_violation_exceeds_tolerance(
    master_objective: float,
    candidate_objective: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> bool:
    """Return whether a lower candidate revenue warrants another CCG cut."""
    if not np.isfinite(candidate_objective):
        raise ValueError("candidate objective must be finite")
    tolerance = objective_stopping_tolerance(
        master_objective,
        relative_tolerance,
        absolute_tolerance,
    )
    return bool(master_objective - candidate_objective > tolerance + 1e-12)


def solve_restricted_master(
    instance: CapitalBudgetingInstance,
    scenarios: Sequence[Sequence[float]],
    time_limit_sec: float,
    relative_gap: float = DEFAULT_RESTRICTED_MASTER_RELATIVE_GAP,
    absolute_gap: float = DEFAULT_RESTRICTED_MASTER_ABSOLUTE_GAP,
):
    restricted_master_gap_is_acceptable(
        float("inf"),
        float("inf"),
        relative_gap,
        absolute_gap,
    )
    if not np.isfinite(time_limit_sec) or time_limit_sec <= 0.0:
        raise ValueError("restricted-master time limit must be finite and positive")
    started = time.time()
    model = gp.Model("capital_budgeting_restricted_master")
    model.Params.OutputFlag = 0
    model.Params.MIPGap = float(relative_gap)
    model.Params.MIPGapAbs = float(absolute_gap)
    model.Params.TimeLimit = float(time_limit_sec)
    model.Params.Threads = 1
    # Keep Gurobi's internal numerical acceptance tighter than the independent
    # 1e-6 robust-feasibility audit applied after rounding the binary decision.
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9

    x = model.addMVar(instance.n_items, vtype=GRB.BINARY, name="x")
    theta = model.addVar(lb=0.0, name="theta")

    for index, xi in enumerate(scenarios):
        costs, revenues = instance.costs(xi), instance.revenues(xi)
        y = model.addMVar(instance.n_items, vtype=GRB.BINARY, name=f"y_{index}")
        model.addConstr(x + y <= 1.0)
        model.addConstr(costs @ (x + y) <= instance.budget)
        model.addConstr(theta <= revenues @ x + instance.k * (revenues @ y))

    model.setObjective(theta, GRB.MAXIMIZE)
    model.optimize()
    status = int(model.Status)
    if model.SolCount <= 0:
        raise RuntimeError(
            "Restricted master produced no incumbent; "
            f"Gurobi status={status}"
        )
    achieved_relative_gap = float(model.MIPGap)
    achieved_absolute_gap = abs(float(model.ObjBound) - float(model.ObjVal))
    tolerance_met = restricted_master_gap_is_acceptable(
        achieved_relative_gap,
        achieved_absolute_gap,
        relative_gap,
        absolute_gap,
    )
    if status != GRB.OPTIMAL and not tolerance_met:
        raise RuntimeError(
            "Restricted master incumbent is outside the declared tolerance; "
            f"Gurobi status={status}, "
            f"relative_gap={achieved_relative_gap:.12g}, "
            f"absolute_gap={achieved_absolute_gap:.12g}, "
            f"relative_tolerance={relative_gap:.12g}, "
            f"absolute_tolerance={absolute_gap:.12g}"
        )

    return np.rint(np.asarray(x.X)).astype(float), float(theta.X), time.time() - started


def routine_portfolio(
    candidates: Sequence[tuple[np.ndarray, float]],
    predicted_k: int = 6,
    diverse_k: int = 2,
) -> list[tuple[np.ndarray, float]]:
    selected = list(candidates[:predicted_k])
    selected_keys = {scenario_key(item[0]) for item in selected}
    while len(selected) < predicted_k + diverse_k:
        best, best_distance = None, -1.0
        for candidate in candidates:
            if scenario_key(candidate[0]) in selected_keys:
                continue
            distance = min(
                float(np.mean(np.abs(np.asarray(candidate[0]) - np.asarray(existing[0]))) / 2.0)
                for existing in selected
            ) if selected else float("inf")
            if distance > best_distance:
                best, best_distance = candidate, distance
        if best is None:
            break
        selected.append(best)
        selected_keys.add(scenario_key(best[0]))
    return selected


def exact_rerank(
    instance: CapitalBudgetingInstance,
    x: Sequence[float],
    candidates: Sequence[tuple[np.ndarray, float]],
    history: Sequence[Sequence[float]],
    exact_eval_limit: int,
    recourse_time_limit_sec: float = 60.0,
    candidate_source: str = "lp_ascent",
    deadline: float | None = None,
    validated_callback=None,
) -> list[dict[str, Any]]:
    selected: list[tuple[np.ndarray, str, float | None]] = []
    seen: set[tuple[float, ...]] = set()

    def add(candidate: Sequence[float], source: str, score: float | None) -> None:
        if len(selected) >= exact_eval_limit:
            return
        xi = instance.validate_xi(candidate)
        key = scenario_key(xi)
        if key in seen:
            return
        seen.add(key)
        selected.append((xi, source, score))

    for xi, score in candidates:
        if len(selected) >= exact_eval_limit:
            break
        add(xi, candidate_source, score)

    for xi in history:
        if len(selected) >= exact_eval_limit:
            break
        add(xi, "master_history", None)

    records: list[dict[str, Any]] = []
    for xi, source, score in selected:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("Shared instance deadline during exact candidate pricing")
        result = solve_fixed_x_recourse(
            instance,
            x,
            xi,
            time_limit_sec=recourse_time_limit_sec if remaining is None else min(recourse_time_limit_sec, remaining),
        )
        if result.status != "optimal":
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Shared instance deadline during exact candidate recourse")
            raise RuntimeError(
                f"Exact candidate recourse failed: status={result.status}, xi={xi.tolist()}"
            )
        records.append(
            {
                "xi": xi.tolist(),
                "source": source,
                "surrogate_loss": score,
                "exact_loss": result.loss,
                "exact_revenue": result.total_revenue,
                "first_stage_revenue": result.first_stage_revenue,
                "second_stage_revenue": result.second_stage_revenue,
            }
        )
        if validated_callback is not None:
            validated_callback(records[-1])

    return sorted(records, key=lambda record: record["exact_loss"], reverse=True)







