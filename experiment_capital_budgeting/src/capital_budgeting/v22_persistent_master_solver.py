"""V22 persistent exact-master capital-budgeting solver.

The V21 pilot rebuilt an equivalent restricted master at every CCG iteration.
This module retains one Gurobi model, adds scenario blocks monotonically, and
warm-starts every re-optimization.  Candidate generation and all exact
fixed-x feasibility/objective audits remain identical to the accepted V21
procedure.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from . import v21_learned_active_master_solver as _base
from .ccg_utils import (
    objective_violation_exceeds_tolerance,
    restricted_master_gap_is_acceptable,
    scenario_key,
)
from .problem import CapitalBudgetingInstance, solve_fixed_x_recourse
from .surrogate import CapitalBudgetingSurrogate


LearnedActiveV21Settings = _base.LearnedActiveV21Settings
PersistentMasterV22Settings = LearnedActiveV21Settings


class PersistentCapitalMaster:
    """Monotone restricted master with incumbent reuse across CCG iterations."""

    def __init__(
        self,
        instance: CapitalBudgetingInstance,
        settings: PersistentMasterV22Settings,
    ) -> None:
        self.instance = instance
        self.settings = settings
        self.model = gp.Model("capital_budgeting_v22_persistent_master")
        self.model.Params.OutputFlag = 0
        self.model.Params.Threads = 1
        self.model.Params.MIPGap = float(settings.master_relative_gap)
        self.model.Params.MIPGapAbs = float(settings.master_absolute_gap)
        self.model.Params.FeasibilityTol = 1e-9
        self.model.Params.IntFeasTol = 1e-9
        self.x = self.model.addMVar(instance.n_items, vtype=GRB.BINARY, name="x")
        self.theta = self.model.addVar(lb=0.0, name="theta")
        self.model.setObjective(self.theta, GRB.MAXIMIZE)
        self._scenario_keys: set[tuple[float, ...]] = set()
        self._scenario_count = 0
        self._last_x: np.ndarray | None = None
        self._last_theta: float | None = None
        self._optimize_calls = 0
        self._warm_start_reuses = 0

    @property
    def scenario_keys(self) -> set[tuple[float, ...]]:
        return set(self._scenario_keys)

    @property
    def scenario_count(self) -> int:
        return self._scenario_count

    @property
    def optimize_calls(self) -> int:
        return self._optimize_calls

    @property
    def warm_start_reuses(self) -> int:
        return self._warm_start_reuses

    def add_scenario(self, xi: Sequence[float], *, archive_id: str | None = None) -> bool:
        xi_array = self.instance.validate_xi(xi)
        # A strict-budget archive can own distinct exact original blocks even
        # when points share the legacy eight-digit duplicate key. Legacy
        # callers keep their original duplicate policy and formulation.
        key = scenario_key(xi_array) if archive_id is None else archive_id
        if key in self._scenario_keys:
            return False
        costs = self.instance.costs(xi_array)
        revenues = self.instance.revenues(xi_array)
        index = self._scenario_count
        y = self.model.addMVar(
            self.instance.n_items, vtype=GRB.BINARY, name=f"y_{index}"
        )
        self.model.addConstr(self.x + y <= 1.0, name=f"invest_once_{index}")
        self.model.addConstr(
            costs @ (self.x + y) <= self.instance.budget,
            name=f"budget_{index}",
        )
        self.model.addConstr(
            self.theta <= revenues @ self.x + self.instance.k * (revenues @ y),
            name=f"revenue_{index}",
        )
        self._scenario_keys.add(key)
        self._scenario_count += 1
        return True

    def optimize(self, time_limit_sec: float) -> tuple[np.ndarray, float, float, bool]:
        if not np.isfinite(time_limit_sec) or time_limit_sec <= 0.0:
            raise ValueError("persistent-master time limit must be finite and positive")
        if not self._scenario_keys:
            raise ValueError("persistent master requires at least one scenario")
        self.model.Params.TimeLimit = float(time_limit_sec)
        reused = self._last_x is not None
        if reused:
            self.x.Start = self._last_x
            self.theta.Start = float(self._last_theta)
            self._warm_start_reuses += 1
        started = time.time()
        self.model.optimize()
        elapsed = time.time() - started
        self._optimize_calls += 1
        status = int(self.model.Status)
        if self.model.SolCount <= 0:
            raise RuntimeError(
                "Persistent restricted master produced no incumbent; "
                f"Gurobi status={status}"
            )
        relative_gap = float(self.model.MIPGap)
        absolute_gap = abs(float(self.model.ObjBound) - float(self.model.ObjVal))
        tolerance_met = restricted_master_gap_is_acceptable(
            relative_gap,
            absolute_gap,
            self.settings.master_relative_gap,
            self.settings.master_absolute_gap,
        )
        if status != GRB.OPTIMAL and not tolerance_met:
            raise RuntimeError(
                "Persistent restricted-master incumbent is outside tolerance; "
                f"status={status}, relative_gap={relative_gap:.12g}, "
                f"absolute_gap={absolute_gap:.12g}"
            )
        x_value = np.rint(np.asarray(self.x.X)).astype(float)
        theta_value = float(self.theta.X)
        self._last_x = x_value.copy()
        self._last_theta = theta_value
        return x_value, theta_value, elapsed, reused


def _certify_with_persistent_master(
    master: PersistentCapitalMaster,
    instance: CapitalBudgetingInstance,
    surrogate: CapitalBudgetingSurrogate,
    scenarios: Sequence[np.ndarray],
    ranking_x: Sequence[float],
    required_active_keys: set[tuple[float, ...]],
    time_limit_sec: float,
    settings: PersistentMasterV22Settings,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    if not scenarios:
        raise ValueError("The accumulated scenario pool must be nonempty")
    started = time.time()
    scores, fixed_x_count_delta = _base._rank_pool_once(
        surrogate, ranking_x, scenarios
    )
    keys = [scenario_key(xi) for xi in scenarios]
    mandatory = set(required_active_keys)
    mandatory.update(keys[-settings.mandatory_recent :])
    mandatory.add(keys[0])
    ranked_indices = sorted(
        range(len(scenarios)), key=lambda index: (-scores[index], keys[index])
    )
    selected_keys = mandatory | {
        keys[index] for index in ranked_indices[: settings.active_top_k]
    }
    # A persistent model cannot remove earlier blocks; include them in the
    # active-set accounting and only add newly selected/corrective blocks.
    selected_keys.update(master.scenario_keys)
    active_indices = {
        index for index, key in enumerate(keys) if key in selected_keys
    }
    initial_active_size = len(active_indices)
    added_blocks = 0
    for index in sorted(active_indices):
        added_blocks += int(master.add_scenario(scenarios[index]))

    correction_rounds = 0
    audited_omitted_count = 0
    audit_seconds = 0.0
    master_seconds = 0.0
    master_calls = 0
    warm_start_reuses = 0
    solve_records: list[dict[str, Any]] = []

    while True:
        remaining = time_limit_sec - (time.time() - started)
        if remaining <= 1.0:
            raise TimeoutError("Instance time limit reached in V22 master certification")
        x, revenue, solve_seconds, reused = master.optimize(
            min(settings.master_time_limit_sec, remaining)
        )
        master_seconds += solve_seconds
        master_calls += 1
        warm_start_reuses += int(reused)
        active_indices = {
            index for index, key in enumerate(keys) if key in master.scenario_keys
        }
        omitted_indices = [
            index for index in range(len(scenarios)) if index not in active_indices
        ]
        if not omitted_indices:
            solve_records.append(
                {
                    "active_size": len(active_indices),
                    "omitted_count": 0,
                    "master_revenue": revenue,
                    "violations": 0,
                }
            )
            break

        audit_started = time.time()
        remaining = time_limit_sec - (time.time() - started)
        per_recourse_limit = max(
            1.0, min(60.0, remaining / max(1, len(omitted_indices)))
        )
        audited: list[dict[str, Any]] = []
        for index in omitted_indices:
            xi = np.asarray(scenarios[index], dtype=float)
            recourse = solve_fixed_x_recourse(
                instance, x, xi, time_limit_sec=per_recourse_limit
            )
            if recourse.status == "first_stage_infeasible":
                audited.append(
                    {
                        "pool_index": index,
                        "first_stage_feasibility_violation": True,
                        "exact_revenue": None,
                    }
                )
            elif recourse.status == "optimal":
                audited.append(
                    {
                        "pool_index": index,
                        "first_stage_feasibility_violation": False,
                        "exact_revenue": float(recourse.total_revenue),
                    }
                )
            else:
                raise RuntimeError(
                    "Exact omitted-scenario recourse failed: "
                    f"status={recourse.status}, xi={xi.tolist()}"
                )
        audit_seconds += time.time() - audit_started
        audited_omitted_count += len(audited)
        violating = [
            record
            for record in audited
            if bool(record["first_stage_feasibility_violation"])
            or objective_violation_exceeds_tolerance(
                revenue,
                float(record["exact_revenue"]),
                settings.ccg_relative_tolerance,
                settings.ccg_absolute_tolerance,
            )
        ]
        violating.sort(
            key=lambda record: (
                not bool(record["first_stage_feasibility_violation"]),
                float(record["exact_revenue"])
                if record["exact_revenue"] is not None
                else float("-inf"),
            )
        )
        solve_records.append(
            {
                "active_size": len(active_indices),
                "omitted_count": len(omitted_indices),
                "master_revenue": revenue,
                "violations": len(violating),
            }
        )
        if not violating:
            break
        additions = violating[: settings.correction_batch_size]
        for record in additions:
            index = int(record["pool_index"])
            required_active_keys.add(keys[index])
            added_blocks += int(master.add_scenario(scenarios[index]))
        if not additions:
            raise RuntimeError("V22 correction audit could not add a scenario")
        correction_rounds += 1

    return x, revenue, {
        "pool_size": len(scenarios),
        "initial_active_size": initial_active_size,
        "final_active_size": sum(key in master.scenario_keys for key in keys),
        "persistent_master_total_size": master.scenario_count,
        "persistent_blocks_added": added_blocks,
        "correction_rounds": correction_rounds,
        "audited_omitted_count": audited_omitted_count,
        "audit_seconds": audit_seconds,
        "master_calls": master_calls,
        "master_seconds": master_seconds,
        "warm_start_reuses": warm_start_reuses,
        "fixed_x_embedding_compute_count_delta": fixed_x_count_delta,
        "finite_pool_certified": True,
        "solver_tolerance_equivalent_to_full_pool": True,
        "feasibility_and_objective_constraints_audited": True,
        "solve_records": solve_records,
    }


def solve_v22_persistent_master(
    instance: CapitalBudgetingInstance,
    surrogate: CapitalBudgetingSurrogate,
    settings: PersistentMasterV22Settings = PersistentMasterV22Settings(),
) -> dict[str, Any]:
    """Run V21's accepted oracle with a persistent, warm-started exact master."""

    persistent = PersistentCapitalMaster(instance, settings)

    def certified(
        inner_instance: CapitalBudgetingInstance,
        inner_surrogate: CapitalBudgetingSurrogate,
        scenarios: Sequence[np.ndarray],
        ranking_x: Sequence[float],
        required_active_keys: set[tuple[float, ...]],
        time_limit_sec: float,
        inner_settings: PersistentMasterV22Settings,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        return _certify_with_persistent_master(
            persistent,
            inner_instance,
            inner_surrogate,
            scenarios,
            ranking_x,
            required_active_keys,
            time_limit_sec,
            inner_settings,
        )

    original = _base.solve_certified_active_master
    _base.solve_certified_active_master = certified
    try:
        result = _base.solve_v21_learned_active_master(instance, surrogate, settings)
    finally:
        _base.solve_certified_active_master = original
    result["algorithm"] = (
        "capital_budgeting_v22_persistent_exact_master_fixedx_ranking_lp_ascent"
    )
    result["persistent_master"] = True
    result["persistent_master_final_scenario_count"] = persistent.scenario_count
    result["persistent_master_optimize_calls"] = persistent.optimize_calls
    result["persistent_master_warm_start_reuses"] = persistent.warm_start_reuses
    result["selective_exact_recourse_reranking"] = True
    result["strict_fixed_x_embedding"] = True
    return result
