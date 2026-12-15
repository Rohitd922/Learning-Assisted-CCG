from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import gurobipy as gp
import numpy as np
from gurobipy import GRB


BOX_TOL = 1e-9
ROBUST_FEASIBILITY_TOL = 1e-6


def valid_objective_bound_status(status: int) -> bool:
    """Accept optimization bounds only after normal termination/resource stops.

    NUMERIC/SUBOPTIMAL and unknown failures cannot certify a dual endpoint.
    An independently checked feasible primal remains usable on those paths.
    """
    return status is not None and status in {getattr(GRB, name, None) for name in (
        "OPTIMAL", "ITERATION_LIMIT", "NODE_LIMIT", "TIME_LIMIT",
        "SOLUTION_LIMIT", "INTERRUPTED", "WORK_LIMIT", "MEM_LIMIT")}


@dataclass(frozen=True)
class CapitalBudgetingInstance:
    seed: int
    n_items: int
    xi_dim: int
    budget: float
    max_loan: float
    c_bar: np.ndarray
    r_bar: np.ndarray
    phi: np.ndarray
    psi: np.ndarray
    k: float = 0.8
    loans: bool = False

    def validate(self) -> None:
        if self.n_items <= 0:
            raise ValueError("n_items must be positive")
        if self.xi_dim <= 0:
            raise ValueError("xi_dim must be positive")
        if self.loans:
            raise ValueError("The V5 capital-budgeting port does not support loans")
        if self.c_bar.shape != (self.n_items,):
            raise ValueError(f"c_bar has shape {self.c_bar.shape}")
        if self.r_bar.shape != (self.n_items,):
            raise ValueError(f"r_bar has shape {self.r_bar.shape}")
        if self.phi.shape != (self.n_items, self.xi_dim):
            raise ValueError(f"phi has shape {self.phi.shape}")
        if self.psi.shape != (self.n_items, self.xi_dim):
            raise ValueError(f"psi has shape {self.psi.shape}")
        if not np.all(np.isfinite(self.c_bar)) or np.any(self.c_bar <= 0):
            raise ValueError("c_bar must contain finite positive values")
        if not np.all(np.isfinite(self.r_bar)) or np.any(self.r_bar <= 0):
            raise ValueError("r_bar must contain finite positive values")
        if not np.all(np.isfinite(self.phi)) or not np.all(np.isfinite(self.psi)):
            raise ValueError("sensitivity matrices must be finite")
        if self.budget <= 0 or not np.isfinite(self.budget):
            raise ValueError("budget must be finite and positive")
        for name, matrix in (("phi", self.phi), ("psi", self.psi)):
            row_sums = matrix.sum(axis=1)
            if np.any(matrix < -BOX_TOL) or not np.allclose(row_sums, 1.0, atol=1e-7):
                raise ValueError(f"{name} rows must be nonnegative and sum to one")

    def validate_x(self, x: Sequence[float]) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if values.shape != (self.n_items,):
            raise ValueError(f"x must have shape {(self.n_items,)}, got {values.shape}")
        if not np.all(np.isclose(values, np.round(values), atol=BOX_TOL)):
            raise ValueError("x must be binary")
        if np.any(values < -BOX_TOL) or np.any(values > 1 + BOX_TOL):
            raise ValueError("x must be in {0,1}")
        return np.round(values).astype(float)

    def validate_xi(self, xi: Sequence[float]) -> np.ndarray:
        values = np.asarray(xi, dtype=float)
        if values.shape != (self.xi_dim,):
            raise ValueError(f"xi must have shape {(self.xi_dim,)}, got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("xi must be finite")
        if np.any(values < -1 - BOX_TOL) or np.any(values > 1 + BOX_TOL):
            raise ValueError("xi must belong to [-1,1]^q")
        return np.clip(values, -1.0, 1.0)

    def cost_multiplier(self, xi: Sequence[float]) -> np.ndarray:
        xi_array = self.validate_xi(xi)
        return 1.0 + self.phi @ xi_array / 2.0

    def revenue_multiplier(self, xi: Sequence[float]) -> np.ndarray:
        xi_array = self.validate_xi(xi)
        return 1.0 + self.psi @ xi_array / 2.0

    def costs(self, xi: Sequence[float]) -> np.ndarray:
        return self.c_bar * self.cost_multiplier(xi)

    def revenues(self, xi: Sequence[float]) -> np.ndarray:
        return self.r_bar * self.revenue_multiplier(xi)


@dataclass(frozen=True)
class RecourseResult:
    status: str
    total_revenue: float | None
    loss: float | None
    first_stage_revenue: float | None
    second_stage_revenue: float | None
    total_cost: float | None
    y: np.ndarray | None
    # Opt-in original-recourse interval diagnostics. Legacy adversary callers
    # retain precisely their original status/incumbent policy.
    objective_bound: float | None = None
    numerical_margin: float = 0.0
    solver_status: int | None = None


def load_instance(path: str | Path, *, k: float = 0.8) -> CapitalBudgetingInstance:
    source = Path(path)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty capital-budgeting instance: {source}")

    header = [float(value) for value in lines[0].split()]
    if len(header) != 5:
        raise ValueError(f"Expected five header values in {source}, got {len(header)}")
    seed, n_items, xi_dim, budget, max_loan = header
    n_items_int = int(n_items)
    xi_dim_int = int(xi_dim)
    expected_lines = 3 + 2 * n_items_int
    if len(lines) != expected_lines:
        raise ValueError(f"Expected {expected_lines} lines in {source}, got {len(lines)}")

    c_bar = np.asarray([float(value) for value in lines[1].split()], dtype=float)
    r_bar = np.asarray([float(value) for value in lines[2].split()], dtype=float)
    phi = np.asarray(
        [[float(value) for value in lines[3 + i].split()] for i in range(n_items_int)],
        dtype=float,
    )
    psi_start = 3 + n_items_int
    psi = np.asarray(
        [[float(value) for value in lines[psi_start + i].split()] for i in range(n_items_int)],
        dtype=float,
    )
    instance = CapitalBudgetingInstance(
        seed=int(seed),
        n_items=n_items_int,
        xi_dim=xi_dim_int,
        budget=float(budget),
        max_loan=float(max_loan),
        c_bar=c_bar,
        r_bar=r_bar,
        phi=phi,
        psi=psi,
        k=float(k),
        loans=False,
    )
    instance.validate()
    return instance


def _simplex_sensitivity_rows(rng: np.random.Generator, rows: int, dim: int) -> np.ndarray:
    interior = rng.uniform(0.0, 1.0, size=(rows, dim - 1))
    breakpoints = np.concatenate(
        [np.zeros((rows, 1)), np.sort(interior, axis=1), np.ones((rows, 1))],
        axis=1,
    )
    return np.diff(breakpoints, axis=1)


def sample_instance(n_items: int, seed: int, *, xi_dim: int = 4, k: float = 0.8) -> CapitalBudgetingInstance:
    rng = np.random.default_rng(seed)
    c_bar = rng.uniform(1.0, 10.0, size=n_items)
    r_bar = c_bar / 5.0
    instance = CapitalBudgetingInstance(
        seed=seed,
        n_items=n_items,
        xi_dim=xi_dim,
        budget=float(c_bar.sum() / 2.0),
        max_loan=float(c_bar.sum()),
        c_bar=c_bar,
        r_bar=r_bar,
        phi=_simplex_sensitivity_rows(rng, n_items, xi_dim),
        psi=_simplex_sensitivity_rows(rng, n_items, xi_dim),
        k=k,
        loans=False,
    )
    instance.validate()
    return instance


def worst_case_first_stage_cost(
    instance: CapitalBudgetingInstance, x: Sequence[float]
) -> tuple[float, np.ndarray]:
    """Solve max_{xi in [-1,1]^q} c(xi)^T x analytically."""
    x_array = instance.validate_x(x)
    weighted_cost = instance.c_bar * x_array
    coefficients = 0.5 * weighted_cost @ instance.phi
    xi = np.where(coefficients >= 0.0, 1.0, -1.0)
    value = float(weighted_cost.sum() + np.abs(coefficients).sum())
    return value, xi


def solve_fixed_x_recourse(
    instance: CapitalBudgetingInstance,
    x: Sequence[float],
    xi: Sequence[float],
    *,
    time_limit_sec: float = 60.0,
    output_flag: int = 0,
    endpoint_mode: bool = False,
    endpoint_refinement: int = 0,
) -> RecourseResult:
    """Solve the exact binary recourse problem for fixed x and xi."""
    x_array = instance.validate_x(x)
    xi_array = instance.validate_xi(xi)
    costs = instance.costs(xi_array)
    revenues = instance.revenues(xi_array)
    first_stage_cost = float(costs @ x_array)
    if first_stage_cost > instance.budget + ROBUST_FEASIBILITY_TOL:
        return RecourseResult(
            status="first_stage_infeasible",
            total_revenue=None,
            loss=None,
            first_stage_revenue=None,
            second_stage_revenue=None,
            total_cost=None,
            y=None,
        )

    model = gp.Model("capital_budgeting_fixed_x_recourse")
    model.Params.OutputFlag = int(output_flag)
    model.Params.MIPGap = 0.0
    model.Params.FeasibilityTol = ROBUST_FEASIBILITY_TOL
    model.Params.TimeLimit = float(time_limit_sec)
    model.Params.Threads = 1
    if endpoint_mode and endpoint_refinement > 0:
        # Opt-in audit refinement only; the original adversary's solves keep
        # their original settings and RNG/search behavior.
        model.Params.IntFeasTol = max(1e-9, 1e-5 * 10.0 ** (-2 * endpoint_refinement))
        model.Params.FeasibilityTol = max(1e-9, ROBUST_FEASIBILITY_TOL * 10.0 ** (-2 * endpoint_refinement))
        model.Params.MIPGapAbs = 0.0
    y = model.addMVar(instance.n_items, vtype=GRB.BINARY, name="y")
    model.addConstr(y + x_array <= 1.0, name="invest_once")
    model.addConstr(costs @ (x_array + y) <= instance.budget, name="budget")
    first_stage_revenue = float(revenues @ x_array)
    model.setObjective(first_stage_revenue + instance.k * (revenues @ y), GRB.MAXIMIZE)
    model.optimize()

    if endpoint_mode:
        # Native MAX total revenue: ObjBound is an UPPER endpoint; a validated
        # feasible y supplies the LOWER endpoint. Never reverse these roles.
        status = int(model.Status)
        arithmetic = 64 * np.finfo(float).eps * (1.0 + float(np.abs(revenues).sum()))
        margin = arithmetic + instance.k * float(np.abs(revenues).sum()) * float(model.Params.IntFeasTol)
        bound = float(model.ObjBound) if valid_objective_bound_status(status) else None
        y_value = None
        if model.SolCount > 0:
            raw_y = np.asarray(y.X, dtype=float)
            rounded = np.rint(raw_y)
            if (np.max(np.abs(raw_y - rounded)) <= model.Params.IntFeasTol
                    and np.all((rounded == 0) | (rounded == 1))
                    and np.all(rounded + x_array <= 1.0)
                    and float(costs @ (x_array + rounded)) <= instance.budget):
                y_value = rounded
        if y_value is None and first_stage_cost <= instance.budget:
            # y=0 is original feasible, even when the solver has no incumbent.
            y_value = np.zeros(instance.n_items)
        if status == GRB.INFEASIBLE:
            if y_value is not None:
                raise ValueError("invariant_violation: solver infeasibility contradicts original feasible recourse witness")
            return RecourseResult("proved_infeasible", None, None, None, None, None, None,
                                  bound, margin, status)
        if y_value is None:
            return RecourseResult("unresolved", None, None, None, None, None, None,
                                  bound, margin, status)
        second = float(instance.k * (revenues @ y_value))
        total = first_stage_revenue + second
        return RecourseResult("optimal" if status == GRB.OPTIMAL else "feasible_interval",
                              total, -total, first_stage_revenue, second,
                              float(costs @ (x_array + y_value)), y_value,
                              bound, margin, status)

    if model.Status != GRB.OPTIMAL:
        return RecourseResult(
            status=f"gurobi_status_{model.Status}",
            total_revenue=None,
            loss=None,
            first_stage_revenue=None,
            second_stage_revenue=None,
            total_cost=None,
            y=None,
        )

    y_value = np.rint(np.asarray(y.X, dtype=float)).astype(float)
    second_stage_revenue = float(instance.k * (revenues @ y_value))
    total_revenue = first_stage_revenue + second_stage_revenue
    return RecourseResult(
        status="optimal",
        total_revenue=total_revenue,
        loss=-total_revenue,
        first_stage_revenue=first_stage_revenue,
        second_stage_revenue=second_stage_revenue,
        total_cost=float(costs @ (x_array + y_value)),
        y=y_value,
    )


def solve_fixed_x_recourse_bruteforce(
    instance: CapitalBudgetingInstance, x: Sequence[float], xi: Sequence[float]
) -> RecourseResult:
    """Independent exact checker for small instances."""
    x_array = instance.validate_x(x)
    xi_array = instance.validate_xi(xi)
    costs = instance.costs(xi_array)
    revenues = instance.revenues(xi_array)
    first_stage_cost = float(costs @ x_array)
    if first_stage_cost > instance.budget + ROBUST_FEASIBILITY_TOL:
        return RecourseResult("first_stage_infeasible", None, None, None, None, None, None)

    available = np.flatnonzero(x_array < 0.5)
    if len(available) > 22:
        raise ValueError("Brute-force validation is limited to 22 available projects")
    residual_budget = instance.budget - first_stage_cost
    best_revenue = -np.inf
    best_y = np.zeros(instance.n_items, dtype=float)
    for mask in range(1 << len(available)):
        chosen = [available[j] for j in range(len(available)) if mask & (1 << j)]
        chosen_cost = float(costs[chosen].sum()) if chosen else 0.0
        if chosen_cost <= residual_budget + ROBUST_FEASIBILITY_TOL:
            revenue = float(instance.k * revenues[chosen].sum()) if chosen else 0.0
            if revenue > best_revenue:
                best_revenue = revenue
                best_y.fill(0.0)
                best_y[chosen] = 1.0
    first_stage_revenue = float(revenues @ x_array)
    total_revenue = first_stage_revenue + best_revenue
    return RecourseResult(
        status="optimal",
        total_revenue=total_revenue,
        loss=-total_revenue,
        first_stage_revenue=first_stage_revenue,
        second_stage_revenue=best_revenue,
        total_cost=float(costs @ (x_array + best_y)),
        y=best_y.copy(),
    )
