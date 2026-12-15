"""Numerical and identity contract for the calibrated CB campaign.

This module uses only the standard library so identity, quota, scaling and
independent primal checks can be tested without importing an optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct


@dataclass(frozen=True)
class CalibratedCapitalSettings:
    block_capacity: int
    instance_time_limit_sec: float = 600.0
    outer_max_iterations: None = None
    master_time_limit_sec: float = 60.0
    master_relative_gap: float = 0.001
    num_restarts: int = 30
    lp_max_iterations: int = 150
    routine_exact_limit: int = 10
    cuts_per_iteration: int = 3
    terminal_exact_limit: int = 108
    recourse_time_limit_sec: float = 60.0
    feasibility_tolerance: float = 1e-9
    integrality_tolerance: float = 1e-9
    seed: int = 20260312
    max_exact_cover_refinements: int = 4

    def __post_init__(self):
        if not isinstance(self.block_capacity, int) or self.block_capacity < 1:
            raise ValueError("positive explicit block capacity required; no default calibrated K")
        fixed = dict(instance_time_limit_sec=600.0, outer_max_iterations=None,
                     master_time_limit_sec=60.0, master_relative_gap=0.001,
                     num_restarts=30, lp_max_iterations=150, routine_exact_limit=10,
                     cuts_per_iteration=3, terminal_exact_limit=108,
                     recourse_time_limit_sec=60.0, feasibility_tolerance=1e-9,
                     integrality_tolerance=1e-9, max_exact_cover_refinements=4)
        if any(getattr(self, key) != value for key, value in fixed.items()):
            raise ValueError("non-cap protocol parameters are frozen for the repaired v3 campaign")


def exact_scenario_id(fingerprint, coordinates):
    values = tuple(0.0 if float(v) == 0 else float(v) for v in coordinates)
    if not values or not all(math.isfinite(v) and -1 <= v <= 1 for v in values):
        raise ValueError("exact scenario ID requires repaired feasible coordinates")
    payload = str(fingerprint).encode() + b"\0" + b"".join(struct.pack("<d", v) for v in values)
    return hashlib.sha256(payload).hexdigest()


def canonical_binary(values, size, tolerance=1e-9):
    values = tuple(float(v) for v in values)
    if len(values) != size or any(not math.isfinite(v) or v < -tolerance or v > 1+tolerance
                                  or abs(v-round(v)) > tolerance for v in values):
        raise ValueError("unvalidated binary incumbent; rounding is not a feasibility check")
    return tuple(int(round(v)) for v in values)


def exact_sum_selected(coefficients, binary):
    if len(coefficients) != len(binary):
        raise ValueError("coefficient/decision dimensions differ")
    return sum((Fraction.from_float(float(c)) * int(v) for c, v in zip(coefficients, binary)), Fraction())


def checked_recourse_witness(costs, revenues, budget, discount, x, y):
    """Check original binary constraints exactly for the supplied float coefficients.

    This verifies feasibility of a reconstructed action. It does not verify a
    solver dual bound or claim exact arithmetic for the uncertainty mapping.
    """
    x, y = tuple(x), tuple(y)
    if (len(x) != len(y) or len(x) != len(costs) or len(x) != len(revenues)
            or any(v not in (0, 1) for v in x+y)):
        raise ValueError("invalid original binary recourse witness")
    if any(a+b > 1 for a, b in zip(x, y)):
        raise ValueError("original invest-once constraint violated")
    total_cost = exact_sum_selected(costs, tuple(a+b for a, b in zip(x, y)))
    if total_cost > Fraction.from_float(float(budget)):
        raise ValueError("canonical recourse witness violates original fractional budget")
    first = exact_sum_selected(revenues, x)
    second = Fraction.from_float(float(discount)) * exact_sum_selected(revenues, y)
    total = first + second
    value = float(total)
    lower = fraction_lower(total)
    upper = fraction_upper(total)
    return dict(x=list(x), y=list(y), total_revenue=value, outward_primal_lower=lower, outward_primal_upper=upper,
                total_cost=float(total_cost), first_stage_revenue=float(first),
                second_stage_revenue=float(second), exact_total_numerator=total.numerator,
                exact_total_denominator=total.denominator,
                exact_cost_numerator=total_cost.numerator, exact_cost_denominator=total_cost.denominator,
                budget_slack=float(Fraction.from_float(float(budget))-total_cost),
                invest_once_residual=0, integrality_residual=0,
                checked_against="exact rational sums of original computed float coefficients")


def fraction_upper(value):
    value = Fraction(value)
    rounded = float(value)
    return math.nextafter(rounded, math.inf) if Fraction.from_float(rounded) < value else rounded


def fraction_lower(value):
    value=Fraction(value)
    rounded=float(value)
    return math.nextafter(rounded,-math.inf) if Fraction.from_float(rounded)>value else rounded


def exact_recourse_diagnostics(costs, revenues, budget, discount, x, y):
    """Retain an invalid action's exact residual instead of discarding it."""
    x, y = tuple(x), tuple(y)
    total = exact_sum_selected(costs, tuple(a+b for a,b in zip(x,y)))
    residual = total-Fraction.from_float(float(budget))
    return dict(x=list(x), y=list(y), exact_budget_residual=float(residual),
                exact_budget_residual_numerator=residual.numerator,
                exact_budget_residual_denominator=residual.denominator,
                invest_once_residual=max((a+b-1 for a,b in zip(x,y)),default=0),
                coefficients_cost=list(map(float,costs)), coefficients_revenue=list(map(float,revenues)),
                budget=float(budget), discount=float(discount))


def exact_profit_relaxation(revenues, discount, x):
    """Upper bound on original MAX recourse from investment linking alone."""
    first = exact_sum_selected(revenues,x)
    q = [Fraction.from_float(float(discount))*Fraction.from_float(float(r)) for r in revenues]
    value = first+sum((max(Fraction(),v) for v,a in zip(q,x) if not a),Fraction())
    return dict(kind="exact_positive_profit_relaxation", upper=fraction_upper(value),
                exact_upper_numerator=value.numerator,exact_upper_denominator=value.denominator)


def exact_budget_cover(costs, revenues, budget, discount, x, y):
    """Prove a fixed-x recourse cover and its exact objective relaxation.

    With nonnegative costs, selecting every item of an overbudget support S
    cannot be feasible.  Thus sum_{j in S}y_j<=|S|-1 follows from the ORIGINAL
    budget.  This neither excludes x nor changes the original feasible set.
    """
    x,y=tuple(x),tuple(y)
    if any(float(c)<0 for c in costs) or any(a+b>1 for a,b in zip(x,y)):
        return None
    support=tuple(j for j,v in enumerate(y) if v)
    if not support:return None
    residual=exact_sum_selected(costs,tuple(a+b for a,b in zip(x,y)))-Fraction.from_float(float(budget))
    if residual<=0:return None
    first=exact_sum_selected(revenues,x)
    q=[Fraction.from_float(float(discount))*Fraction.from_float(float(v)) for v in revenues]
    upper=first+sum((max(Fraction(),v) for v,a in zip(q,x) if not a),Fraction())
    # A nonpositive-profit member of S is omitted by the linking relaxation
    # already. Otherwise at least its least positive profit must be removed.
    if all(q[j]>0 for j in support):upper-=min(q[j] for j in support)
    return dict(kind="exact_budget_cover_relaxation",support=list(support),rhs=len(support)-1,
                exact_budget_residual_numerator=residual.numerator,
                exact_budget_residual_denominator=residual.denominator,
                upper=fraction_upper(upper),exact_upper_numerator=upper.numerator,
                exact_upper_denominator=upper.denominator,
                proof="Original total budget + nonnegative costs + binary recourse implies support cover")


def exact_joint_budget_cover(costs,budget,x,y):
    """Original-budget consequence for native master (x+y) incumbent support.

    The support is an infeasible set of projects, independent of whether each
    project was invested in the first or second stage. This is not an
    objective-based exclusion of a feasible first-stage decision.
    """
    x,y=tuple(x),tuple(y)
    if (len(x)!=len(y) or len(x)!=len(costs) or any(v not in (0,1) for v in x+y)
            or any(a+b>1 for a,b in zip(x,y)) or any(float(v)<0 for v in costs)):
        return None
    support=[j for j,(a,b) in enumerate(zip(x,y)) if a+b]
    cost=exact_sum_selected(costs,tuple(a+b for a,b in zip(x,y)))
    residual=cost-Fraction.from_float(float(budget))
    if residual<=0:return None
    return dict(kind="exact_original_joint_budget_cover",support=support,rhs=len(support)-1,
        canonical_x=list(x),canonical_y=list(y),cost_coefficients=list(map(float,costs)),budget=float(budget),
        exact_budget_residual_numerator=residual.numerator,
        exact_budget_residual_denominator=residual.denominator,
        proof="Nonnegative original costs and original binary investment linking imply sum_S(x+y)<=|S|-1")


def repair_recourse_action(costs, revenues, budget, discount, x, y):
    """Construct a checked feasible action, without relaxing one coefficient.

    Prefer a single removal with the smallest exact lost revenue that makes
    the action feasible. More removals are only a primal construction, never
    a claim to optimize recourse. The original optimizer/cover bounds remain
    responsible for the other endpoint.
    """
    x,y=tuple(x),list(y)
    if any(v not in (0,1) for v in x+tuple(y)) or any(float(c)<0 for c in costs):
        raise ValueError("binary recourse and nonnegative original costs required")
    for j,a in enumerate(x):
        if a:y[j]=0
    capacity=Fraction.from_float(float(budget))-exact_sum_selected(costs,x)
    if capacity<0:raise ValueError("fixed first-stage decision violates exact original budget")
    q=[Fraction.from_float(float(discount))*Fraction.from_float(float(r)) for r in revenues]
    weight=[Fraction.from_float(float(c)) for c in costs]
    removed=[]
    while sum((w*v for w,v in zip(weight,y)),Fraction())>capacity:
        excess=sum((w*v for w,v in zip(weight,y)),Fraction())-capacity
        enough=[j for j,v in enumerate(y) if v and weight[j]>=excess]
        candidates=enough or [j for j,v in enumerate(y) if v and weight[j]>0]
        if not candidates:raise ValueError("cannot repair nonnegative-cost action")
        chosen=min(candidates,key=(lambda j:(q[j],j)) if enough else (lambda j:(q[j]/weight[j],j)))
        y[chosen]=0;removed.append(chosen)
    witness=checked_recourse_witness(costs,revenues,budget,discount,x,y)
    witness["action_source"]="exact_checked_deterministic_primal_repair" if removed else "exact_checked_native_action"
    witness["removed_indices"]=removed
    return tuple(y),witness


def audit_allowance(z_native):
    if not math.isfinite(z_native):
        raise ValueError("finite original total master level required")
    return max(1e-5, 1e-4*max(1.0, abs(z_native)))


def frozen_scale(revenue_coefficient_upper_bounds, discount, archived=None):
    """Archive values are normalization constants only, never ledger bounds."""
    if archived is not None:
        value = archived.get("terminal_master_total_objective")
        if (archived.get("compatible_total_objective") is True and value is not None
                and math.isfinite(float(value)) and archived.get("source_sha256")):
            return dict(value=max(1.0, abs(float(value))), source="compatible_archived_terminal_total_master",
                        evidence=dict(archived), objective="MAX original total revenue", used_as_bound=False)
    coefficients = tuple(float(v) for v in revenue_coefficient_upper_bounds)
    if not coefficients or not all(math.isfinite(v) and v >= 0 for v in coefficients):
        raise ValueError("finite nonnegative coefficient upper bounds required")
    value = max(1.0, (1+abs(float(discount)))*math.fsum(coefficients))
    return dict(value=value, source="sum_absolute_first_and_discounted_recourse_revenue_bounds",
                coefficient_upper_bounds=coefficients, discount=float(discount),
                objective="MAX original total revenue", used_as_bound=False)


def revenue_verdict(lower, upper, feasible, z, margin):
    if feasible is False:
        return "infeasible"
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("invariant_violation: inverted original revenue interval")
    threshold = z-audit_allowance(z)
    if feasible is True and lower is not None and math.isfinite(lower) and lower >= threshold:
        return "satisfied"
    if upper is not None and math.isfinite(upper) and upper < threshold-margin:
        return "violated"
    return "unresolved"


def select_admissions(records, archive_ids, limit=3):
    if not 1 <= limit <= 3:
        raise ValueError("positive admission quota at most three required")
    known = set(archive_ids)
    unique = {}
    for record in records:
        if record["verdict"] == "violated" and record["scenario_id"] not in known:
            old = unique.get(record["scenario_id"])
            if old is None or record["violation_magnitude"] > old["violation_magnitude"]:
                unique[record["scenario_id"]] = record
    return sorted(unique.values(), key=lambda r: (-r["violation_magnitude"],
                  -r.get("surrogate_score", -math.inf), r["scenario_id"]))[:limit]
