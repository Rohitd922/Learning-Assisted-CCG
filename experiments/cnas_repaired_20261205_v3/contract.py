"""Shared frozen online configuration and explicit stopping predicates.

The later user instruction changes the online allowance from 300 to 600
seconds. Posthoc evaluation allowances remain 60 seconds KS / 300 seconds CB.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import time


@dataclass(frozen=True)
class OnlineConfig:
    application: str
    block_capacity: int
    reference_scale: float
    online_seconds: float = 600.0
    outer_max_iterations: None = None
    pool_relative_accuracy: float = 0.001
    global_normalized_accuracy: float = 0.001
    master_relative_gap: float = 0.001
    solver_threads: int = 1
    accuracy_master_limit: int = 2
    recourse_refinement_limit: int = 1
    recovery_master_limit: int = 4
    selector_seconds: float = 2.0
    recurrence_window: int = 12
    stagnation_rounds: int = 6
    routine_evaluation_limit: int = 10
    routine_admission_limit: int = 3
    calibration_seed: int = 20261205

    def __post_init__(self):
        if self.application not in {"ks", "cb"}:
            raise ValueError("Unknown original application")
        if self.block_capacity not in (8, 16, 32):
            raise ValueError("Capacity requires a declared calibration candidate")
        if not math.isfinite(self.reference_scale) or self.reference_scale < 1:
            raise ValueError("Reference scale must be finite, fixed, and at least one")
        if self.online_seconds != 600 or self.outer_max_iterations is not None:
            raise ValueError("The authorized online path has 600 seconds and no outer limit")
        if self.solver_threads != 1:
            raise ValueError("Controlled application solves use one solver thread")

    @property
    def epsilon_pool(self):
        return self.pool_relative_accuracy * self.reference_scale

    @property
    def master_seconds(self):
        return 30.0 if self.application == "ks" else 60.0

    @property
    def neural_starts(self):
        return 100 if self.application == "ks" else 30

    @property
    def gradient_updates(self):
        return 300 if self.application == "ks" else 150

    @property
    def posthoc_seconds(self):
        return 60.0 if self.application == "ks" else 300.0

    def manifest(self):
        return dict(asdict(self), epsilon_pool=self.epsilon_pool,
                    master_seconds=self.master_seconds, neural_starts=self.neural_starts,
                    gradient_updates=self.gradient_updates, posthoc_seconds=self.posthoc_seconds,
                    master_absolute_gap_max=self.epsilon_pool / 2,
                    supplementary_evaluations_max=108,
                    supplementary_admissions_max=1 if self.application == "ks" else 3,
                    ks_final_pricing_reserve_seconds=5 if self.application == "ks" else None)


class Deadline:
    """A single monotonic boundary; sub-operations receive this same endpoint."""
    def __init__(self, seconds=600.0, *, clock=time.monotonic, started=None):
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("Invalid online allowance")
        self.clock = clock
        self.started = clock() if started is None else started
        self.ends = self.started + seconds

    def remaining(self):
        return max(0.0, self.ends - self.clock())

    def allocation(self, component_seconds):
        return min(component_seconds, self.remaining())

    def require_time(self, phase):
        if self.clock() >= self.ends:
            raise TimeoutError("Shared online deadline reached before " + phase)

    def timing(self):
        elapsed = self.clock() - self.started
        return dict(online_elapsed_seconds=elapsed, online_limit_seconds=self.ends-self.started,
                    cooperative_overrun_seconds=max(0.0, self.clock()-self.ends))


def audit_allowance(application, native_total_level):
    if not math.isfinite(native_total_level):
        raise ValueError("A finite compatible total-objective level is required")
    if application == "ks":
        return max(1e-8, 1e-8 * max(1.0, abs(native_total_level)))
    if application == "cb":
        return max(1e-5, 1e-4 * max(1.0, abs(native_total_level)))
    raise ValueError("Unknown application")


def ks_global_gap(lower, upper, *, robust_feasible, decision_id, provenance,
                  invariant_failure=False, target=0.001):
    """Stop only on valid compatible full-domain bounds for a named decision.

    A pricing interval width or finite-pool acceptance alone cannot call this
    predicate successfully. Numerical validity is supplied by the original-
    model evaluator's declared contract, rather than inferred from OPTIMAL.
    """
    result = dict(met=False, lower=lower, upper=upper, absolute_gap=None,
                  normalized_gap=None, decision_id=decision_id, provenance=provenance)
    if invariant_failure or not robust_feasible or not decision_id or not provenance:
        return result
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lower, upper)):
        return result
    if upper < lower:
        raise ValueError("Inconsistent full-domain endpoint order")
    width = upper-lower
    normalized = width/max(1.0, abs(upper), abs(lower))
    result.update(met=normalized <= target, absolute_gap=width, normalized_gap=normalized)
    return result


def finite_search_stop(application, *, new_admissions, required_checks_complete,
                       unresolved_required, deadline_expired=False,
                       ks_discrepancy_proved=None):
    if deadline_expired:
        return "budget"
    if new_admissions:
        return None
    if not required_checks_complete or unresolved_required:
        return "pricing_unresolved" if application == "ks" else "search_unresolved"
    if application == "ks" and ks_discrepancy_proved is not True:
        return "pricing_unresolved"
    return "no_new_violation_found_by_search"
