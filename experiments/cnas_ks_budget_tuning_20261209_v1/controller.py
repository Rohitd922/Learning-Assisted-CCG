"""Versioned min/max policy with certified audit contexts, 5 December 2026.

No optimizer, neural model, RNG, or application formulation is embedded here.
Adapters rebuild their ORIGINAL master, return native TOTAL-objective endpoints,
and must invoke the supplied guard immediately before every optimize.  Selector
objectives never enter the application bound ledger.  The archive lives outside
the optimizer.  This is budgeted finite termination, not a convergence theorem.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from collections import deque
from copy import deepcopy
import math
import time
import hashlib
import json
from experiments.cnas_ks_budget_tuning_20261209_v1.policy import ks_global_gap, handoff_diagnostics


@dataclass(frozen=True)
class Endpoint:
    lower: float = -math.inf
    upper: float = math.inf
    feasible: bool | None = None
    provenance: str = ""
    precision: str = "default"
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MasterResult:
    x: tuple
    z: float
    solver_bound: float | None
    delta: float
    eligible: bool
    status: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CoverResult:
    status: str
    selected: tuple = ()
    optimal: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    sense: str
    row_budget: int
    block_cap: int | None
    epsilon_pool: float
    tau_num: float
    variable_budget: int
    max_refinements: int = 1
    accuracy_master_limit: int = 2
    recovery_limit: int = 4
    lower_target: int | None = None

    def __post_init__(self):
        if self.sense not in {"min", "max"}:
            raise ValueError("sense must be min or max")
        if self.row_budget < 1 or self.variable_budget < 1 or (self.block_cap is not None and self.block_cap < 0):
            raise ValueError("invalid capacity")
        if not all(math.isfinite(v) and v >= 0 for v in (self.epsilon_pool, self.tau_num)):
            raise ValueError("invalid numerical tolerances")
        if not 0 <= self.recovery_limit <= 4 or not 0 <= self.max_refinements <= 1 or not 0 <= self.accuracy_master_limit <= 2:
            raise ValueError("invalid finite resource guards")
        if self.lower_target is not None and (type(self.lower_target) is not int
                or self.block_cap is None or not 1 <= self.lower_target <= self.block_cap):
            raise ValueError("lower target must be a positive integer within the fixed hard ceiling")


def _sign(sense):
    return 1 if sense == "min" else -1


def _fits(selected, block_rows, base_rows, row_budget, block_cap, *,
          block_variables=None, base_variables=0, variable_budget=None):
    selected = set(selected)
    return (base_rows + 1 + sum(block_rows[s] for s in selected) <= row_budget
            and (block_cap is None or len(selected) <= block_cap)
            and (variable_budget is None or base_variables + sum(block_variables[s] for s in selected) <= variable_budget))


def separating_ids(endpoints, z, delta, mu, sense):
    """Only proof-direction endpoints create objective edges; unknown != infeasible."""
    objective, feasibility = set(), set()
    for sid, ep in endpoints.items():
        if ep.lower > ep.upper or math.isnan(ep.lower) or math.isnan(ep.upper):
            raise ValueError("inconsistent recourse interval")
        if ep.feasible is False:
            feasibility.add(sid)
        else:
            # A valid one-sided optimization endpoint may prove a violation
            # even if no feasible recourse incumbent was obtained.
            if sense == "min" and ep.lower > z + delta + mu:
                objective.add(sid)
            elif sense == "max" and ep.upper < z - delta - mu:
                objective.add(sid)
    return objective, feasibility


def bound_covers(record, bound, sense, mu):
    # A scalar objective row cannot exclude an infeasible decision at every level.
    if record.get("feasibility_violators"):
        return False
    threshold = record["threshold"]
    return bound > threshold + mu if sense == "min" else bound < threshold - mu


def choose_exchange(active, mandatory, violators, scores, block_rows, base_rows,
                    row_budget, block_cap, *, magnitudes=None, feasibility_violators=(), **dimensions):
    """Largest original violation first, then neural score and exact stable ID."""
    mandatory, active = set(mandatory), set(active)
    if not _fits(mandatory, block_rows, base_rows, row_budget, block_cap, **dimensions):
        return None
    magnitudes = magnitudes or {}
    feasibility_violators = set(feasibility_violators)
    for challenger in sorted(set(violators) - active,
            key=lambda s: (s not in feasibility_violators, -magnitudes.get(s, 0.0), -scores[s], s)):
        selected = active | mandatory | {challenger}
        for retiring in sorted(selected - mandatory - {challenger}, key=lambda s: (scores[s], s)):
            if _fits(selected, block_rows, base_rows, row_budget, block_cap, **dimensions):
                break
            selected.remove(retiring)
        if _fits(selected, block_rows, base_rows, row_budget, block_cap, **dimensions):
            return tuple(sorted(selected))
    return None


def verify_cover(selected, records, mandatory, block_rows, base_rows, row_budget, block_cap, **dimensions):
    selected = set(selected)
    if not selected.issubset(block_rows) or not set(mandatory).issubset(selected):
        return False
    if not _fits(selected, block_rows, base_rows, row_budget, block_cap, **dimensions):
        return False
    return all(r.get("excluded_by_bound", False) or bool(selected.intersection(r["violators"]))
               for r in records)


class MasterBudgetExhausted(RuntimeError):
    """Authoritative native application-master count denied another optimize."""


class ProgressWindow:
    """A fixed-base, same-pool diagnostic; model rebuilds never clear it."""
    def __init__(self, sense, epsilon_pool, tau_num):
        self.sign = _sign(sense)
        self.tau = max(10 * tau_num, 0.01 * epsilon_pool)
        self.numeric = tau_num
        self.records = deque(maxlen=12)
        self.checkpoint = None
        self.flat_rounds = 0
        self.scope = None

    def _improves(self, old, new):
        for before, after in zip(old, new):
            change = after - before
            if (not math.isfinite(before) and math.isfinite(after)
                    or math.isfinite(change) and change > 0 and change >= self.tau):
                return True
        return False

    def observe(self, record):
        scope = (record["pool_version"], record["fingerprint"])
        if scope != self.scope:
            self.records.clear()
            self.checkpoint = None
            self.flat_rounds = 0
            self.scope = scope
        if not record.get("complete", True):
            return None, []
        point = (self.sign * record["bound"], -self.sign * record["best_endpoint"])
        progress = self.checkpoint is None or self._improves(self.checkpoint, point)
        if progress:
            self.checkpoint = point
            self.flat_rounds = 0
        else:
            self.flat_rounds += 1
        key = (record["pool_version"], tuple(record["active"]), tuple(record["x"]))
        trigger, segment = None, []
        previous = list(self.records)
        for i, old in enumerate(previous):
            old_key = (old["pool_version"], tuple(old["active"]), tuple(old["x"]))
            old_point = (self.sign * old["bound"], -self.sign * old["best_endpoint"])
            if (old_key == key and abs(old["z"] - record["z"]) <= self.tau
                    and not self._improves(old_point, point)):
                trigger, segment = "recurrence_suspected", previous[i:] + [record]
                break
        if trigger is None and self.flat_rounds >= 6:
            trigger, segment = "stagnation_suspected", (previous + [record])[-6:]
        self.records.append(deepcopy(record))
        return trigger, deepcopy(segment)


class Controller:
    def __init__(self, adapter, config, mandatory=(), initial_bound=None, clock=time.monotonic):
        self.adapter, self.config, self.clock = adapter, config, clock
        self.mandatory = tuple(sorted(set(mandatory)))
        self.sign = _sign(config.sense)
        self.bound = (-math.inf if config.sense == "min" else math.inf) if initial_bound is None else initial_bound
        if math.isnan(self.bound):
            raise ValueError("initial pool-valid bound cannot be NaN")
        self.fixed_fingerprint = adapter.fingerprint
        self.cache = {}
        self.records, self.evaluated, self.accepted = [], [], []
        self.model_version = 0
        self.window = ProgressWindow(config.sense, config.epsilon_pool, config.tau_num)
        self.times = dict(master=0.0, audit=0.0, ranking=0.0, selector=0.0, rebuild=0.0)
        self.max_rows = self.max_variables = self.exchanges = 0
        self.last_pool = set()
        self.last_pool_version = None
        self.terminal_episodes = {}
        self.active = ()
        self.core_reasons = {sid: "original required core" for sid in self.mandatory}
        self._refined_pairs = set()
        self._accuracy_calls = {}
        self._feasibility_version = 0
        self.bound_updates = []
        self.global_gap = None
        self.band_events = []
        self._band_exchange_failure = None

    def add_required_core(self, sid, reason):
        if not reason:
            raise ValueError("Permanent core membership requires an original feasibility reason")
        if sid in self.mandatory:
            return
        self.mandatory = tuple(sorted(set(self.mandatory) | {sid}))
        self.core_reasons[sid] = reason
        self._feasibility_version += 1

    def _dimensions(self):
        return dict(block_variables=self.adapter.block_variables,
                    base_variables=self.adapter.base_variables,
                    variable_budget=self.config.variable_budget)

    def _fits(self, ids):
        return _fits(ids, self.adapter.block_rows, self.adapter.base_rows,
                     self.config.row_budget, self.config.block_cap, **self._dimensions())

    def _rank(self, x, ids):
        if self.clock() >= self._deadline:
            raise TimeoutError("shared deadline reached before numerical ranking")
        t = self.clock()
        scores = self.adapter.rank(x, ids)
        self.times["ranking"] += self.clock() - t
        if set(scores) != set(ids) or not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("incomplete or nonfinite neural ranking")
        return scores

    def _fill(self, protected, scores, ids):
        a = set(protected)
        target = (len(set(ids)) if self.config.lower_target is None else
                  max(min(self.config.lower_target, len(set(ids))), len(a)))
        for sid in sorted(set(ids) - a, key=lambda s: (-scores[s], s)):
            if len(a) >= target:
                break
            if self._fits(a | {sid}):
                a.add(sid)
        if self.config.lower_target is not None:
            if not a or not self._fits(a) or len(a) < target:
                raise ValueError("Declared operating target cannot fit the original resource budget")
            self.band_events.append(dict(kind="refill", pool_version=self.last_pool_version,
                lower_target=self.config.lower_target, upper_limit=self.config.block_cap,
                pool_size=len(set(ids)), protected_ids=tuple(sorted(protected)),
                retained_input_size=len(set(protected)), clipped_lower_target=min(self.config.lower_target, len(set(ids))),
                effective_fill_target=target,
                active_ids=tuple(sorted(a)), active_count=len(a), minimum_cardinality_claimed=False))
        return tuple(sorted(a))

    def _band_exchange(self, active, violators, scores, ids, obligations, deadline, *,
                       magnitudes=None, feasibility_violators=()):
        """Grow to U; on required retirement compress using all proved obligations."""
        c, a = self.config, self.adapter
        self._band_exchange_failure = None
        if c.lower_target is None:
            return choose_exchange(active, self.mandatory, violators, scores, a.block_rows,
                a.base_rows, c.row_budget, c.block_cap, magnitudes=magnitudes,
                feasibility_violators=feasibility_violators, **self._dimensions())
        mandatory, active = set(self.mandatory), set(active)
        magnitudes = magnitudes or {}
        feasibility_violators = set(feasibility_violators)
        candidates = sorted(set(violators) - active,
            key=lambda sid: (sid not in feasibility_violators, -magnitudes.get(sid, 0.0), -scores[sid], sid))
        if not self._fits(mandatory) or not candidates:
            return None
        challenger = candidates[0]
        expanded = active | mandatory | {challenger}
        if self._fits(expanded):
            self.band_events.append(dict(kind="proved_growth", pool_version=self.last_pool_version,
                lower_target=c.lower_target, upper_limit=c.block_cap, challenger=challenger,
                active_before=tuple(sorted(active)), selected=tuple(sorted(expanded))))
            return tuple(sorted(expanded))
        if obligations:
            # A previous cover is not mandatory. A different cover can protect
            # every old state and ANY original proved witness of the current state.
            t = self.clock(); self._stage = "selector"
            cover, valid, annotated = self._cover(obligations, deadline)
            self.times["selector"] += self.clock() - t
            self._episode_selector_records.append({**asdict(cover), "verified": valid,
                "records": len(obligations), "purpose": "band_compression",
                "rows": sum(a.block_rows[sid] for sid in cover.selected if sid in a.block_rows),
                "covered_by_bound": sum(bool(r["excluded_by_bound"]) for r in annotated)})
            if not valid:
                self._band_exchange_failure = (
                    "capacity_stall" if cover.status == "infeasible" else "recovery_unresolved",
                    "compression_cover_infeasible_for_known_witnesses" if cover.status == "infeasible" else "compression_has_no_verified_cover")
                return None
            protected = set(cover.selected) | mandatory
            proof = dict(records=len(obligations), cover_optimal=cover.optimal,
                         covered_by_bound=sum(bool(r["excluded_by_bound"]) for r in annotated))
        else:
            # Incoming pricing discoveries start a newly frozen pool. Their
            # original proved challenger is protected through the next audit.
            protected = mandatory | {challenger}
            proof = dict(records=0, cover_optimal=False, source="new_pool_proved_challenger")
            if not self._fits(protected):
                return None
        self.band_events.append(dict(kind="compression", pool_version=self.last_pool_version,
            lower_target=c.lower_target, upper_limit=c.block_cap,
            active_before=tuple(sorted(active)), verified_support=tuple(sorted(protected)),
            effective_lower=max(min(c.lower_target, len(set(ids))), len(protected)),
            minimum_cardinality_claimed=False, **proof))
        return tuple(sorted(protected))

    def _evaluate(self, x, ids, deadline, refinement):
        endpoints = {}
        t = self.clock()
        for sid in ids:
            if self.clock() >= deadline:
                break
            key = (x, sid, self.adapter.fingerprint, self.adapter.evaluator_version,
                   getattr(self.adapter, "numerical_precision", "default"))
            ep = self.cache.get(key) if refinement == 0 else None
            sufficient = getattr(self.adapter, "cached_endpoint_sufficient", None)
            if ep is not None and sufficient is not None and not sufficient(ep):
                ep = None
            if ep is None:
                ep = self.adapter.evaluate(x, sid, deadline, refinement=refinement)
                if (ep.lower > ep.upper or math.isnan(ep.lower) or math.isnan(ep.upper)):
                    raise ValueError("invalid recourse endpoint ordering")
                # Preserve the strongest valid interval under repeated refinement.
                old = self.cache.get(key)
                if old is not None:
                    if old.feasible is not None and ep.feasible is not None and old.feasible != ep.feasible:
                        raise ValueError("conflicting original feasibility proofs")
                    feasible = ep.feasible if ep.feasible is not None else old.feasible
                    primal = (old if old.upper <= ep.upper else ep) if self.config.sense == "min" else (old if old.lower >= ep.lower else ep)
                    optimization = (old if old.lower >= ep.lower else ep) if self.config.sense == "min" else (old if old.upper <= ep.upper else ep)
                    def source_metadata(endpoint, key):
                        metadata = endpoint.metadata
                        while key in metadata:
                            metadata = metadata[key]
                        return deepcopy(metadata)
                    ep = Endpoint(max(old.lower, ep.lower), min(old.upper, ep.upper), feasible,
                                  old.provenance + "; " + ep.provenance, ep.precision,
                                  {"original": old.metadata, "refined": ep.metadata,
                                   "primal_endpoint_metadata": source_metadata(primal, "primal_endpoint_metadata"),
                                   "optimization_endpoint_metadata": source_metadata(optimization, "optimization_endpoint_metadata")})
                    if ep.lower > ep.upper:
                        raise ValueError("disjoint recourse intervals")
                self.cache[key] = ep
            endpoints[sid] = ep
        self.times["audit"] += self.clock() - t
        return endpoints

    def _audit_classification(self, result, endpoints, ids):
        c = self.config
        mu = self._result_margin(result)
        def satisfied(ep):
            return ep.feasible is True and (
                ep.upper <= result.z + result.delta if c.sense == "min"
                else ep.lower >= result.z - result.delta)
        def resolved(ep):
            if ep.feasible is False or satisfied(ep):
                return True
            return (ep.lower > result.z + result.delta + mu if c.sense == "min"
                    else ep.upper < result.z - result.delta - mu)
        unresolved = len(endpoints) != len(ids) or any(not resolved(ep) for ep in endpoints.values())
        feasible = len(endpoints) == len(ids) and all(ep.feasible is True for ep in endpoints.values())
        total = (max(ep.upper for ep in endpoints.values()) if c.sense == "min"
                 else min(ep.lower for ep in endpoints.values())) if feasible else None
        if total is not None and not math.isfinite(total):
            total = None
        return feasible and all(satisfied(ep) for ep in endpoints.values()), unresolved, total, resolved

    def _audit(self, result, x, ids, deadline):
        set_context = getattr(self.adapter, "set_audit_context", None)
        clear_context = getattr(self.adapter, "clear_audit_context", None)
        if set_context is not None:
            set_context(result, self.bound, self.config.epsilon_pool)
        try:
            c = self.config
            endpoints = self._evaluate(x, ids, deadline, 0)
            audit_pass, unresolved, total, resolved = self._audit_classification(result, endpoints, ids)
            unknown = [sid for sid in ids if sid not in endpoints or not resolved(endpoints[sid])]
            refine = [sid for sid in unknown if (self._episode_scope, x, sid) not in self._refined_pairs]
            if refine and c.max_refinements and self.clock() < deadline:
                # Only unresolved pairs receive their one allowed tighter attempt.
                for sid in refine:
                    self._refined_pairs.add((self._episode_scope, x, sid))
                endpoints.update(self._evaluate(x, refine, deadline, 1))
            audit_pass, unresolved, total, _ = self._audit_classification(result, endpoints, ids)
            return endpoints, audit_pass, unresolved, total

        finally:
            if clear_context is not None:
                clear_context()

    def _result_margin(self, result):
        margin = result.metadata.get("objective_separation_margin", self.config.tau_num)
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Invalid original objective-space numerical allowance")
        return margin

    def _cover(self, obligations, deadline):
        c, a = self.config, self.adapter
        annotated = deepcopy(obligations)
        for r in annotated:
            r["excluded_by_bound"] = bound_covers(r, self.bound, c.sense, r.get("mu", c.tau_num))
        candidates = tuple(sorted(set(self.mandatory).union(*(set(r["violators"]) for r in annotated))))
        union = set(self.mandatory).union(*(set(r["violators"]) for r in annotated if not r["excluded_by_bound"]))
        if not union:
            # Even row-only exclusion with no permanent core needs a real block.
            fitting = [sid for sid in self.last_pool if self._fits({sid})]
            if fitting:
                union.add(sorted(fitting)[0])
        if c.lower_target is None:
            if verify_cover(union, annotated, self.mandatory, a.block_rows, a.base_rows, c.row_budget, c.block_cap, **self._dimensions()):
                cover = CoverResult("feasible", tuple(sorted(union)), False, {"source": "union_fast_path"})
            else:
                selector = getattr(a, "select_cover", None)
                if selector is None:
                    cover = CoverResult("timeout", metadata={"reason": "selector_unavailable"})
                else:
                    cover = selector(annotated, self.mandatory, candidates, min(deadline, self.clock() + 2.0), c)
        else:
            # Greedy deletion produces only a VERIFIED feasible support, never
            # a claimed minimum. It can avoid a selector call when already small.
            reduced = set(union)
            for sid in sorted(reduced - set(self.mandatory), key=lambda s: (-a.block_rows[s], s)):
                if self.clock() >= deadline:
                    raise TimeoutError("Shared deadline reached during verified cover deletion")
                trial = reduced - {sid}
                # During deletion the union may still exceed U. Only coverage
                # is tested here; all actual resources are verified at the end.
                if trial and set(self.mandatory).issubset(trial) and all(
                        r["excluded_by_bound"] or bool(trial.intersection(r["violators"])) for r in annotated):
                    reduced = trial
            reduced_valid = bool(reduced) and verify_cover(reduced, annotated, self.mandatory,
                a.block_rows, a.base_rows, c.row_budget, c.block_cap, **self._dimensions())
            cover = (CoverResult("feasible", tuple(sorted(reduced)), False,
                {"source": "independently_verified_greedy_deletion", "minimum_cardinality_claimed": False})
                if reduced_valid else CoverResult("timeout", metadata={"reason": "no_verified_greedy_cover"}))
            # When a simple feasible union is larger than the operating target,
            # try the original bounded selector for a smaller verified support.
            # A valid already-known support survives a timeout without incumbent.
            selector = getattr(a, "select_cover", None)
            if (selector is not None and (not reduced_valid
                    or len(cover.selected) > max(c.lower_target, len(self.mandatory)))):
                proposed = selector(annotated, self.mandatory, candidates, min(deadline, self.clock() + 2.0), c)
                proposed_valid = proposed.status in {"feasible", "optimal"} and bool(proposed.selected) and verify_cover(
                    proposed.selected, annotated, self.mandatory, a.block_rows, a.base_rows,
                    c.row_budget, c.block_cap, **self._dimensions())
                if proposed.status == "infeasible" and reduced_valid:
                    raise ValueError("Selector reports infeasibility despite an independently verified cover")
                if proposed_valid and (not reduced_valid or len(proposed.selected) <= len(cover.selected)):
                    cover = proposed
                elif not reduced_valid:
                    cover = proposed
        valid = (cover.status in {"feasible", "optimal"}
                 and verify_cover(cover.selected, annotated, self.mandatory, a.block_rows, a.base_rows,
                                  c.row_budget, c.block_cap, **self._dimensions()) and bool(cover.selected))
        return cover, valid, annotated

    def run_episode(self, pool_ids, pool_version, ranking_x, deadline, *, incoming_violations=None, initial_active=None):
        """Return an explicit invariant/budget outcome, preserving previous records."""
        ids = tuple(sorted(set(pool_ids)))
        scope = (self.adapter.fingerprint, pool_version, ids, self._feasibility_version)
        self._episode_scope = scope
        self._deadline = deadline
        self._accuracy_calls.setdefault(scope, 0)
        if scope in self.terminal_episodes:
            return deepcopy(self.terminal_episodes[scope])
        try:
            outcome = self._run_episode(ids, pool_version, ranking_x, deadline, incoming_violations or {}, initial_active)
            if outcome["status"] not in {"accepted_for_adversary", "required_feasibility_scenario"}:
                self.terminal_episodes[scope] = deepcopy(outcome)
            return outcome
        except MasterBudgetExhausted as exc:
            outcome=dict(status="master_budget_exhausted",detail=str(exc),records=deepcopy(self.records),
                evaluated=deepcopy(self.evaluated),pool_version=pool_version,pool_ids=ids,
                last_accepted=deepcopy(self.accepted[-1]) if self.accepted else None,
                accepted_for_current_pool=bool(self.accepted and self.accepted[-1]['pool_version']==pool_version),
                historical_bound=self.bound,recovery_calls=getattr(self,'_episode_recovery_calls',0),
                selector_records=deepcopy(getattr(self,'_episode_selector_records',[])),
                recovery_records=deepcopy(getattr(self,'_episode_obligations',[])),
                max_rows=self.max_rows,max_variables=self.max_variables,normal_exchanges=self.exchanges,times=deepcopy(self.times))
            self.terminal_episodes[scope]=deepcopy(outcome)
            return outcome
        except (ValueError, ArithmeticError) as exc:
            outcome = dict(status="invariant_violation", detail=str(exc), records=deepcopy(self.records),
                        evaluated=deepcopy(self.evaluated), pool_version=pool_version,
                        last_accepted=deepcopy(self.accepted[-1]) if self.accepted else None,
                        accepted_for_current_pool=False, historical_bound=self.bound,
                        recovery_calls=getattr(self, "_episode_recovery_calls", 0),
                        selector_records=deepcopy(getattr(self, "_episode_selector_records", [])),
                        recovery_records=deepcopy(getattr(self, "_episode_obligations", [])),
                        max_rows=self.max_rows, max_variables=self.max_variables,
                        normal_exchanges=self.exchanges, times=deepcopy(self.times))
            self.terminal_episodes[scope] = deepcopy(outcome)
            return outcome
        except TimeoutError as exc:
            status = "budget" if self.clock() >= deadline else (
                "audit_unresolved" if getattr(self, "_stage", "") == "audit" else "master_unresolved")
            outcome = dict(status=status, detail=str(exc), records=deepcopy(self.records),
                        evaluated=deepcopy(self.evaluated), pool_version=pool_version,
                        last_accepted=deepcopy(self.accepted[-1]) if self.accepted else None,
                        accepted_for_current_pool=False, historical_bound=self.bound,
                        recovery_calls=getattr(self, "_episode_recovery_calls", 0),
                        selector_records=deepcopy(getattr(self, "_episode_selector_records", [])),
                        recovery_records=deepcopy(getattr(self, "_episode_obligations", [])),
                        max_rows=self.max_rows, max_variables=self.max_variables,
                        normal_exchanges=self.exchanges, times=deepcopy(self.times))
            self.terminal_episodes[scope] = deepcopy(outcome)
            return outcome

    def _master_budget_block(self):
        state=self.adapter.master_budget_state()
        if state["total_used"]>=state["total_master_budget"]:
            return "master_budget_exhausted","total_actual_master_limit"
        if state["inner_used"]>=state["inner_master_budget"]:
            return "inner_budget_exhausted","invocation_actual_master_limit"
        return None

    def _check_global_gap(self):
        callback = getattr(self.adapter, "check_global_gap", None)
        if self.config.sense != "min" or callback is None:
            return False
        evidence = callback(self.bound)
        if evidence:
            checked = ks_global_gap(self.bound, evidence.get("upper"),
                robust_feasible=evidence.get("robust_feasible") is True,
                decision_id=evidence.get("decision_id"), provenance=evidence.get("provenance"))
            if evidence.get("met") and not checked["met"]:
                raise ValueError("Claimed global stop lacks valid ordered endpoints, feasibility, or accuracy")
            if checked["met"]:
                self.global_gap = dict(deepcopy(evidence), **checked)
                return True
        return False

    def _run_episode(self, pool_ids, pool_version, ranking_x, deadline, incoming_violations, initial_active):
        c, a = self.config, self.adapter
        if a.fingerprint != self.fixed_fingerprint:
            raise ValueError("fixed base/problem/objective fingerprint changed; historical bounds invalid")
        a.begin_master_invocation()
        ids = tuple(sorted(set(pool_ids)))
        pool_fingerprint = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if not ids or not self.last_pool.issubset(ids):
            raise ValueError("archive must be nonempty and grow monotonically")
        if self.last_pool and set(ids) != self.last_pool and pool_version == self.last_pool_version:
            raise ValueError("changed archive requires a new pool version")
        self.last_pool = set(ids)
        self.last_pool_version = pool_version
        if not set(self.mandatory).issubset(ids):
            raise ValueError("mandatory scenario missing from archive")
        rows = a.block_rows
        if set(ids) - set(a.block_variables) or a.base_variables < 0:
            raise ValueError("Original variable accounting is incomplete")
        if any(sid not in ids or not math.isfinite(value) or value <= 0 for sid, value in incoming_violations.items()):
            raise ValueError("Incoming challenger lacks a positive original-model violation")
        recovery_calls = 0
        self._episode_recovery_calls = 0
        selector_records, obligations, episode_records = [], [], []
        self._episode_selector_records = selector_records
        self._episode_obligations = obligations
        recovering, protected = False, ()
        best = math.inf if c.sense == "min" else -math.inf
        master_refinement = 0
        accuracy_pending = False
        initial_ranking_pending = initial_active is not None and not self.active
        previous_solved_active = set()
        previous_record_times = deepcopy(self.times)
        status, detail = "budget", None
        if self._check_global_gap():
            status, detail, active = "valid_full_domain_gap", deepcopy(self.global_gap), ()
        elif not self._fits(self.mandatory):
            status = "capacity_blocked"
            active = ()
        elif self.clock() >= deadline:
            active = ()
        else:
            scores = self._rank(ranking_x, ids) if initial_active is None else {}
            if not self.active:
                if initial_active is not None:
                    active = tuple(sorted(set(initial_active) | set(self.mandatory)))
                    if not set(active).issubset(ids) or not active or not self._fits(active):
                        raise ValueError("Original preliminary master is outside the declared archive/cap")
                    if c.lower_target is not None:
                        self.band_events.append(dict(kind="original_preliminary_initialization_exception",
                            lower_target=c.lower_target, upper_limit=c.block_cap,
                            active_ids=active, active_count=len(active), pool_version=pool_version))
                else:
                    active = self._fill(self.mandatory, scores, ids)
            else:
                if initial_active is not None:
                    raise ValueError("Original preliminary master can be specified only before the first solve")
                active = tuple(sorted(set(self.active) | set(self.mandatory)))
                removable = sorted(set(active)-set(self.mandatory), key=lambda sid: (scores[sid], sid))
                selected = set(active)
                for sid in removable:
                    if self._fits(selected):
                        break
                    selected.remove(sid)
                active = tuple(sorted(selected))
                if incoming_violations:
                    proposed = self._band_exchange(active, incoming_violations, scores, ids,
                        [], deadline, magnitudes=incoming_violations)
                    if proposed is None:
                        return dict(status="capacity_blocked", detail="incoming_challenger_cannot_fit_core",
                                    historical_bound=self.bound, last_accepted=deepcopy(self.accepted[-1]) if self.accepted else None,
                                    accepted_for_current_pool=False, records=[], evaluated=[],
                                    pool_version=pool_version, pool_ids=ids, recovery_calls=0,
                                    accuracy_master_calls=self._accuracy_calls[self._episode_scope],
                                    selector_records=[], recovery_records=[], max_rows=self.max_rows,
                                    max_variables=self.max_variables, normal_exchanges=self.exchanges,
                                    times=deepcopy(self.times), core_reasons=deepcopy(self.core_reasons),
                                    active_ids=self.active)
                    active = self._fill(proposed, scores, ids)
                elif c.lower_target is not None:
                    active = self._fill(active, scores, ids)
            while self.clock() < deadline:
                blocked=self._master_budget_block()
                if blocked:
                    status,detail=blocked;break
                self.active = tuple(active)
                if recovering:
                    if recovery_calls >= c.recovery_limit:
                        status = "recovery_limit"
                        break
                    if not accuracy_pending:
                        t = self.clock()
                        self._stage = "selector"
                        cover, valid, annotated = self._cover(obligations, deadline)
                        self.times["selector"] += self.clock() - t
                        selector_records.append({**asdict(cover), "verified": valid, "records": len(obligations),
                                                 "rows": sum(rows[s] for s in cover.selected if s in rows),
                                                 "covered_by_bound": sum(r["excluded_by_bound"] for r in annotated)})
                        if not valid:
                            status = "capacity_stall" if cover.status == "infeasible" else "recovery_unresolved"
                            detail = "cover_infeasible_for_known_witnesses" if cover.status == "infeasible" else "no_verified_cover"
                            break
                        protected = tuple(cover.selected)
                        scores = self._rank(ranking_x, ids)
                        active = self._fill(set(self.mandatory) | set(protected), scores, ids)
                if self.clock() >= deadline:
                    status = "budget"
                    break
                if not active:
                    status, detail = "capacity_blocked", "no_nonempty_original_block_set_fits"
                    break
                if accuracy_pending:
                    if self._accuracy_calls[self._episode_scope] >= c.accuracy_master_limit:
                        status,detail='native_quality_unresolved','native_0125_relative_gap_accuracy_allowance_exhausted'
                        break
                    self._accuracy_calls[self._episode_scope] += 1
                self.active = tuple(active)
                self.model_version += 1
                refine_master = getattr(a, "set_master_refinement", None)
                if refine_master is not None:
                    refine_master(master_refinement)
                installed_bound = self.bound
                guarded = []
                def guard(actual_rows, variables, kinds):
                    if self.clock() >= deadline:
                        raise TimeoutError("shared deadline reached before master optimize")
                    expected = a.base_rows + sum(rows[s] for s in active)
                    expected_variables = a.base_variables + sum(a.block_variables[s] for s in active)
                    if (not set(kinds).issubset({"base", "scenario", "bound"})
                        or actual_rows != expected + int(math.isfinite(installed_bound))
                        or expected + 1 > c.row_budget
                        or variables != expected_variables or variables > c.variable_budget
                        or not self._fits(active)):
                        raise ValueError("original-master explicit row/variable/count invariant violated")
                    guarded.append((actual_rows, variables))
                    self.max_rows = max(self.max_rows, actual_rows)
                    self.max_variables = max(self.max_variables, variables)
                if recovering:
                    # Increment BEFORE every recovery application optimize, including refinements.
                    recovery_calls += 1
                    self._episode_recovery_calls = recovery_calls
                t = self.clock()
                self._stage = "master"
                result = a.solve(active, installed_bound, deadline, guard)
                rebuilt = result.metadata.get("rebuild_seconds", 0.0)
                self.times["master"] += max(0.0, self.clock() - t - rebuilt)
                self.times["rebuild"] += rebuilt
                if len(guarded) != 1:
                    raise ValueError("adapter must guard exactly one optimize per solve call")
                if result.solver_bound is not None and math.isnan(result.solver_bound):
                    raise ValueError("solver returned NaN objective bound")
                if result.x and math.isfinite(result.z):
                    x = tuple(a.validate_decision(result.x))
                    proposed = self.bound if result.solver_bound is None else self.sign * max(
                        self.sign * self.bound, self.sign * result.solver_bound)
                    if result.eligible and self.sign * (proposed - result.z) > c.tau_num:
                        raise ValueError("master incumbent and pool-valid bound have inconsistent ordering")
                if result.solver_bound is not None and math.isfinite(result.solver_bound):
                    self.bound = self.sign * max(self.sign * self.bound, self.sign * result.solver_bound)
                self.bound_updates.append(dict(pool_version=pool_version, model_version=self.model_version,
                    active=active, installed_bound=installed_bound, raw_metadata=deepcopy(result.metadata),
                    conservative_fresh_bound=result.solver_bound, updated_historical_bound=self.bound,
                    solver_status=result.status, rows=guarded[0][0], variables=guarded[0][1]))
                if self._check_global_gap():
                    status, detail = "valid_full_domain_gap", deepcopy(self.global_gap)
                    break
                required = result.metadata.get("required_feasibility_scenario")
                if required is not None:
                    status, detail = "required_feasibility_scenario", deepcopy(required)
                    break
                if not result.x or not math.isfinite(result.z):
                    status = "budget" if self.clock() >= deadline else "master_unresolved"
                    break
                if not math.isfinite(result.delta) or result.delta < 0:
                    raise ValueError("invalid native audit allowance")
                self._stage = "audit"
                native_result = result
                endpoints, audit_pass, unresolved, total = self._audit(result, x, ids, deadline)
                mu = self._result_margin(result)
                objective, infeasible = separating_ids(endpoints, result.z, result.delta, mu, c.sense)
                witnesses = objective | infeasible
                if result.eligible and witnesses.intersection(active):
                    status, detail = "invariant_violation", "installed_original_block_separates_current_state"
                elif result.eligible and any(tuple(r["x"]) == x and
                         self.sign * result.z <= self.sign * r["threshold"]
                         for r in obligations if set(active).intersection(r["violators"]) or
                         bound_covers(r, installed_bound, c.sense, r.get("mu", c.tau_num))):
                    status, detail = "invariant_violation", "covered_forbidden_pair_returned"
                elif result.eligible and any(tuple(r["x"]) == x and r.get("feasibility_violators") for r in obligations
                         if set(active).intersection(r["feasibility_violators"])):
                    status, detail = "invariant_violation", "covered_infeasible_decision_returned"
                else:
                    status = "evaluated"
                complete = len(endpoints) == len(ids) and not unresolved
                if total is not None and math.isfinite(total):
                    best = self.sign * min(self.sign * best, self.sign * total)
                gap = None if total is None else self.sign * (total - self.bound)
                if gap is not None and gap < -c.tau_num:
                    status, detail = "invariant_violation", "materially_inconsistent_bound_order"
                model_fingerprint = hashlib.sha256(repr((a.fingerprint, active, installed_bound)).encode()).hexdigest()
                record = dict(pool_version=pool_version, pool_ids=ids, pool_fingerprint=pool_fingerprint,
                    fingerprint=a.fingerprint, model_version=self.model_version, model_fingerprint=model_fingerprint,
                    active=active, x=x, z=result.z, installed_bound=installed_bound,
                    current_solver_bound=result.solver_bound, bound=self.bound, endpoint=total,
                    best_endpoint=best, gap=gap, delta=result.delta, mu=mu,
                    epsilon_pool=c.epsilon_pool, threshold=result.z + self.sign * result.delta,
                    violators=tuple(sorted(witnesses)), objective_violators=tuple(sorted(objective)),
                    feasibility_violators=tuple(sorted(infeasible)),
                    endpoints={sid: asdict(ep) for sid, ep in endpoints.items()},
                    complete=complete and not unresolved, audit_pass=audit_pass, eligible=result.eligible,
                    solver_status=result.status, status=status, rows=guarded[0][0], variables=guarded[0][1],
                    entering=tuple(sorted(set(active) - previous_solved_active)),
                    leaving=tuple(sorted(previous_solved_active - set(active))),
                    component_seconds={key: self.times[key] - previous_record_times[key] for key in self.times},
                    times=deepcopy(self.times), metadata=deepcopy(result.metadata),
                    raw_native_level=native_result.z, raw_native_delta=native_result.delta,
                    raw_native_eligible=native_result.eligible,
                    raw_native_actual_objective=native_result.metadata.get("actual_objective"),
                    primal_level_source="original_solver_primal")
                record["accuracy_master_calls"] = self._accuracy_calls[self._episode_scope]
                record['native_master_primal_validated']=result.metadata.get('validated_primal')
                record['native_master_quality_adequate']=result.metadata.get('master_comparison_quality_adequate')
                record['master_solve_reason']='native_relative_gap_quality_refinement' if accuracy_pending else 'original_master_correction'
                record.update(handoff_diagnostics(gap,c.epsilon_pool,mu,complete=complete,
                    audit_pass=audit_pass,eligible=result.eligible))
                record["phase"] = "original_preliminary_ranking_master" if initial_ranking_pending else "fixed_pool_correction"
                self.records.append(deepcopy(record)); episode_records.append(deepcopy(record))
                previous_solved_active = set(active)
                previous_record_times = deepcopy(self.times)
                if complete and total is not None:
                    self.evaluated.append(deepcopy(record))
                if status == "invariant_violation":
                    break
                if initial_ranking_pending:
                    # The original KS path always ranks at its preliminary
                    # master's validated decision and then solves the ranked
                    # master. The preliminary solve cannot bypass that handoff.
                    if not complete or unresolved:
                        status = "budget" if self.clock() >= deadline else "audit_unresolved"
                        break
                    if not result.eligible:
                        status = ('native_quality_unresolved' if result.metadata.get('master_comparison_quality_adequate') is False
                                  else 'native_primal_unresolved')
                        break
                    if c.lower_target is not None and witnesses:
                        # Initialization is exempt only from the numeric L
                        # target, never from retaining a proved bad-state edge.
                        obligations.append(deepcopy(record))
                    self.window.observe(record)
                    scores = self._rank(x, ids)
                    active = self._fill(set(active) | set(self.mandatory), scores, ids)
                    ranking_x = x
                    initial_ranking_pending = False
                    continue
                # Acceptance precedes every recurrence/stagnation recovery check.
                if complete and not unresolved and audit_pass and result.eligible:
                    status = "accepted_for_adversary"
                    accepted = deepcopy(record)
                    accepted["status"] = status
                    self.accepted.append(accepted)
                    break
                blocked=self._master_budget_block()
                if blocked:
                    status,detail=blocked;break
                ranking_x = x
                if not complete or unresolved:
                    status = "budget" if self.clock() >= deadline else "audit_unresolved"
                    break
                trigger, segment = self.window.observe(record)
                if c.lower_target is not None and witnesses:
                    obligations.append(deepcopy(record))
                if recovering:
                    if witnesses:
                        if c.lower_target is None:
                            obligations.append(deepcopy(record))
                        master_refinement = 0
                        accuracy_pending = False
                    elif recovery_calls >= c.recovery_limit:
                        status = "recovery_limit"
                        break
                    elif result.metadata.get('master_comparison_quality_adequate') is not False:
                        status,detail='native_primal_unresolved','original_native_primal_not_validated'
                        break
                    else:
                        master_refinement += 1
                        accuracy_pending = True
                    # Re-solving the bound in recovery still consumes an optimize allowance.
                    continue
                if trigger and witnesses:
                    # The twelve-state window detects recurrence; it must not
                    # discard older proved obligations from this frozen pool.
                    obligations = [deepcopy(r) for r in episode_records if r["violators"]]
                    self._episode_obligations = obligations
                    if not obligations:
                        status = "unresolved_strengthening"
                        break
                    recovering = True
                    episode_records[-1]["diagnostic"] = trigger
                    self.records[-1]["diagnostic"] = trigger
                    continue
                if not witnesses:
                    if result.metadata.get('master_comparison_quality_adequate') is not False:
                        status,detail='native_primal_unresolved','original_native_primal_not_validated'
                        break
                    if self._accuracy_calls[self._episode_scope] >= c.accuracy_master_limit:
                        status,detail='native_quality_unresolved','native_0125_relative_gap_accuracy_allowance_exhausted'
                        break
                    master_refinement += 1
                    accuracy_pending = True
                    continue
                scores = self._rank(x, ids)
                next_active = self._band_exchange(active, witnesses, scores, ids,
                    obligations, deadline,
                    magnitudes={sid: self.sign*((endpoints[sid].lower if c.sense == "min" else endpoints[sid].upper)-result.z)
                                for sid in objective}, feasibility_violators=infeasible)
                if next_active is None:
                    status, detail = self._band_exchange_failure or ("capacity_blocked", "proved_challenger_cannot_fit_required_support")
                    break
                episode_records[-1]["next_entering"] = tuple(sorted(set(next_active) - set(active)))
                episode_records[-1]["next_leaving"] = tuple(sorted(set(active) - set(next_active)))
                self.records[-1].update(next_entering=episode_records[-1]["next_entering"], next_leaving=episode_records[-1]["next_leaving"])
                self.exchanges += 1
                master_refinement = 0
                accuracy_pending = False
                active = self._fill(set(next_active), scores, ids)
        if status == "evaluated":
            status = "budget"
        return dict(status=status, detail=detail, pool_version=pool_version, pool_ids=ids,
                    historical_bound=self.bound, records=deepcopy(episode_records),
                    evaluated=[deepcopy(r) for r in self.evaluated if r["pool_version"] == pool_version],
                    last_accepted=deepcopy(self.accepted[-1]) if self.accepted else None,
                    accepted_for_current_pool=bool(self.accepted and self.accepted[-1]["pool_version"] == pool_version),
                    recovery_calls=recovery_calls, recovery_records=deepcopy(obligations),
                    accuracy_master_calls=self._accuracy_calls[self._episode_scope],
                    active_ids=self.active, core_reasons=deepcopy(self.core_reasons),
                    selector_records=selector_records, max_rows=self.max_rows,
                    max_variables=self.max_variables, normal_exchanges=self.exchanges, times=deepcopy(self.times),
                    bound_updates=deepcopy(self.bound_updates), global_gap=deepcopy(self.global_gap))
