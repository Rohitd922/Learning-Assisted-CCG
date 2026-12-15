"""Versioned CB implementation of the single calibrated CNAS-CCG algorithm.

The original V22 builder, original fixed-x recourse and unchanged neural search
are loaded lazily. Historical drivers and defaults are deliberately untouched.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from .repaired_contract_20261205_v3 import (
    CalibratedCapitalSettings, audit_allowance, canonical_binary,
    checked_recourse_witness, exact_scenario_id, exact_sum_selected,
    frozen_scale, revenue_verdict, select_admissions,exact_recourse_diagnostics,exact_joint_budget_cover,
)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class CalibratedCapitalAdapter:
    evaluator_version = "cb_original_total_revenue_predicate_witness_20261205_v5"
    numerical_precision = "float64 original coefficients; exact rational primal sums; declared solver-bound tolerances"

    def __init__(self, instance, surrogate, settings, *, archived_scale=None,
                 recourse_solver=None, builder_factory=None, ranker=None, clock=time.perf_counter):
        instance.validate()
        if np.any(instance.phi < 0) or np.any(instance.psi < 0):
            raise ValueError("nonnegative affine sensitivities required for original worst-corner check")
        self.instance, self.surrogate, self.settings, self.clock = instance, surrogate, settings, clock
        payload = {key: value.tolist() if isinstance(value, np.ndarray) else value
                   for key, value in vars(instance).items()}
        payload.update(domain="original binary first/second stages; no loans; [-1,1]^4",
                       objective="MAX first-stage revenue plus discounted recourse revenue")
        self.fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
        self.archive, self.provenance, self.block_rows, self.block_variables = {}, {}, {}, {}
        self.base_variables = instance.n_items+1
        # Count explicit affine rows AND finite bounds/domain declarations.
        # x: n lower + n upper + n binary domains; original theta: one LB0.
        self.base_rows = 3*instance.n_items+1
        self.core_reasons = {}
        self.optimize_log, self.recourse_log, self.search_records, self.dedup_log = [], [], [], []
        self.master_refinement, self.pool_version = 0, 1
        self.last_x = None
        self.pending_feasibility_point = None
        self._cache, self._refined_pairs = {}, set()
        self._runtime_context, self._represented_actions = None, {}
        self._runtime_base_attempts=set()
        self.acceleration_log, self.acceleration_counters = [], {}
        self._recourse_solver, self._builder_factory, self._ranker = recourse_solver, builder_factory, ranker
        upper = np.abs(instance.r_bar)*(1+0.5*np.abs(instance.psi).sum(axis=1))
        self.scale_record = frozen_scale(upper, instance.k, archived_scale)
        self.reference_scale = self.scale_record["value"]
        self.epsilon_pool = 0.001*self.reference_scale
        coefficient_sum = (1+abs(instance.k))*float(upper.sum())
        self.tau_num = (settings.feasibility_tolerance + settings.integrality_tolerance*coefficient_sum
                        + 64*np.finfo(float).eps*(1+coefficient_sum))
        self.variable_budget = self.base_variables+settings.block_capacity*instance.n_items
        self.row_budget = self.base_rows+1+settings.block_capacity*(4*instance.n_items+2)

    def point(self, coordinates):
        values = self.instance.validate_xi(coordinates).copy()
        values[values == 0] = 0.0
        return values

    def scenario_id(self, coordinates):
        return exact_scenario_id(self.fingerprint, self.point(coordinates))

    def add(self, coordinates, provenance):
        point = self.point(coordinates)
        sid = exact_scenario_id(self.fingerprint, point)
        fresh = sid not in self.archive
        if fresh:
            point.setflags(write=False)
            self.archive[sid] = point
            self.block_rows[sid] = 4*self.instance.n_items+2
            self.block_variables[sid] = self.instance.n_items
            self.provenance[sid] = []
        self.provenance[sid].append(deepcopy(provenance))
        return sid, fresh

    def rank(self, x, ids):
        if self.clock() >= self.deadline:
            raise TimeoutError("online deadline before fixed-x neural ranking")
        ranker = self._ranker
        if ranker is None:
            from .v21_learned_active_master_solver import _rank_pool_once
            ranker = _rank_pool_once
        values, _ = ranker(self.surrogate, x, [self.archive[sid] for sid in ids])
        return dict(zip(ids, values))

    def validate_decision(self, x):
        return canonical_binary(x, self.instance.n_items, self.settings.integrality_tolerance)

    def robust_feasibility(self, x):
        # phi>=0 and x>=0 imply the original worst-budget corner is +1.
        corner = np.ones(self.instance.xi_dim)
        total = exact_sum_selected(self.instance.costs(corner), x)
        slack = Fraction.from_float(float(self.instance.budget))-total
        return dict(feasible=slack >= 0, worst_cost=float(total), budget=float(self.instance.budget),
                    slack=float(slack), corner=corner.tolist(), exact_binary_coefficient_check=True)

    def set_master_refinement(self, level):
        self.master_refinement = int(level)

    def solve(self, active, bound, deadline, guard):
        from experiments.cnas_runtime_20261205_v5.controller import MasterResult
        import gurobipy as gp
        from gurobipy import GRB
        from .problem import valid_objective_bound_status
        factory = self._builder_factory
        if factory is None:
            from .v22_persistent_master_solver import PersistentCapitalMaster
            factory = PersistentCapitalMaster
        if self.clock() >= deadline:
            raise TimeoutError("online deadline before original-master construction")
        begun = self.clock()
        relative = self.settings.master_relative_gap if not self.master_refinement else 0.0
        absolute = self.epsilon_pool/2 * 0.1**self.master_refinement
        native_settings = SimpleNamespace(master_relative_gap=relative, master_absolute_gap=absolute)
        master = factory(self.instance, native_settings)
        model = master.model
        log = dict(model_version=len(self.optimize_log)+1, active=tuple(active),
                   installed_bound=bound, model_fingerprint=hashlib.sha256(repr((self.fingerprint, tuple(active), bound)).encode()).hexdigest(),
                   bound_scope="F(A,H_old), original fixed domain; MAX total revenue", threads=1,
                   native_to_total="identity; theta already includes first-stage revenue", seed=0)
        self.optimize_log.append(log)
        try:
            model.Params.Threads = 1
            model.Params.Seed = 0
            model.Params.MIPGap = relative
            model.Params.MIPGapAbs = absolute
            model.Params.FeasibilityTol = self.settings.feasibility_tolerance
            model.Params.IntFeasTol = self.settings.integrality_tolerance
            # Existing accuracy-only solves also disable presolve cancellation
            # and request stronger native numerical care. The returned native
            # theta must itself pass the unchanged primal and archive audits.
            model.Params.NumericFocus = 3 if self.master_refinement else 0
            model.Params.Presolve = 0 if self.master_refinement else -1
            for sid in active:
                if not master.add_scenario(self.archive[sid], archive_id=sid):
                    raise ValueError("invariant_violation: exact archived block suppressed by builder")
            row = None
            if math.isfinite(bound):
                row = model.addConstr(master.theta <= bound, name="calibrated_historical_total_revenue_ceiling")
            if self.last_x is not None:
                master.x.Start = np.asarray(self.last_x, dtype=float)
            model.update()
            unexpected = {name: int(getattr(model, name)) for name in
                          ("NumQConstrs", "NumGenConstrs", "NumSOS", "NumQNZs") if int(getattr(model, name))}
            if unexpected:
                raise ValueError("invariant_violation: unaccounted original-master constraint types " + repr(unexpected))
            expected_rows = len(active)*(self.instance.n_items+2)+int(row is not None)
            expected_vars = self.base_variables+len(active)*self.instance.n_items
            if model.NumConstrs != expected_rows or model.NumVars != expected_vars:
                raise ValueError("invariant_violation: original-builder dimensions changed")
            variables = model.getVars()
            if any(var.VType not in {GRB.CONTINUOUS,GRB.BINARY} for var in variables):
                raise ValueError("invariant_violation: unknown explicit variable-domain type")
            binary_domains = sum(var.VType == GRB.BINARY for var in variables)
            finite_lowers = sum(var.LB > -GRB.INFINITY for var in variables)
            finite_uppers = sum(var.UB < GRB.INFINITY for var in variables)
            if (binary_domains != self.instance.n_items*(1+len(active))
                    or finite_lowers != model.NumVars or finite_uppers != model.NumVars-1):
                raise ValueError("invariant_violation: original variable bounds/domains changed")
            total_entries = model.NumConstrs+binary_domains+finite_lowers+finite_uppers
            expected_entries = self.base_rows+len(active)*(4*self.instance.n_items+2)+int(row is not None)
            if total_entries != expected_entries:
                raise ValueError("invariant_violation: unaccounted explicit constraint entries")
            if row is not None:
                expression = model.getRow(row)
                if (row.Sense != "<" or row.RHS != bound or expression.size() != 1
                        or expression.getCoeff(0) != 1 or not expression.getVar(0).sameAs(master.theta)):
                    raise ValueError("invariant_violation: total-revenue retained bound row changed")
            rebuild = self.clock()-begun
            remaining = deadline-self.clock()
            if remaining <= 0:
                raise TimeoutError("online deadline consumed by original-master construction")
            model.Params.TimeLimit = min(self.settings.master_time_limit_sec, remaining)
            log.update(rows=int(total_entries), affine_rows=int(model.NumConstrs), variables=int(model.NumVars),
                       total_explicit_constraint_entries=int(total_entries), binary_domains=int(binary_domains),
                       finite_variable_lower_bounds=int(finite_lowers), finite_variable_upper_bounds=int(finite_uppers),
                       reserved_rows=self.base_rows+1+len(active)*(4*self.instance.n_items+2), rebuild_seconds=rebuild,
                       configured_relative_gap=relative, configured_absolute_gap=absolute,
                       configured_solver_feasibility_tolerance=float(model.Params.FeasibilityTol),
                       configured_solver_integrality_tolerance=float(model.Params.IntFeasTol),
                       configured_solver_numeric_focus=int(model.Params.NumericFocus),
                       configured_solver_presolve=int(model.Params.Presolve),
                       master_accuracy_refinement=self.master_refinement,
                       bound_row=dict(present=row is not None, sense="<=", rhs=bound if row is not None else None,
                                      variable="theta_total_revenue", first_stage_included=True))
            guard(total_entries, model.NumVars, {"base", "scenario", "bound"})
            # The explicit original builder is unchanged. Exact budget covers
            # are solver-internal redundant lazy cuts, with independent proofs.
            # Their use and actual before/after matrix dimensions are logged.
            native_x_variables=list(master.x.tolist())
            native_y_variables={sid:[model.getVarByName(f"y_{index}[{j}]")
                for j in range(self.instance.n_items)] for index,sid in enumerate(active)}
            callback_covers=[];callback_repeats={};callback_failures=[]
            def exact_budget_callback(native_model,where):
                if where!=GRB.Callback.MIPSOL:return
                context={}
                try:
                    raw_callback_x=tuple(float(v) for v in native_model.cbGetSolution(native_x_variables))
                    context["raw_x"]=raw_callback_x
                    callback_x=canonical_binary(raw_callback_x,self.instance.n_items,self.settings.integrality_tolerance)
                    for sid in active:
                        raw_callback_y=tuple(float(v) for v in native_model.cbGetSolution(native_y_variables[sid]))
                        context.update(scenario_id=sid,raw_y=raw_callback_y)
                        callback_y=canonical_binary(raw_callback_y,self.instance.n_items,self.settings.integrality_tolerance)
                        point=self.archive[sid];costs=self.instance.costs(point)
                        proof=exact_joint_budget_cover(costs,self.instance.budget,callback_x,callback_y)
                        if proof is None:continue
                        key=(sid,tuple(proof["support"]))
                        callback_repeats[key]=callback_repeats.get(key,0)+1
                        support=proof["support"]
                        native_model.cbLazy(gp.quicksum(native_x_variables[j]+native_y_variables[sid][j]
                            for j in support)<=proof["rhs"])
                        callback_covers.append(dict(proof,scenario_id=sid,xi=point.tolist(),
                            raw_x=raw_callback_x,raw_y=raw_callback_y,
                            native_candidate_theta=float(native_model.cbGetSolution(master.theta)),
                            repeated_support_count=callback_repeats[key],
                            destination="Gurobi internal redundant lazy cut; no explicit matrix row or variable"))
                    if self.clock()>=deadline:native_model.terminate()
                except BaseException as exc:
                    callback_failures.append(dict(type=type(exc).__name__,message=str(exc),**context))
                    native_model.terminate()
            model.Params.LazyConstraints=1
            optimize_started = self.clock()
            model.optimize(exact_budget_callback)
            log["optimize_seconds"] = self.clock()-optimize_started
            log.update(exact_internal_budget_covers=callback_covers,
                internal_budget_cover_callback_failures=callback_failures,
                explicit_affine_rows_before=int(expected_rows),explicit_affine_rows_after=int(model.NumConstrs),
                explicit_variables_before=int(expected_vars),explicit_variables_after=int(model.NumVars),
                original_feasible_set_preserved_by_exact_cover_proofs=True)
            if model.NumConstrs!=expected_rows or model.NumVars!=expected_vars:
                raise ValueError("invariant_violation: internal numerical cuts changed explicit original-master size")
            if callback_failures:
                log["precision_unresolved"]=True
            status = int(model.Status)
            raw_bound = float(model.ObjBound) if valid_objective_bound_status(status) else None
            conservative = (math.nextafter(raw_bound+self.tau_num, math.inf)
                            if raw_bound is not None and math.isfinite(raw_bound) else None)
            log.update(solver_status=status, raw_solver_bound=raw_bound, conservative_solver_bound=conservative,
                       bound_margin=self.tau_num, solver_has_incumbent=model.SolCount > 0)
            if callback_failures:
                return MasterResult((),math.nan,conservative,0.,False,str(status),deepcopy(log))
            if model.SolCount <= 0:
                return MasterResult((), math.nan, conservative, 0.0, False, str(status), deepcopy(log))
            raw_x = tuple(float(v) for v in master.x.X)
            x = self.validate_decision(raw_x)
            z = float(master.theta.X)
            log.update(raw_x=raw_x, canonical_x=x, native_level=z, total_level=z,
                       actual_objective=float(model.ObjVal), achieved_relative_gap=float(model.MIPGap),
                       raw_solver_primal_objective=float(model.ObjVal), original_native_level=z,
                       achieved_absolute_gap=(None if raw_bound is None else raw_bound-float(model.ObjVal)),
                       x_integrality_residual=max(abs(a-b) for a,b in zip(raw_x,x)))
            # The original nominal master can be solved before any robust
            # corner is installed. This check needs canonical x, not a valid
            # hypograph level or the solver's represented recourse actions.
            feasibility = self.robust_feasibility(x)
            log["robust_first_stage"] = feasibility
            if not feasibility["feasible"]:
                corner = self.point(feasibility["corner"])
                corner_id = self.scenario_id(corner)
                if corner_id in active:
                    log.update(primal_validated=False, primal_failure="canonical robust budget unresolved",
                               canonical_x_validated=True, canonical_native_primal_invalid=True)
                    return MasterResult(x,z,conservative,audit_allowance(z),False,str(status),deepcopy(log))
                self.pending_feasibility_point=corner
                log["required_feasibility_scenario"]=dict(scenario_id=corner_id,xi=corner.tolist(),
                    reason="original analytic worst-first-stage-budget corner",check=feasibility)
                return MasterResult(x,z,conservative,audit_allowance(z),False,str(status),deepcopy(log))
            # Reconstruct every represented primal action at canonical x. A
            # solver status or rounded x alone does not validate the incumbent.
            witnesses,candidate_actions = {},{}
            try:
                for index, sid in enumerate(active):
                    raw_y = tuple(float(model.getVarByName(f"y_{index}[{j}]").X) for j in range(self.instance.n_items))
                    candidate_actions[sid]=dict(raw_y=raw_y,canonical_x=x,xi=self.archive[sid].tolist())
                    y = canonical_binary(raw_y, self.instance.n_items, self.settings.integrality_tolerance)
                    point = self.archive[sid]
                    candidate_actions[sid]["canonical_y"]=list(y)
                    candidate_actions[sid]["original_action_check"]=exact_recourse_diagnostics(
                        self.instance.costs(point),self.instance.revenues(point),self.instance.budget,self.instance.k,x,y)
                    witness = checked_recourse_witness(self.instance.costs(point), self.instance.revenues(point),
                                                       self.instance.budget, self.instance.k, x, y)
                    residual = z-witness["outward_primal_lower"]
                    if residual > self.tau_num:
                        raise ValueError("canonical represented original objective row exceeds declared allowance")
                    witnesses[sid] = dict(witness,y=list(y),raw_y=raw_y,objective_row_residual=residual)
                if math.isfinite(bound) and z-bound > self.tau_num:
                    raise ValueError("canonical incumbent violates installed retained objective row")
            except ValueError as exc:
                log.update(primal_validated=False, primal_failure=str(exc), represented_witnesses=witnesses,
                           represented_candidate_actions=candidate_actions,
                           canonical_x_validated=True,canonical_native_primal_invalid=True)
                # Preserve the original native level for audit/provenance.
                # A posthoc recourse value cannot replace this master primal
                # or make an invalid native incumbent eligible for handoff.
                return MasterResult(x,z,conservative,audit_allowance(z),False,str(status),deepcopy(log))
            log.update(primal_validated=True, represented_witnesses=witnesses,
                       represented_candidate_actions=candidate_actions,robust_first_stage=feasibility)
            self.last_x = x
            if not feasibility["feasible"]:
                corner = self.point(feasibility["corner"])
                corner_id = self.scenario_id(corner)
                if corner_id in active:
                    if -feasibility["slack"] > self.settings.feasibility_tolerance:
                        raise ValueError("invariant_violation: installed original worst-budget block still violated")
                    log.update(primal_validated=False, primal_failure="canonical robust budget unresolved within numerical allowance")
                    return MasterResult((), math.nan, conservative, 0.0, False, str(status), deepcopy(log))
                self.pending_feasibility_point = corner
                log["required_feasibility_scenario"] = dict(scenario_id=corner_id, xi=corner.tolist(),
                    reason="original analytic worst-first-stage-budget corner", check=feasibility)
                return MasterResult(x, z, conservative, audit_allowance(z), False, str(status), deepcopy(log))
            # Actual finite-pool endpoints, checked by the controller, determine
            # acceptance; an OR-configured native MIP stop never substitutes.
            return MasterResult(x, z, conservative, audit_allowance(z), True, str(status), deepcopy(log))
        finally:
            log["call_wall_seconds"] = self.clock()-begun
            model.dispose()

    def set_audit_context(self, result, historical_bound, epsilon_pool):
        """Set proof targets, never alter the native master level or ledger."""
        x=self.validate_decision(result.x)
        mu=result.metadata.get("objective_separation_margin",self.tau_num)
        z,delta=float(result.z),float(result.delta)
        if not all(math.isfinite(v) for v in (z,delta,mu,epsilon_pool)) or min(delta,mu,epsilon_pool)<0:
            raise ValueError("invariant_violation: invalid predicate context")
        target=z-delta
        if math.isfinite(historical_bound):target=max(target,historical_bound-epsilon_pool)
        self._runtime_context=dict(kind="archive_audit",x=x,z=z,delta=delta,mu=mu,
            historical_bound=historical_bound,epsilon_pool=epsilon_pool,
            target_lower=target,violation_threshold=z-delta-mu)
        if result.metadata.get("primal_validated") is True:
            if tuple(result.metadata.get("canonical_x",()))!=x:
                raise ValueError("invariant_violation: represented action master identity differs")
            for sid,witness in result.metadata.get("represented_witnesses",{}).items():
                if sid not in self.archive or tuple(witness.get("x",()))!=x:
                    raise ValueError("invariant_violation: represented action exact pair differs")
                supplied=deepcopy(witness)
                supplied["action_source"]="independently_rechecked_represented_master_action"
                self._represented_actions[(x,sid)]=supplied

    def clear_audit_context(self):
        self._runtime_context=None

    def set_search_context(self, accepted):
        x=self.validate_decision(accepted["x"]);z=float(accepted["z"])
        delta=audit_allowance(z)
        self._runtime_context=dict(kind="finite_search_validation",x=x,z=z,delta=delta,
            mu=self.tau_num,target_lower=z-delta,violation_threshold=z-delta-self.tau_num)

    def _context_for(self,x):
        context=self._runtime_context
        if context is not None and tuple(context["x"])!=tuple(x):
            raise ValueError("invariant_violation: recourse predicate belongs to another decision")
        return context

    def cached_endpoint_sufficient(self, endpoint):
        context=self._runtime_context
        if context is None:return True
        if endpoint.feasible is False:return True
        return ((endpoint.feasible is True and endpoint.lower>=context["target_lower"])
                or endpoint.upper<context["violation_threshold"])

    @staticmethod
    def _role_metadata(endpoint,role):
        metadata=endpoint.metadata
        key=role+"_endpoint_metadata"
        while key in metadata:metadata=metadata[key]
        return deepcopy(metadata)

    def _merge_runtime_endpoints(self,old,new):
        from experiments.cnas_runtime_20261205_v5.controller import Endpoint
        if old is None:return new
        if old.feasible is not None and new.feasible is not None and old.feasible!=new.feasible:
            raise ValueError("invariant_violation: incompatible original feasibility proofs")
        lower=max(old.lower,new.lower);upper=min(old.upper,new.upper)
        if lower>upper:raise ValueError("invariant_violation: incompatible recourse endpoints")
        primal=old if old.lower>=new.lower else new
        dual=old if old.upper<=new.upper else new
        return Endpoint(lower,upper,new.feasible if new.feasible is not None else old.feasible,
            old.provenance+"; "+new.provenance,new.precision,
            dict(original=deepcopy(old.metadata),refined=deepcopy(new.metadata),
                 primal_endpoint_metadata=self._role_metadata(primal,"primal"),
                 optimization_endpoint_metadata=self._role_metadata(dual,"optimization")))

    def _runtime_endpoint(self,rec,canonical,point,sid,level,started):
        from experiments.cnas_runtime_20261205_v5.controller import Endpoint
        certificate=deepcopy(getattr(rec,"certificate",{}))
        if (certificate.get("implementation_source_version")!="cnas_runtime_20261205_v5"
                or tuple(certificate.get("x",()))!=canonical
                or tuple(certificate.get("xi",()))!=tuple(point)):
            raise ValueError("invariant_violation: runtime recourse certificate scope differs")
        witness=None;lower,upper,feasible=-math.inf,math.inf,None
        if rec.y is not None:
            y=canonical_binary(rec.y,self.instance.n_items,1e-9)
            witness=checked_recourse_witness(self.instance.costs(point),self.instance.revenues(point),
                self.instance.budget,self.instance.k,canonical,y)
            if getattr(rec,"witness",None):witness["action_source"]=rec.witness.get("action_source")
            lower,feasible=witness["outward_primal_lower"],True
        if certificate.get("exact_fixed_first_stage_feasible") is True:
            upper=float(rec.endpoint_upper)
            if not math.isfinite(upper):raise ValueError("invariant_violation: nonfinite recourse upper certificate")
        elif certificate.get("exact_fixed_first_stage_feasible") is False:
            if feasible is True:raise ValueError("invariant_violation: infeasibility contradicts checked action")
            feasible=False
        if lower>upper:raise ValueError("invariant_violation: original MAX endpoints inverted")
        metadata=dict(scenario_id=sid,xi=point.tolist(),x=canonical,pool_version=self.pool_version,
            evaluator_fingerprint=self.evaluator_version,instance_fingerprint=self.fingerprint,
            refinement=level,status=rec.status,solver_status=rec.solver_status,
            raw_solver_bound=rec.objective_bound,
            raw_solver_primal=((certificate.get("optimizer_records") or [{}])[-1].get("raw_solver_primal")),
            checked_evaluator_primal=rec.total_revenue,numerical_margin=rec.numerical_margin,
            independently_checked_witness=witness,elapsed_seconds=self.clock()-started,
            achieved_absolute_gap=upper-lower if math.isfinite(lower) and math.isfinite(upper) else None,
            implementation_source_version="cnas_runtime_20261205_v5",
            canonical_y=None if witness is None else witness["y"],exact_recourse_certificate=certificate,
            upper_certificate=deepcopy(certificate.get("selected_upper")),
            compatible_previous_lower_carried=False,compatible_previous_upper_carried=False,
            bound_numerical_assumption="valid original solver bound at unchanged declared tolerances; outward pad is not an exact-arithmetic dual-error proof")
        return Endpoint(lower,upper,feasible,"original MAX total revenue; independently checked action and original upper certificate",
            self.numerical_precision,metadata)

    def _record_runtime_evaluation(self,endpoint,canonical,sid,level,started,origin,optimizer_calls=0,requested_refinement=None):
        self.acceleration_counters[origin]=self.acceleration_counters.get(origin,0)+1
        self.acceleration_counters["original_recourse_optimizer_calls"]=self.acceleration_counters.get("original_recourse_optimizer_calls",0)+optimizer_calls
        context=self._runtime_context
        row=dict(x=canonical,scenario_id=sid,pool_version=self.pool_version,refinement=level,
            requested_refinement=level if requested_refinement is None else requested_refinement,
            actual_refinement=level,
            origin=origin,optimizer_calls=optimizer_calls,elapsed_seconds=self.clock()-started,
            lower=endpoint.lower,upper=endpoint.upper,feasible=endpoint.feasible,
            predicate_context=deepcopy(context),predicate_sufficient=self.cached_endpoint_sufficient(endpoint))
        self.acceleration_log.append(row)

    def evaluate_point(self, x, point, deadline, refinement=0):
        from .runtime_recourse_20261205_v5 import checked_initial_interval
        point=self.point(point);sid=self.scenario_id(point);canonical=self.validate_decision(x)
        identity=(self.fingerprint,self.evaluator_version,canonical,sid,self.numerical_precision)
        level=int(refinement>0);requested=level;started=self.clock();context=self._context_for(canonical)
        if self.clock()>=deadline:raise TimeoutError("online deadline before original recourse validation")
        cached=None
        for old_level in (0,1):
            old=self._cache.get((identity,old_level))
            if old is not None:cached=self._merge_runtime_endpoints(cached,old)
        if cached is not None and self.cached_endpoint_sufficient(cached):
            self._record_runtime_evaluation(cached,canonical,sid,level,started,"compatible_cache_reuse")
            return cached
        episode_pair=(self.pool_version,identity)
        if level and episode_pair in self._refined_pairs:
            if cached is None:raise ValueError("invariant_violation: refinement quota lacks prior endpoint")
            self._record_runtime_evaluation(cached,canonical,sid,level,started,"refinement_quota_reuse")
            return cached
        if level:self._refined_pairs.add(episode_pair)
        initial=[]
        represented=self._represented_actions.get((canonical,sid))
        if represented is not None:initial.append(represented)
        if cached is not None and cached.feasible is True:
            witness=self._role_metadata(cached,"primal").get("independently_checked_witness")
            if witness is not None:initial.append(witness)
        predicate=dict(target_lower=context["target_lower"],violation_threshold=context["violation_threshold"]) if context else {}
        screen=checked_initial_interval(self.instance,canonical,point,initial_witnesses=initial,clock=self.clock,
            endpoint_refinement=1+level,max_exact_cover_refinements=self.settings.max_exact_cover_refinements,**predicate)
        screened=self._runtime_endpoint(screen,canonical,point,sid,level,started)
        candidate=self._merge_runtime_endpoints(cached,screened)
        if self.clock()>=deadline:raise TimeoutError("online deadline during checked action screening")
        if context is not None and self.cached_endpoint_sufficient(candidate):
            self._cache[(identity,level)]=candidate
            self.recourse_log.append(dict(lower=screened.lower,upper=screened.upper,feasible=screened.feasible,**screened.metadata))
            origin="represented_action_or_analytic_screen" if represented is not None else "zero_action_or_analytic_screen"
            self._record_runtime_evaluation(candidate,canonical,sid,level,started,origin)
            return candidate
        if not level and episode_pair in self._runtime_base_attempts:
            if episode_pair in self._refined_pairs:
                self._cache[(identity,level)]=candidate
                self._record_runtime_evaluation(candidate,canonical,sid,level,started,"numerical_pair_quota_reuse")
                return candidate
            # A new predicate may need a stronger physical endpoint. Consume
            # the SAME one tightening allowance, not another level-zero solve.
            level=1
            self._refined_pairs.add(episode_pair)
        if self.clock()>=deadline:raise TimeoutError("online deadline during checked action screening")
        solver=self._recourse_solver
        if solver is None:
            from .runtime_recourse_20261205_v5 import solve_repaired_fixed_recourse
            solver=solve_repaired_fixed_recourse
        options=dict(time_limit_sec=min(self.settings.recourse_time_limit_sec,deadline-self.clock()),
            endpoint_mode=True,endpoint_refinement=1+level,initial_witnesses=initial,**predicate)
        if self._recourse_solver is None:
            options.update(clock=self.clock,max_exact_cover_refinements=self.settings.max_exact_cover_refinements)
        if not level:self._runtime_base_attempts.add(episode_pair)
        rec=solver(self.instance,canonical,point,**options)
        fresh=self._runtime_endpoint(rec,canonical,point,sid,level,started)
        endpoint=self._merge_runtime_endpoints(candidate,fresh)
        self._cache[(identity,level)]=endpoint
        self.recourse_log.append(dict(lower=fresh.lower,upper=fresh.upper,feasible=fresh.feasible,**fresh.metadata))
        self._record_runtime_evaluation(endpoint,canonical,sid,level,started,"original_recourse_optimized",
            optimizer_calls=int(rec.certificate.get("optimizer_calls",0)),requested_refinement=requested)
        return endpoint

    def evaluate(self, x, sid, deadline, refinement=0):
        return self.evaluate_point(x, self.archive[sid], deadline, refinement)

    def select_cover(self, records, mandatory, candidates, deadline, config):
        from experiments.cnas_runtime_20261205_v5.controller import CoverResult
        import gurobipy as gp
        from gurobipy import GRB
        if self.clock() >= deadline:
            return CoverResult("timeout", metadata={"reason":"shared_deadline_before_selector"})
        model = gp.Model("calibrated_external_original_witness_cover")
        try:
            model.Params.OutputFlag, model.Params.Threads, model.Params.Seed = 0, 1, 0
            model.Params.TimeLimit = min(2.0, deadline-self.clock())
            b = {sid:model.addVar(vtype=GRB.BINARY, name=f"b_{i}") for i,sid in enumerate(candidates)}
            for sid in mandatory:
                b[sid].LB = 1
            for index, record in enumerate(records):
                if not record["excluded_by_bound"]:
                    model.addConstr(gp.quicksum(b[sid] for sid in record["violators"]) >= 1, name=f"cover_{index}")
            model.addConstr(gp.quicksum(b.values()) <= config.block_cap)
            model.addConstr(self.base_rows+1+gp.quicksum(self.block_rows[sid]*b[sid] for sid in candidates) <= config.row_budget)
            model.addConstr(self.base_variables+gp.quicksum(self.block_variables[sid]*b[sid] for sid in candidates) <= config.variable_budget)
            if not mandatory:
                model.addConstr(gp.quicksum(b.values()) >= 1)
            model.setObjective(gp.quicksum(self.block_rows[sid]*b[sid] for sid in candidates), GRB.MINIMIZE)
            model.update()
            if self.clock() >= deadline:
                return CoverResult("timeout", metadata={"reason":"shared_deadline_during_selector_setup"})
            model.Params.TimeLimit = min(2.0, deadline-self.clock())
            model.optimize()
            metadata = dict(solver_status=int(model.Status), selector_rows=int(model.NumConstrs),
                            selector_variables=int(model.NumVars), threads=1, seed=0,
                            scope="auxiliary witness selector only; never application bound ledger")
            if model.Status == GRB.INFEASIBLE:
                return CoverResult("infeasible", metadata=metadata)
            if model.SolCount <= 0:
                return CoverResult("timeout", metadata=metadata)
            values = {sid:float(var.X) for sid,var in b.items()}
            if any(abs(v-round(v)) > 1e-9 for v in values.values()):
                return CoverResult("timeout", metadata={**metadata,"invalid_integrality":True})
            chosen = tuple(sid for sid,v in values.items() if round(v) == 1)
            return CoverResult("optimal" if model.Status == GRB.OPTIMAL else "feasible", chosen,
                               model.Status == GRB.OPTIMAL, metadata)
        finally:
            model.dispose()


def _portfolio(adapter, candidates, history, limit, source):
    """Original eight-digit search dedup; exact identities remain separate."""
    result, seen = [], {}
    for point, score, origin in [*( (p,s,source) for p,s in candidates),
                                  *((p,None,"master_history") for p in history)]:
        if len(result) >= limit:
            break
        repaired = adapter.point(point)
        sid = adapter.scenario_id(repaired)
        heuristic = tuple(np.round(repaired,8).tolist())
        if heuristic in seen:
            if seen[heuristic] != sid:
                adapter.dedup_log.append(dict(source=source, heuristic_key=heuristic,
                    retained_exact_id=seen[heuristic], suppressed_exact_id=sid,
                    policy="search selection only; no certificate/cache identity transfer"))
            continue
        seen[heuristic] = sid
        result.append(dict(xi=repaired.tolist(), scenario_id=sid,
                           surrogate_score=float(score) if score is not None else -math.inf,
                           source=origin))
    return result


def validate_portfolio(adapter, accepted, portfolio, deadline, source):
    adapter.set_search_context(accepted)
    try:
        return _validate_portfolio_with_context(adapter, accepted, portfolio, deadline, source)
    finally:
        adapter.clear_audit_context()


def _validate_portfolio_with_context(adapter, accepted, portfolio, deadline, source):
    records = []
    for selected in portfolio:
        if adapter.clock() >= deadline:
            return records, False
        try:
            endpoint = adapter.evaluate_point(accepted["x"], selected["xi"], deadline)
            verdict = revenue_verdict(endpoint.lower, endpoint.upper, endpoint.feasible, accepted["z"], adapter.tau_num)
            if verdict == "unresolved" and adapter.clock() < deadline:
                endpoint = adapter.evaluate_point(accepted["x"], selected["xi"], deadline, refinement=1)
                verdict = revenue_verdict(endpoint.lower, endpoint.upper, endpoint.feasible, accepted["z"], adapter.tau_num)
        except TimeoutError:
            # Earlier completed proofs still pass through the ordinary quota
            # and archive commit before any budget return. They are not lost
            # merely because a later proposed point could not be checked.
            return records, False
        record = dict(**selected, verdict=verdict, lower=endpoint.lower, upper=endpoint.upper,
                      feasible=endpoint.feasible, violation_magnitude=(accepted["z"]-endpoint.upper if verdict == "violated" else None),
                      x=tuple(accepted["x"]), z=accepted["z"], delta=audit_allowance(accepted["z"]),
                      mu=adapter.tau_num, phase=source, pool_version=adapter.pool_version,
                      endpoint=asdict(endpoint))
        records.append(record)
        adapter.search_records.append(deepcopy(record))
        if record["scenario_id"] in adapter.archive and verdict in {"violated","infeasible"}:
            raise ValueError("invariant_violation: search contradicts current accepted archive audit")
    return records, True


def known_suppressed_violations(adapter,accepted,dedup_start):
    """Rounded search keys cannot hide a compatible already proved exact point.

    Recompute the verdict at the CURRENT level; old verdicts are never reused.
    This performs no neural query, new recourse call or random draw.
    """
    suppressed={row["suppressed_exact_id"] for row in adapter.dedup_log[dedup_start:]}
    proved=set()
    x=tuple(accepted["x"])
    for endpoint in adapter._cache.values():
        metadata=endpoint.metadata
        sid=metadata.get("scenario_id")
        if sid not in suppressed or tuple(metadata.get("x",()))!=x:
            continue
        if (endpoint.precision!=adapter.numerical_precision
                or metadata.get("instance_fingerprint")!=adapter.fingerprint
                or metadata.get("evaluator_fingerprint")!=adapter.evaluator_version
                or metadata.get("scenario_id")!=sid or tuple(metadata.get("x",()))!=x
                or adapter.scenario_id(metadata.get("xi",()))!=sid):
            continue
        verdict=revenue_verdict(endpoint.lower,endpoint.upper,endpoint.feasible,
                                accepted["z"],adapter.tau_num)
        if verdict in {"violated","infeasible"}:
            if sid in adapter.archive:
                raise ValueError("invariant_violation: cached exact archived point contradicts accepted level after heuristic dedup")
            proved.add(sid)
    return tuple(sorted(proved))


def solve_minmax_capital(instance, surrogate, settings, *, lower_target, archived_scale=None,
                             online_started=None, deadline=None, clock=time.perf_counter,
                             adapter_factory=CalibratedCapitalAdapter, controller_factory=None,
                             generator=None, routine_selector=None):
    """Production entry point; one shared deadline and no outer counter limit.

    The CLI passes online_started from BEFORE instance loading. Shared checkpoint
    loading and cold import time are separately recorded by that CLI.
    """
    if type(lower_target) is not int or (lower_target, settings.block_capacity) not in {(4,8),(8,16),(16,32)}:
        raise ValueError("Unregistered lower-target/hard-ceiling band")
    started = clock() if online_started is None else online_started
    deadline = started+600.0 if deadline is None else deadline
    if abs(deadline-started-600.0) > 1e-6:
        raise ValueError("new online instance budget must be exactly 600 seconds")
    if clock() >= deadline:
        return dict(schema_version="cnas_calibrated_capital_result_v2",algorithm="CNAS_CCG",status="budget",
            implementation_source_version="cnas_runtime_20261205_v5",
            phase="instance_setup_budget",algorithm_entered=False,reference_scale=None,fingerprint=None,
            termination_reason="online_deadline_consumed_by_prior_instance_setup",settings=asdict(settings),
            lower_target=lower_target,block_cap=settings.block_capacity,minmax_band=[lower_target,settings.block_capacity],band_events=[],
            primary_decision=None,last_accepted=None,no_accepted_decision=True,accepted_outer_rounds=0,
            accepted_for_current_pool=False,final_pool_coverage_established=False,archive_size=0,
            archive={},iterations=[],episodes=[],global_objective_gap=None,full_domain_gap_certified=False,
            online_started_monotonic=started,online_deadline_monotonic=deadline,
            total_online_seconds=clock()-started,deadline_overrun_seconds=max(0.0,clock()-deadline))
    initialization = clock()
    adapter = adapter_factory(instance, surrogate, settings, archived_scale=archived_scale, clock=clock)
    adapter.deadline = deadline
    nominal, _ = adapter.add(np.zeros(instance.xi_dim), {"source":"original_initial_nominal"})
    adapter.core_reasons[nominal] = "original required initial nominal block"
    if controller_factory is None:
        from experiments.cnas_runtime_20261205_v5.controller import Controller, Config
        config = Config(sense="max", row_budget=adapter.row_budget, block_cap=settings.block_capacity,
                        epsilon_pool=adapter.epsilon_pool, tau_num=adapter.tau_num,
                        variable_budget=adapter.variable_budget, max_refinements=1,
                        accuracy_master_limit=2, recovery_limit=4, lower_target=lower_target)
        controller = Controller(adapter, config, mandatory=(nominal,), clock=clock)
    else:
        controller, config = controller_factory(adapter, nominal, clock)
    initialization_seconds = clock()-initialization
    episodes, rounds, feasibility_events = [], [], []
    accepted_round, version, incoming = 0, 1, None
    x_rank = np.zeros(instance.n_items)
    status, detail = "budget", "online_deadline"
    times = dict(initialization=initialization_seconds, neural_adversarial_generation=0.0,
                 routine_validation=0.0, supplementary_terminal_validation=0.0,
                 outer_bookkeeping=0.0)
    outer_error = None
    try:
        while clock() < deadline:
            adapter.pool_version = version
            outcome = controller.run_episode(adapter.archive, version, x_rank, deadline,
                                             incoming_violations=incoming)
            incoming = None
            episodes.append(deepcopy(outcome))
            status, detail = outcome["status"], outcome.get("detail")
            if status == "required_feasibility_scenario":
                point = adapter.pending_feasibility_point
                if point is None:
                    status, detail = "invariant_violation", "required feasibility restart has no validated point"
                    break
                sid, fresh = adapter.add(point, {"source":"original_analytic_worst_budget_corner"})
                reason = "original worst-budget-corner block; nonnegative affine cost sensitivities"
                adapter.core_reasons[sid] = reason
                controller.add_required_core(sid, reason)
                version += 1
                feasibility_events.append(dict(scenario_id=sid, xi=point.tolist(), fresh=fresh,
                                               pool_version=version, accepted_rounds=accepted_round))
                adapter.pending_feasibility_point = None
                status, detail = "budget", "required_feasibility_block_pending_correction"
                continue
            if status != "accepted_for_adversary":
                break
            accepted = outcome["last_accepted"]
            if accepted["pool_version"] != version:
                status, detail = "invariant_violation", "adversary handoff has wrong accepted pool version"
                break
            accepted_round += 1
            x_rank = np.asarray(accepted["x"], dtype=float)
            if clock() >= deadline:
                status, detail = "budget", "deadline_before_adversary"
                break
            generate = generator
            if generate is None:
                from .lp_ascent import generate_lp_ascent_candidates
                generate = generate_lp_ascent_candidates
            select_routine = routine_selector
            if select_routine is None:
                from .ccg_utils import routine_portfolio
                select_routine = routine_portfolio
            before = clock()
            try:
                candidates = generate(surrogate, x_rank, num_restarts=30, max_iterations=150,
                                      seed=settings.seed+accepted_round*1009, deadline=deadline)
            except TimeoutError:
                times["neural_adversarial_generation"] += clock()-before
                status, detail = "budget", "deadline_during_neural_generator"
                break
            times["neural_adversarial_generation"] += clock()-before
            if clock() >= deadline:
                status, detail = "budget", "deadline_after_neural_generator"
                break
            history = list(adapter.archive.values())
            dedup_start=len(adapter.dedup_log)
            routine = _portfolio(adapter, select_routine(candidates), history[-2:], 10, "routine")
            before = clock()
            terminal_records, terminal_complete = [], None
            try:
                try:
                    records, routine_complete = validate_portfolio(adapter, accepted, routine, deadline, "routine")
                finally:
                    times["routine_validation"] += clock()-before
                admitted = select_admissions(records, adapter.archive, 3)
                if not admitted and routine_complete:
                    terminal = _portfolio(adapter, candidates[:100], history[-8:], 108, "terminal_finite_portfolio")
                    before = clock()
                    try:
                        terminal_records, terminal_complete = validate_portfolio(adapter, accepted, terminal, deadline, "terminal_finite_portfolio")
                    finally:
                        times["supplementary_terminal_validation"] += clock()-before
                    # The inherited broad rescue admitted one candidate. Preserve
                    # that supplementary quota (the spec permits at most three).
                    admitted = select_admissions(terminal_records, adapter.archive, 1)
            except TimeoutError:
                status, detail = "budget", "deadline_during_required_candidate_validation"
                break
            before = clock()
            suppressed_proved=known_suppressed_violations(adapter,accepted,dedup_start)
            incoming = {}
            for record in admitted:
                sid, fresh = adapter.add(record["xi"], {"source":record["phase"], "accepted_round":accepted_round,
                                                         "validated_at_previous_accepted_level":deepcopy(record)})
                if not fresh:
                    raise ValueError("invariant_violation: distinct admission already archived")
                incoming[sid] = record["violation_magnitude"]
            round_record = dict(accepted_round=accepted_round, accepted_pool_version=version,
                x=tuple(accepted["x"]), z=accepted["z"], routine_records=records,
                routine_complete=routine_complete, routine_unique_evaluations=len(records),
                routine_selected_candidates=len(routine),
                terminal_records=terminal_records, terminal_complete=terminal_complete,
                terminal_unique_evaluations=len(terminal_records),
                admitted=tuple(incoming), archive_size=len(adapter.archive),
                known_proved_suppressed_exact_ids=suppressed_proved,
                elapsed_seconds=clock()-started)
            rounds.append(round_record)
            if incoming:
                version += 1
                status, detail = "budget", "admitted_discoveries_pending_correction"
                times["outer_bookkeeping"] += clock()-before
                continue
            unresolved = (not routine_complete or any(r["verdict"] == "unresolved" for r in records)
                          or terminal_complete is not True or any(r["verdict"] == "unresolved" for r in terminal_records))
            times["outer_bookkeeping"] += clock()-before
            if clock() >= deadline:
                status, detail = "budget", "deadline_during_required_terminal_checks"
            elif unresolved:
                status, detail = "search_unresolved", "required_finite_portfolio_validation_unresolved"
            elif suppressed_proved:
                status, detail = "search_unresolved", "rounded_search_dedup_suppressed_a_compatible_proved_exact_violation"
            else:
                status, detail = "no_new_violation_found_by_search", "fully_evaluated_existing_finite_terminal_portfolio"
            break
    except TimeoutError as exc:
        status, detail = "budget", str(exc)
        outer_error = dict(type=type(exc).__name__,message=str(exc))
    except (Exception, KeyboardInterrupt) as exc:
        status = "invariant_violation" if "invariant_violation" in str(exc) else "execution_error"
        detail = str(exc) or type(exc).__name__
        outer_error = dict(type=type(exc).__name__,message=str(exc))
    primary = deepcopy(controller.accepted[-1]) if controller.accepted else None
    robust = adapter.robust_feasibility(primary["x"]) if primary else None
    if robust is not None and not robust["feasible"]:
        status, detail = "invariant_violation", "primary accepted decision fails original robust first-stage check"
        primary = None
    final_ids = tuple(sorted(adapter.archive))
    active_ids = tuple(sorted(controller.active))
    accepted_pool_ids = set(primary["pool_ids"]) if primary else set()
    final_coverage = bool(primary and primary["pool_version"] == version and tuple(primary["pool_ids"]) == final_ids)
    return dict(schema_version="cnas_calibrated_capital_result_v2", algorithm="CNAS_CCG",
        implementation_source_version="cnas_runtime_20261205_v5",
        lower_target=lower_target,block_cap=settings.block_capacity,minmax_band=[lower_target,settings.block_capacity],band_events=deepcopy(controller.band_events),
        phase="online_controller",algorithm_entered=True,
        status=status, termination_reason=detail or status, settings=asdict(settings), config=asdict(config),
        fingerprint=adapter.fingerprint, reference_scale=adapter.reference_scale, scale_record=adapter.scale_record,
        epsilon_pool=adapter.epsilon_pool, numerical_allowance=adapter.tau_num,
        objective="MAX original total revenue", neural_target="negative optimized original total revenue",
        global_objective_gap=None, full_domain_gap_certified=False,
        primary_decision=primary, last_accepted=primary, primary_robust_feasibility=robust,
        no_accepted_decision=primary is None, accepted_for_current_pool=final_coverage,
        final_pool_coverage_established=final_coverage, pool_version=version, archive_size=len(adapter.archive),
        archive={sid:point.tolist() for sid,point in adapter.archive.items()},
        archive_provenance=adapter.provenance, core_reasons=adapter.core_reasons,
        pending_archive_ids=tuple(sorted(set(final_ids)-accepted_pool_ids)),
        uninstalled_archive_ids=tuple(sorted(set(final_ids)-set(active_ids))),
        final_active_ids=active_ids,final_pool_ids=final_ids,
        final_pool_fingerprint=hashlib.sha256(json.dumps(final_ids).encode()).hexdigest(),
        accepted_outer_rounds=accepted_round,
        iterations=rounds, episodes=episodes, feasibility_events=feasibility_events, outer_error=outer_error,
        original_optimize_log=adapter.optimize_log, original_recourse_log=adapter.recourse_log,
        runtime_acceleration_counters=deepcopy(adapter.acceleration_counters),
        runtime_acceleration_log=deepcopy(adapter.acceleration_log),
        runtime_acceleration_policy="same-original-problem checked represented/zero actions, compatible endpoints, predicate-directed original recourse",
        evaluated_nonadmitted_search_candidates=adapter.search_records,
        heuristic_dedup_events=adapter.dedup_log, historical_bound=controller.bound,
        row_budget=adapter.row_budget, variable_budget=adapter.variable_budget,
        constraint_accounting=dict(base_explicit_entries=adapter.base_rows,
            per_block_affine_rows=instance.n_items+2,per_block_finite_bounds_and_binary_domains=3*instance.n_items,
            per_block_total_explicit_entries=4*instance.n_items+2,
            base_theta_lower_bound_counted=True,reserved_objective_bound_rows=1),
        max_original_master_rows=controller.max_rows, max_original_master_variables=controller.max_variables,
        max_reserved_master_rows=max((row.get("reserved_rows",0) for row in adapter.optimize_log), default=0),
        component_seconds={**controller.times, **times},
        timing_semantics=dict(controller_times_cumulative=True, master_excludes_rebuild=True,
            outer_validation_uses_compatible_cache=True, recourse_log_seconds_are_subsets_of_audit_or_validation=True,
            neural_generation_excludes_original_recourse_validation=True),
        numerical_settings=dict(master_feasibility_tolerance=1e-9,master_integrality_tolerance=1e-9,
            recourse_initial_feasibility_tolerance=1e-8,recourse_initial_integrality_tolerance=1e-7,
            recourse_refined_feasibility_tolerance=1e-9,recourse_refined_integrality_tolerance=1e-9,
            recourse_relative_gap=0.0,recourse_absolute_gap=0.0,max_refinements_per_pair_episode=1),
        online_started_monotonic=started, online_deadline_monotonic=deadline,
        total_online_seconds=clock()-started, deadline_overrun_seconds=max(0.0,clock()-deadline))
