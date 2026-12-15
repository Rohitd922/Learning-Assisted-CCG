"""V5 predicate-directed recourse on the unchanged original CB construction.

The author's existing model prefix is imported as an AST, not reimplemented.
The only added constraints are independently proved redundant fixed-recourse
budget covers. Original first-stage variables, uncertainty search and master
formulations are untouched.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass,field
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from .repaired_contract_20261205_v3 import (
    canonical_binary,checked_recourse_witness,exact_sum_selected,
    exact_recourse_diagnostics,exact_profit_relaxation,exact_budget_cover,
    repair_recourse_action,
)


ORIGINAL_SOURCE=Path(__file__).with_name("problem.py")


def original_construction_ast():
    tree=ast.parse(ORIGINAL_SOURCE.read_text(encoding="utf-8"))
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="solve_fixed_x_recourse")
    function=deepcopy(original);function.name="_construct_original_fixed_recourse"
    body=[]
    for node in function.body:
        if (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
                and isinstance(node.value.func,ast.Attribute)
                and isinstance(node.value.func.value,ast.Name)
                and node.value.func.value.id=="model" and node.value.func.attr=="optimize"):
            break
        body.append(node)
    else:raise ValueError("Original fixed-recourse optimize boundary unavailable")
    names=("model","y","costs","revenues","x_array","first_stage_revenue","first_stage_cost")
    body.append(ast.Return(value=ast.Tuple(elts=[ast.Name(id=n,ctx=ast.Load()) for n in names],ctx=ast.Load())))
    function.body=body;function.returns=None
    return ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))


@lru_cache(maxsize=1)
def original_construction_sha256():
    return hashlib.sha256(ast.dump(original_construction_ast(),include_attributes=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def original_source_sha256():
    return hashlib.sha256(ORIGINAL_SOURCE.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def runtime_source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def original_builder():
    from . import problem
    namespace=dict(vars(problem))
    exec(compile(original_construction_ast(),str(ORIGINAL_SOURCE),"exec"),namespace)
    return namespace["_construct_original_fixed_recourse"]


@dataclass(frozen=True)
class RepairedRecourseResult:
    status:str
    total_revenue:float|None
    loss:float|None
    first_stage_revenue:float|None
    second_stage_revenue:float|None
    total_cost:float|None
    y:object
    objective_bound:float|None=None
    numerical_margin:float=0.0
    solver_status:int|None=None
    endpoint_lower:float=-math.inf
    endpoint_upper:float=math.inf
    witness:dict|None=None
    certificate:dict=field(default_factory=dict)


def predicate_verdict(lower, upper, *, target_lower=None, violation_threshold=None):
    """A low feasible value never proves a MAX-recourse violation."""
    if target_lower is not None and math.isfinite(lower) and lower >= target_lower:
        return "lower_target_proved"
    if violation_threshold is not None and math.isfinite(upper) and upper < violation_threshold:
        return "strict_upper_violation_proved"
    return None


def _finish(instance, x, point, costs, revenues, best, upper_candidates, *,
            started, clock, reason, records=(), covers=(), status=None,
            raw_bound=None, margin=0., endpoint_refinement=0,
            max_exact_cover_refinements=4, target_lower=None,
            violation_threshold=None, callback_events=None):
    selected=min(upper_candidates,key=lambda v:(v["upper"],v["kind"]))
    if best["outward_primal_lower"]>selected["upper"]:
        raise ValueError("invariant_violation: checked action exceeds original recourse upper")
    proved=predicate_verdict(best["outward_primal_lower"],selected["upper"],
        target_lower=target_lower,violation_threshold=violation_threshold)
    certificate=dict(implementation_source_version="cnas_runtime_20261205_v5",
        proof_schema_version="cnas_repaired_20261205_v3",runtime_source_sha256=runtime_source_sha256(),
        x=list(x),xi=point.tolist(),coefficients_cost=costs.tolist(),coefficients_revenue=revenues.tolist(),
        budget=float(instance.budget),discount=float(instance.k),
        endpoint_lower=best["outward_primal_lower"],endpoint_upper=selected["upper"],
        selected_upper=deepcopy(selected),upper_candidates=deepcopy(upper_candidates),proved_covers=deepcopy(list(covers)),
        optimizer_records=deepcopy(list(records)),optimizer_calls=len(records),reason=reason,
        exact_fixed_first_stage_feasible=True,original_construction_ast_sha256=original_construction_sha256(),
        original_source_sha256=original_source_sha256(),max_exact_cover_refinements=max_exact_cover_refinements,
        elapsed_seconds=clock()-started,precision_escalation=endpoint_refinement,original_master_rows_added=0,
        requested_lower_target=target_lower,strict_upper_violation_threshold=violation_threshold,
        requested_predicate_proved=proved,callback_events=deepcopy(callback_events or {}))
    total=best["total_revenue"]
    return RepairedRecourseResult(reason,total,-total,best["first_stage_revenue"],best["second_stage_revenue"],
        best["total_cost"],np.asarray(best["y"],dtype=float),raw_bound,margin,status,
        best["outward_primal_lower"],selected["upper"],deepcopy(best),certificate)


def checked_initial_interval(instance,x,xi,*,initial_witnesses=(),clock=time.monotonic,
                             target_lower=None,violation_threshold=None,
                             max_exact_cover_refinements=4,endpoint_refinement=0):
    """No optimizer import/call: recheck actions and the existing profit bound."""
    started=clock();x=canonical_binary(x,instance.n_items,1e-9);point=instance.validate_xi(xi)
    costs=instance.costs(point);revenues=instance.revenues(point)
    best=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,(0,)*instance.n_items)
    best["action_source"]="verified_original_zero_recourse"
    for supplied in initial_witnesses:
        if tuple(supplied.get("x",()))!=x:
            raise ValueError("invariant_violation: supplied recourse action belongs to another decision")
        y=canonical_binary(supplied["y"],instance.n_items,1e-9)
        witness=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,y)
        witness["action_source"]=supplied.get("action_source","independently_rechecked_supplied_action")
        if witness["outward_primal_lower"]>best["outward_primal_lower"]:
            best=witness
    return _finish(instance,x,point,costs,revenues,best,[exact_profit_relaxation(revenues,instance.k,x)],
        started=started,clock=clock,reason="checked_initial_interval",
        target_lower=target_lower,violation_threshold=violation_threshold,
        max_exact_cover_refinements=max_exact_cover_refinements,endpoint_refinement=endpoint_refinement)


def solve_repaired_fixed_recourse(instance,x,xi,*,time_limit_sec=60.0,
        output_flag=0,endpoint_mode=True,endpoint_refinement=0,
        max_exact_cover_refinements=4,clock=time.monotonic,
        initial_witnesses=(),target_lower=None,violation_threshold=None):
    """Keep one total call deadline, including original construction and covers."""
    from fractions import Fraction
    started=clock();deadline=started+max(0.,float(time_limit_sec))
    x=canonical_binary(x,instance.n_items,1e-9)
    point=instance.validate_xi(xi)
    costs=instance.costs(point);revenues=instance.revenues(point)
    zero=(0,)*instance.n_items
    try:
        best=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,zero)
    except ValueError:
        return RepairedRecourseResult("first_stage_infeasible",None,None,None,None,None,None,
            certificate=dict(implementation_source_version="cnas_runtime_20261205_v5",
                proof_schema_version="cnas_repaired_20261205_v3",runtime_source_sha256=runtime_source_sha256(),
                exact_fixed_first_stage_feasible=False,x=x,xi=point.tolist(),
                costs=costs.tolist(),revenues=revenues.tolist(),elapsed_seconds=clock()-started))
    best["action_source"]="verified_original_zero_recourse"
    for supplied in initial_witnesses:
        if tuple(supplied.get("x",()))!=x:
            raise ValueError("invariant_violation: initial action belongs to another first stage")
        witness=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,
            canonical_binary(supplied["y"],instance.n_items,1e-9))
        witness["action_source"]=supplied.get("action_source","independently_rechecked_supplied_action")
        if witness["outward_primal_lower"]>best["outward_primal_lower"]:best=witness
    upper_candidates=[exact_profit_relaxation(revenues,instance.k,x)]
    covers=[];records=[];seen=set();status=None;raw_bound=None;raw_primal=None;margin=0.
    model=None;reason="unresolved"
    callback_events=dict(incumbents_checked=0,invalid_original_actions=0,
                         lower_stop_requests=0,upper_stop_requests=0,deadline_stop_requests=0)
    proved=predicate_verdict(best["outward_primal_lower"],upper_candidates[0]["upper"],
        target_lower=target_lower,violation_threshold=violation_threshold)
    if proved is not None:
        return _finish(instance,x,point,costs,revenues,best,upper_candidates,
            started=started,clock=clock,reason=proved,target_lower=target_lower,
            violation_threshold=violation_threshold,max_exact_cover_refinements=max_exact_cover_refinements,
            endpoint_refinement=endpoint_refinement,callback_events=callback_events)
    from .problem import valid_objective_bound_status
    from gurobipy import GRB
    try:
        if clock()>=deadline:reason="budget_before_original_construction"
        else:
            built=original_builder()(instance,x,point,time_limit_sec=max(1e-9,deadline-clock()),
                output_flag=output_flag,endpoint_mode=True,endpoint_refinement=max(1,endpoint_refinement+1))
            if not isinstance(built,tuple):raise ValueError("Original constructor rejected independently feasible first stage")
            model,y,original_costs,original_revenues,x_array,_,_=built
            if not np.array_equal(original_costs,costs) or not np.array_equal(original_revenues,revenues):
                raise ValueError("invariant_violation: original recourse construction coefficients changed")
            model.Params.IntFeasTol=1e-9
            model.Params.FeasibilityTol=1e-9
            model.Params.MIPGap=0.;model.Params.MIPGapAbs=0.
            y.Start=np.asarray(best["y"],dtype=float)
            callback_y_variables=list(y.tolist())
            callback_failures=[]
            def predicate_callback(native_model,where):
                nonlocal best
                try:
                    if clock()>=deadline:
                        callback_events["deadline_stop_requests"]+=1;native_model.terminate();return
                    if where==GRB.Callback.MIPSOL:
                        raw_y=tuple(float(v) for v in native_model.cbGetSolution(callback_y_variables))
                        callback_events["incumbents_checked"]+=1
                        try:
                            canonical=canonical_binary(raw_y,instance.n_items,1e-9)
                            witness=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,canonical)
                        except ValueError:
                            callback_events["invalid_original_actions"]+=1;return
                        witness["action_source"]="exact_checked_callback_incumbent"
                        if witness["outward_primal_lower"]>best["outward_primal_lower"]:best=witness
                        if target_lower is not None and best["outward_primal_lower"]>=target_lower:
                            callback_events["lower_stop_requests"]+=1;native_model.terminate()
                    elif where==GRB.Callback.MIP and violation_threshold is not None:
                        raw=float(native_model.cbGet(GRB.Callback.MIP_OBJBND))
                        arithmetic=64*np.finfo(float).eps*(1.+float(np.abs(revenues).sum()))
                        pad=arithmetic+abs(instance.k)*float(np.abs(revenues).sum())*1e-9
                        if math.isfinite(raw) and abs(raw)<GRB.INFINITY and math.nextafter(raw+pad,math.inf)<violation_threshold:
                            # A request only. The endpoint is certified AFTER optimize
                            # using the unchanged accepted-status/bound contract.
                            callback_events["upper_stop_requests"]+=1;native_model.terminate()
                except BaseException as exc:
                    callback_failures.append(dict(type=type(exc).__name__,message=str(exc)))
                    native_model.terminate()
            for iteration in range(max_exact_cover_refinements+1):
                remaining=deadline-clock()
                if remaining<=0:reason="budget";break
                model.Params.TimeLimit=remaining
                model.optimize(predicate_callback);status=int(model.Status)
                if callback_failures:
                    raise RuntimeError("predicate callback failed: "+repr(callback_failures))
                raw_bound=float(model.ObjBound) if valid_objective_bound_status(status) else None
                raw_primal=float(model.ObjVal) if model.SolCount else None
                arithmetic=64*np.finfo(float).eps*(1.+float(np.abs(revenues).sum()))
                margin=arithmetic+abs(instance.k)*float(np.abs(revenues).sum())*float(model.Params.IntFeasTol)
                if raw_bound is not None and math.isfinite(raw_bound):
                    upper_candidates.append(dict(kind="native_MAX_solver_bound",raw_bound=raw_bound,
                        numerical_margin=margin,upper=math.nextafter(raw_bound+margin,math.inf),
                        solver_status=status,iteration=iteration))
                row=dict(iteration=iteration,solver_status=status,raw_solver_bound=raw_bound,
                    raw_solver_primal=raw_primal,solver_has_incumbent=bool(model.SolCount),
                    feasibility_tolerance=float(model.Params.FeasibilityTol),integrality_tolerance=float(model.Params.IntFeasTol),
                    elapsed_seconds=clock()-started)
                records.append(row)
                cover=None
                if model.SolCount:
                    raw_y=tuple(float(v) for v in y.X);row["raw_y"]=list(raw_y)
                    try:
                        canonical=canonical_binary(raw_y,instance.n_items,1e-9)
                        row["canonical_y"]=list(canonical)
                        diagnostics=exact_recourse_diagnostics(costs,revenues,instance.budget,instance.k,x,canonical)
                        row["original_action_check"]=diagnostics
                        try:
                            witness=checked_recourse_witness(costs,revenues,instance.budget,instance.k,x,canonical)
                            witness["action_source"]="exact_checked_native_action"
                            row["native_action_exactly_feasible"]=True
                        except ValueError as exc:
                            row["native_action_exactly_feasible"]=False;row["native_action_rejection"]=str(exc)
                            _,witness=repair_recourse_action(costs,revenues,instance.budget,instance.k,x,canonical)
                            cover=exact_budget_cover(costs,revenues,instance.budget,instance.k,x,canonical)
                            if cover is not None:
                                covers.append(cover);upper_candidates.append(cover)
                        if witness["outward_primal_lower"]>best["outward_primal_lower"]:best=witness
                        row["checked_action"]=deepcopy(witness)
                    except ValueError as exc:
                        row["canonical_action_failure"]=str(exc)
                upper=min(v["upper"] for v in upper_candidates)
                if best["outward_primal_lower"]>upper:
                    raise ValueError("invariant_violation: exact feasible action exceeds original recourse upper certificate")
                if status==GRB.INFEASIBLE:
                    raise ValueError("invariant_violation: original recourse infeasibility contradicts verified zero action")
                proved=predicate_verdict(best["outward_primal_lower"],upper,
                    target_lower=target_lower,violation_threshold=violation_threshold)
                if proved is not None:reason=proved;break
                if cover is None:reason="native_interval";break
                # Exact cover equality can close the physical optimum without
                # another optimization, unlike a solver's OPTIMAL status alone.
                exact_best=Fraction(best["exact_total_numerator"],best["exact_total_denominator"])
                exact_cover=Fraction(cover["exact_upper_numerator"],cover["exact_upper_denominator"])
                if exact_best==exact_cover:reason="exact_cover_interval_closed";break
                support=tuple(cover["support"])
                if support in seen:reason="repeated_invalid_exact_support";break
                if iteration>=max_exact_cover_refinements:reason="exact_cover_refinement_limit";break
                seen.add(support)
                model.addConstr(y[list(support)].sum()<=cover["rhs"],
                                name=f"proved_original_budget_cover_{iteration}")
                y.Start=np.asarray(best["y"],dtype=float)
                model.update()
                row["proved_cover_installed"]=deepcopy(cover)
    finally:
        if model is not None:model.dispose()
    return _finish(instance,x,point,costs,revenues,best,upper_candidates,
        started=started,clock=clock,reason=reason,records=records,covers=covers,status=status,
        raw_bound=raw_bound,margin=margin,endpoint_refinement=endpoint_refinement,
        max_exact_cover_refinements=max_exact_cover_refinements,target_lower=target_lower,
        violation_threshold=violation_threshold,callback_events=callback_events)
