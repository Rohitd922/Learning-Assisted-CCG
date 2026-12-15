"""Solver-free KS504 primary/reference jobs and directional interval normalization.

Planning identities use canonical original coefficients, domain and instance ID.
Julia's actual native fingerprint is retained separately: it is never guessed
from Python float formatting. Only the unchanged native common evaluator solves.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.cnas_repaired_20261205_v3 import run_ks_campaign as k
from experiments.cnas_repaired_20261205_v3.evaluation.common_cb import write_json

BASE = ROOT / "experiments/cnas_repaired_20261205_v3"
DEFAULT_REFERENCE = BASE / "evaluation/saved_reference_inventory_g0_v1.json"
DEFAULT_PROJECTION = BASE / "evaluation/archived_reference_projection_contract_v1.json"
DEFAULT_IDENTITY = BASE / "primary/primary_identity_order_plan_v1.json"
TERMINAL = {"completed", "error", "process_timeout", "interrupted"}


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def load_hashed(name, expected):
    target = path(name)
    if k.sha(target) != expected:
        raise ValueError("Referenced artifact hash differs: " + str(target))
    return k.read(target)


def verify_context(context):
    for field in ("protocol_sha256", "evaluation_fingerprint", "saved_reference_inventory_sha256",
                  "reference_projection_contract_sha256", "identity_plan_sha256"):
        if not context.get(field):
            raise ValueError("Frozen evaluation context lacks " + field)
    if not context.get("required_source_sha256"):
        raise ValueError("Frozen evaluation source hashes required")
    for name, expected in context["required_source_sha256"].items():
        if k.sha(path(name)) != expected:
            raise ValueError("Frozen evaluation source changed: " + name)


def original_identity(instance_id, data):
    n = len(data["f"])
    original = {}
    for name in ("f", "p_bar", "t", "p_hat", "w"):
        values = [float(v) for v in data[name]]
        if len(values) != n or any(not math.isfinite(v) for v in values):
            raise ValueError("Invalid original KS coefficients")
        original[name] = values
    original["C"] = float(data["C"])
    original["budget_uncertainity_parameter"] = float(data["budget_uncertainity_parameter"])
    if not (n > 0 and math.isfinite(original["C"]) and original["C"] >= 0
            and 0 <= original["budget_uncertainity_parameter"] <= n):
        raise ValueError("Original KS zero-action/domain contract fails")
    data_sha = k.digest(original)
    problem = dict(application="ks", instance_id=instance_id, data=original,
                   objective="MIN original total first-stage plus optimal recourse cost",
                   uncertainty_domain="full continuous budgeted box [0,1]^n with sum<=Gamma")
    return dict(canonical_original_data_sha256=data_sha,
                canonical_original_problem_sha256=k.digest(problem), normalized_original_data=original)


def projected_reference(raw, n, contract, identity):
    raw = [float(v) for v in raw]
    out = dict(raw_x=raw, canonical_x=None, available=False, label="projected archived decision",
               projection_tolerance=contract["maximum_integrality_residual"],
               archived_runtime_matched=False)
    if len(raw) != n or any(not math.isfinite(v) for v in raw):
        return dict(out, reason="nonfinite_or_wrong_dimension")
    x = [round(v) for v in raw]
    residual = max(abs(a-b) for a, b in zip(raw, x))
    out["integrality_residual"] = residual
    if residual > contract["maximum_integrality_residual"] or any(v not in (0, 1) for v in x):
        return dict(out, reason="outside_frozen_reference_binary_gate")
    # Original first-stage domain is binary. y=r=0 satisfies all original
    # recourse constraints for every feasible uncertainty whenever C>=0.
    feasible = identity["normalized_original_data"]["C"] >= 0
    return dict(out, available=feasible, canonical_x=x if feasible else None,
                original_zero_action_robust_feasible=feasible,
                exact_binary_domain_checked=True, zero_action_y=[0]*n, zero_action_r=[0]*n,
                original_capacity=identity["normalized_original_data"]["C"],
                reason="fixed_projection_and_original_zero_action_feasibility_passed" if feasible else "original_zero_action_infeasible")


def checked_record(arm, protocol, records_dir, context, original_row, original_data):
    record_path = Path(records_dir) / (arm["arm_id"] + ".json")
    record = k.read(record_path)
    if record.get("schema_version") != "cnas_ks_primary_instance_record_v2":
        raise ValueError("Wrong KS canonical primary schema")
    for field in ("arm_id", "instance_id", "size", "reference_scale", "input_sha256"):
        if record.get(field) != arm[field]:
            raise ValueError("Frozen primary arm identity differs: " + field)
    if (record.get("execution_status") not in TERMINAL or record.get("capacity") != arm["K"]
            or record.get("protocol_sha256") != context["protocol_sha256"]):
        raise ValueError("Missing terminal status or wrong protocol/capacity")
    input_path = path(arm["input_path"])
    raw = load_hashed(input_path, arm["input_sha256"])
    if (raw["instance_id"] != arm["instance_id"] or raw["data"] != original_data
            or raw["reference_scale"] != original_row["scale"]["S_i"]):
        raise ValueError("Prepared evaluator input differs from original primary coefficients/scale")
    identity = original_identity(arm["instance_id"], raw["data"])
    native = None
    expected_native_fp = None
    if record.get("native_record_path"):
        native = load_hashed(record["native_record_path"], record["native_record_sha256"])
        if not record.get("completion_path"):
            raise ValueError("Committed native primary lacks completion artifact")
        complete = load_hashed(record["completion_path"], record["completion_sha256"])
        if complete.get("result_sha256") != record["native_record_sha256"]:
            raise ValueError("Committed KS native checksum differs")
        k.validate_native(native, complete, arm, protocol, context["protocol_sha256"])
        expected_native_fp = native.get("instance_fingerprint")
        if expected_native_fp is not None and not re.fullmatch("[0-9a-f]{64}", expected_native_fp):
            raise ValueError("Malformed actual native problem fingerprint")
        if record.get("primary_scope") is not None:
            if record["execution_status"] != "completed" or record["primary_scope"] != k.primary_scope(native, raw):
                raise ValueError("Actual accepted/global-best primary scope differs")
        elif record["execution_status"] == "completed" and native.get("primary_decision") is not None:
            raise ValueError("Completed native primary was silently dropped")
    else:
        if record["execution_status"] == "completed" or record.get("primary_scope") is not None:
            raise ValueError("Completed/scoped primary missing committed native artifact")
        if record.get("completion_path"):
            load_hashed(record["completion_path"], record["completion_sha256"])
    scope = record.get("primary_scope")
    if (record.get("primary_decision_id") != (scope["decision_id"] if scope else None)
            or (scope is not None and record.get("primary_robust_feasible") is not True)):
        raise ValueError("Canonical native primary decision identity differs")
    return dict(canonical=record, record_path=k.relative(record_path), record_sha256=k.sha(record_path),
                raw=raw, identity=identity, native=native, expected_native_problem_fingerprint=expected_native_fp)


def build_jobs(protocol, records_dir, context, output_dir):
    """Prepare all504 labels and one job per distinct canonical problem/x pair."""
    verify_context(context)
    if (protocol.get("application") != "ks" or protocol.get("stage") != "primary"
            or len(protocol.get("jobs", [])) != 504 or protocol.get("selected_capacity") not in (8, 16, 32)):
        raise ValueError("Frozen selected-capacity KS504 primary protocol required")
    if (protocol.get("application_calibration_passed") is not True
            or protocol.get("correctness_gate_passed") is not True):
        raise ValueError("Primary G2/G3 gates have not passed")
    g3 = protocol.get("g3", {})
    report = load_hashed(g3["selection_report_path"], g3["selection_report_sha256"])
    if (report.get("application") != "ks" or report.get("all_arms_terminal") is not True
            or report.get("invariant_anywhere") is not False or report.get("primary_launch_allowed") is not True
            or report.get("selected_capacity") != protocol["selected_capacity"]):
        raise ValueError("Passing frozen KS application selection required")
    identity_plan = load_hashed(context.get("identity_plan_path", k.relative(DEFAULT_IDENTITY)), context["identity_plan_sha256"])
    original_rows = {r["instance_id"]: r for r in identity_plan["instances"] if r["application"] == "ks"}
    arms = protocol["jobs"]
    if (len(original_rows) != 504 or len({a["arm_id"] for a in arms}) != 504
            or {a["instance_id"] for a in arms} != set(original_rows)):
        raise ValueError("KS primary identity set differs from original504")
    inventory = load_hashed(context.get("saved_reference_inventory_path", k.relative(DEFAULT_REFERENCE)), context["saved_reference_inventory_sha256"])
    references = {r["instance_id"]: r for r in inventory["records"] if r["application"] == "ks"}
    if set(references) != set(original_rows):
        raise ValueError("KS saved-reference identity set differs")
    contract = load_hashed(context.get("reference_projection_contract_path", k.relative(DEFAULT_PROJECTION)), context["reference_projection_contract_sha256"])
    if (contract.get("schema_version") != "cnas_archived_reference_projection_contract_v1"
            or contract.get("maximum_integrality_residual") != 1e-5
            or contract.get("independent_original_robust_feasibility_required") is not True):
        raise ValueError("Explicit approved archived-reference projection contract differs")
    containers, prepared = {}, []
    for arm in arms:
        row = original_rows[arm["instance_id"]]
        if (arm["K"] != protocol["selected_capacity"] or arm["size"] != row["size"]
                or arm["reference_scale"] != row["scale"]["S_i"] or arm["run_order"] != row["run_order"]):
            raise ValueError("Primary original capacity/input/scale/order mapping differs")
        if row["input_source"] not in containers:
            containers[row["input_source"]] = load_hashed(row["input_source"], row["source_container_sha256"])
        data = containers[row["input_source"]][arm["instance_id"]]
        prepared.append((arm, checked_record(arm, protocol, records_dir, context, row, data)))
    # No job is emitted until every planned case has an honest terminal record.
    if any(e["canonical"].get("algorithm_status") == "invariant_violation" for _, e in prepared):
        raise ValueError("invariant_violation: primary campaign requires investigation before G5")
    instances, unique = [], {}
    for arm, entry in prepared:
        record, original = entry["canonical"], entry["identity"]
        fp = original["canonical_original_problem_sha256"]
        native_scope = record.get("primary_scope")
        final_x = native_scope["x"] if native_scope else None
        reference = references[arm["instance_id"]]
        if k.sha(path(reference["artifact"])) != reference["sha256"]:
            raise ValueError("Changed preserved KS reference artifact")
        projected = projected_reference(reference["decision"]["original_x"], arm["size"], contract, original)
        methods = [dict(label="final", x=final_x, source=dict(canonical_record_path=entry["record_path"],
                        canonical_record_sha256=entry["record_sha256"], native_primary_scope=deepcopy(native_scope),
                        native_record_path=record.get("native_record_path"), native_record_sha256=record.get("native_record_sha256"),
                        actual_accepted_record=deepcopy(entry["native"].get("last_accepted")) if entry["native"] and native_scope and record.get("algorithm_status") != "valid_full_domain_gap" else None,
                        actual_global_return_record=deepcopy(entry["native"].get("global_gap")) if entry["native"] and native_scope and record.get("algorithm_status") == "valid_full_domain_gap" else None,
                        primary_selection="actual associated global-best on valid_full_domain_gap; otherwise actual last accepted")),
                   dict(label="neur2ro", x=projected["canonical_x"], source=dict(artifact=reference["artifact"],
                        artifact_sha256=reference["sha256"], archived_time_seconds=reference.get("archived_time_seconds"),
                        timing_comparability="descriptive cross-environment only; no new matched measurement", projection=projected))]
        for method in methods:
            x = method["x"]
            method["available"] = x is not None
            method["evaluation_key"] = None
            if x is None:
                continue
            if len(x) != arm["size"] or any(isinstance(v, bool) or v not in (0, 1) for v in x):
                raise ValueError("Noncanonical planned KS evaluation decision")
            key = k.digest(dict(canonical_original_problem_sha256=fp, x=x))
            scope = dict(x=x, decision_id=k.decision_id(fp, x), problem_fingerprint=fp,
                         problem_fingerprint_kind="canonical_original_coefficients_domain_and_instance_id_sha256",
                         canonical_original_data_sha256=original["canonical_original_data_sha256"],
                         expected_native_problem_fingerprint=entry["expected_native_problem_fingerprint"],
                         robust_feasible=True, domain=k.domain_record(entry["raw"]))
            scope["domain_sha256"] = k.digest(scope["domain"])
            job = unique.setdefault(key, dict(key=key, instance_id=arm["instance_id"], input_path=arm["input_path"],
                input_sha256=arm["input_sha256"], scope=scope, labels=[], posthoc_seconds=60,
                evaluation_fingerprint=context["evaluation_fingerprint"], required_source_sha256=context["required_source_sha256"],
                scope_of_bounds="full_continuous_original_uncertainty_set_conditional_numerical_bounds"))
            if job["input_sha256"] != arm["input_sha256"] or job["scope"] != scope:
                raise ValueError("Deduplicated KS problem/x identity contradiction")
            job["labels"].append(dict(instance_id=arm["instance_id"], label=method["label"]))
            method["evaluation_key"] = key
        instances.append(dict(instance_id=arm["instance_id"], arm_id=arm["arm_id"], size=arm["size"],
            reference_scale=arm["reference_scale"], run_order=arm["run_order"],
            execution_status=record["execution_status"], algorithm_status=record.get("algorithm_status"),
            total_online_seconds=record.get("total_online_seconds"), canonical_record_path=entry["record_path"],
            canonical_record_sha256=entry["record_sha256"], methods=methods,
            canonical_original_data_sha256=original["canonical_original_data_sha256"],
            canonical_original_problem_sha256=fp, expected_native_problem_fingerprint=entry["expected_native_problem_fingerprint"]))
    jobs = []
    for key, job in sorted(unique.items()):
        decision = Path(output_dir) / "decisions" / (key + ".json")
        write_json(decision, dict(x=job["scope"]["x"]))
        job.update(decision_path=k.relative(decision), decision_sha256=k.sha(decision))
        job["job_sha256"] = k.digest(job)
        write_json(Path(output_dir) / "jobs" / (key + ".json"), job)
        jobs.append(job)
    index = dict(schema_version="ks_primary_reference_common_job_index_v1", planned_instances=504,
                 planned_labels=["final", "neur2ro"], instances=instances, jobs=jobs, unique_decisions=len(jobs),
                 protocol_sha256=context["protocol_sha256"], source_context_sha256=k.digest(context),
                 evaluation_fingerprint=context["evaluation_fingerprint"], seconds_per_unique=60,
                 canonical_record_set_sha256=k.digest([dict(arm_id=v["arm_id"], sha256=v["canonical_record_sha256"]) for v in instances]),
                 missing_final=sum(not v["methods"][0]["available"] for v in instances),
                 optimization_calls=0, status="prepared_no_optimization_launched",
                 native_fingerprint_policy="Capture actual Julia fingerprint on evaluation; compare accepted/entered native fingerprint wherever available. Never imitate Julia repr.",
                 archived_scalar_objectives_used_as_quality=False)
    write_json(Path(output_dir) / "job_index.json", index)
    return index


def normalize_evaluation(native_path, process, job, interrupted=False):
    """Validate the unchanged native full-domain60s result, keeping wide intervals."""
    if job["job_sha256"] != k.digest({name: value for name, value in job.items() if name != "job_sha256"}):
        raise ValueError("Frozen common job canonical hash differs")
    for name, expected_hash in job["required_source_sha256"].items():
        if k.sha(path(name)) != expected_hash:
            raise ValueError("Frozen common evaluator source changed: " + name)
    scope = job["scope"]
    value = dict(schema_version="ks_primary_reference_common_interval_v1", complete=False,
                 eligible_robust_feasible=False, decision_id=scope["decision_id"], x=scope["x"],
                 problem_fingerprint=scope["problem_fingerprint"], problem_fingerprint_kind=scope["problem_fingerprint_kind"],
                 canonical_original_data_sha256=scope["canonical_original_data_sha256"],
                 native_problem_fingerprint=None, expected_native_problem_fingerprint=scope.get("expected_native_problem_fingerprint"),
                 domain_sha256=scope["domain_sha256"], objective_units="original_total_adverse_loss",
                 lower=None, upper=None, reward_lower=None, reward_upper=None,
                 evaluation_fingerprint=job["evaluation_fingerprint"], job_sha256=job["job_sha256"],
                 process=process, status="interrupted" if interrupted else "unavailable", posthoc_seconds=60,
                 online_time_included=False, scope=job["scope_of_bounds"], precision_target_met=False)
    native_path = Path(native_path)
    if native_path.exists():
        value.update(native_path=k.relative(native_path), native_sha256=k.sha(native_path))
    if interrupted or process.get("exit_code") != 0 or process.get("process_timeout") or not native_path.exists():
        if process.get("process_timeout"):
            value["status"] = "process_timeout"
        return value
    if (k.sha(path(job["input_path"])) != job["input_sha256"]
            or k.sha(path(job["decision_path"])) != job["decision_sha256"]):
        raise ValueError("invariant_violation: frozen common input/decision file changed")
    raw = k.read(path(job["input_path"]))
    identity = original_identity(job["instance_id"], raw["data"])
    if (identity["canonical_original_problem_sha256"] != scope["problem_fingerprint"]
            or identity["canonical_original_data_sha256"] != scope["canonical_original_data_sha256"]
            or k.read(path(job["decision_path"])) != dict(x=scope["x"])):
        raise ValueError("invariant_violation: planned original problem/decision differs")
    native = k.read(native_path)
    native_fp = native.get("problem_fingerprint")
    expected = scope.get("expected_native_problem_fingerprint")
    if (native.get("x") != scope["x"] or native.get("instance_id") != job["instance_id"]
            or native.get("input_sha256") != job["input_sha256"] or native.get("decision_sha256") != job["decision_sha256"]
            or not isinstance(native_fp, str) or not re.fullmatch("[0-9a-f]{64}", native_fp)
            or (expected is not None and expected != native_fp)
            or native.get("common_posthoc_limit_seconds") != 60
            or native.get("master_block_capacity_applicable") is not False
            or native.get("scope") != job["scope_of_bounds"]
            or any(native.get("uncertainty_domain", {}).get(name) != v for name, v in scope["domain"].items() if name != "application")):
        raise ValueError("invariant_violation: common evaluator original input/x/domain/native fingerprint scope differs")
    lo, hi = native.get("lower"), native.get("upper")
    finite = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    if finite(lo) and finite(hi) and lo > hi:
        raise ValueError("invariant_violation: inverted full-domain KS interval")
    if native.get("cost_interval") != [lo, hi] or native.get("reward_interval") != [(-hi if finite(hi) else None), (-lo if finite(lo) else None)]:
        raise ValueError("invariant_violation: inconsistent original total cost/reward interval units")
    feasible = native.get("robust_feasible") is True and scope["robust_feasible"] is True
    status = native.get("status")
    complete = finite(lo) and finite(hi) and feasible and status != "invariant_violation"
    value.update(complete=complete, eligible_robust_feasible=feasible, status=status, lower=lo, upper=hi,
                 native_problem_fingerprint=native_fp, native_decision_id=native.get("decision_id"),
                 reward_lower=-hi if finite(hi) else None, reward_upper=-lo if finite(lo) else None,
                 elapsed_seconds=native.get("elapsed_seconds"), native_process_wall_seconds=native.get("process_wall_seconds"),
                 precision_target_met=status == "pricing_interval_target", finite_wide_interval_eligible=complete,
                 conditional_numerical_bound_assumption=True)
    return value


def normalize_records(index, evaluations_dir):
    """Keep all504 cases and both labels, even when no decision/evaluation exists."""
    if index.get("schema_version") != "ks_primary_reference_common_job_index_v1" or len(index["instances"]) != 504:
        raise ValueError("Full original KS504 common job index required")
    jobs = {v["key"]: v for v in index["jobs"]}
    evaluations = {}
    for key, job in jobs.items():
        target = Path(evaluations_dir) / key / "canonical_evaluation.json"
        if not target.exists():
            evaluations[key] = None
            continue
        value = k.read(target)
        for field, expected in (("job_sha256", job["job_sha256"]), ("decision_id", job["scope"]["decision_id"]),
                                ("problem_fingerprint", job["scope"]["problem_fingerprint"]),
                                ("evaluation_fingerprint", job["evaluation_fingerprint"])):
            if value.get(field) != expected:
                raise ValueError("Canonical common evaluation identity differs: " + field)
        if value.get("native_path"):
            if k.sha(path(value["native_path"])) != value["native_sha256"]:
                raise ValueError("Referenced common evaluation native artifact changed")
            recomputed = normalize_evaluation(path(value["native_path"]), value["process"], job,
                                               interrupted=value.get("status") == "interrupted")
            if recomputed != value:
                raise ValueError("Canonical common interval differs from verified native result")
        elif value.get("complete") is True:
            raise ValueError("Complete common interval lacks original native evidence")
        evaluations[key] = dict(value, record_path=k.relative(target), record_sha256=k.sha(target))
    records, flat = [], []
    for instance in index["instances"]:
        row = deepcopy(instance)
        for method in row["methods"]:
            method["common_evaluation"] = evaluations.get(method["evaluation_key"]) if method["available"] else None
            evaluated = method["common_evaluation"] or {}
            job = jobs.get(method["evaluation_key"])
            flat.append(dict(application="ks", instance_id=row["instance_id"], label=method["label"],
                size=row["size"], reference_scale=row["reference_scale"], available=method["available"],
                decision_id=job["scope"]["decision_id"] if job else None,
                returned_primary_decision_id=(method["source"].get("native_primary_scope") or {}).get("decision_id") if method["label"] == "final" else None,
                lower=evaluated.get("lower"), upper=evaluated.get("upper"), complete=evaluated.get("complete") is True,
                eligible_robust_feasible=evaluated.get("eligible_robust_feasible"), objective_units="original_total_adverse_loss",
                domain_sha256=job["scope"]["domain_sha256"] if job else None,
                problem_fingerprint=row["canonical_original_problem_sha256"],
                problem_fingerprint_kind="canonical_original_coefficients_domain_and_instance_id_sha256",
                native_problem_fingerprint=evaluated.get("native_problem_fingerprint"),
                source_evidence=dict(canonical_record_path=row["canonical_record_path"], canonical_record_sha256=row["canonical_record_sha256"],
                    method_source=deepcopy(method["source"]), common_record_path=evaluated.get("record_path"),
                    native_record_path=method["source"].get("native_record_path"), native_record_sha256=method["source"].get("native_record_sha256"),
                    common_record_sha256=evaluated.get("record_sha256"), native_path=evaluated.get("native_path"),
                    native_sha256=evaluated.get("native_sha256"))))
        row["paired_complete"] = all((m.get("common_evaluation") or {}).get("complete") is True for m in row["methods"])
        records.append(row)
    return dict(schema_version="ks504_primary_reference_common_records_v1", planned_instances=504,
                planned_method_labels=1008, records=records, flat_records=flat, unique_evaluations=len(jobs),
                evaluation_fingerprint=index["evaluation_fingerprint"], protocol_sha256=index["protocol_sha256"],
                common_job_index_sha256=k.digest(index),
                paired_complete=sum(r["paired_complete"] for r in records),
                unavailable_primary=sum(not r["methods"][0]["available"] for r in records),
                objective_units="original_total_adverse_loss", optimization_calls_by_normalizer=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("build", "normalize"), required=True)
    ap.add_argument("--protocol", type=Path)
    ap.add_argument("--records-dir", type=Path)
    ap.add_argument("--context", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--evaluations-dir", type=Path)
    args = ap.parse_args()
    if args.mode == "build":
        if args.protocol is None or args.records_dir is None or args.context is None:
            raise ValueError("Build requires frozen protocol, records and context")
        context = k.read(args.context)
        if k.sha(args.protocol) != context["protocol_sha256"]:
            raise ValueError("Frozen protocol file hash differs")
        result = build_jobs(k.read(args.protocol), args.records_dir, context, args.output_dir)
        print(json.dumps(dict(status=result["status"], instances=504, unique=result["unique_decisions"])))
    else:
        if args.evaluations_dir is None:
            raise ValueError("Normalize requires --evaluations-dir")
        result = normalize_records(k.read(args.output_dir / "job_index.json"), args.evaluations_dir)
        write_json(args.output_dir / "primary_reference_common_records.json", result)
        print(json.dumps(dict(status="normalized_no_optimizer", planned=504, paired_complete=result["paired_complete"])))


if __name__ == "__main__":
    main()
