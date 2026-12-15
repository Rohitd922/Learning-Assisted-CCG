"""Solver-free primary CB bridge: final/Neur2RO/K10 on one exact common union.

All reference points (including K2 and K5) and all new admitted points are
included.  No comparator is reoptimized, no native diagnostic is substituted for
an absent primary return, and no posthoc optimizer is launched by this module.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.cnas_repaired_20261205_v3.evaluation import build_cb_calibration_jobs as pilot
from experiments.cnas_repaired_20261205_v3.evaluation.common_cb import (
    DEFAULT_CORE, decision_id, digest, exact_point, point_id, write_json, make_union)

BASE = ROOT / "experiments/cnas_repaired_20261205_v3"
DEFAULT_INVENTORY = BASE / "evaluation/saved_reference_inventory_g0_v1.json"
DEFAULT_PROJECTION = BASE / "evaluation/archived_reference_projection_contract_v1.json"
MAIN_LABELS = ("final", "neur2ro", "k10")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def original_data(path):
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    n = int(rows[0][1])
    if len(rows) != 3 + 2*n:
        raise ValueError("Malformed original CB input")
    return dict(size=n, budget=float(rows[0][3]), costs=list(map(float, rows[1])),
                phi=[list(map(float, row)) for row in rows[3:3+n]])


def robust_projection(raw, instance, contract):
    """Archived-reference projection, separate from online validation tolerance."""
    raw = [float(v) for v in raw]
    if len(raw) != instance["size"] or not raw or any(not math.isfinite(v) for v in raw):
        return dict(raw_x=raw, canonical_x=None, available=False, reason="nonfinite_or_wrong_dimension")
    canonical = [round(v) for v in raw]
    residual = max(abs(a-b) for a, b in zip(raw, canonical))
    out = dict(raw_x=raw, integrality_residual=residual,
               projection_tolerance=contract["maximum_integrality_residual"],
               label="projected archived decision", canonical_x=None, available=False,
               matched_archived_optimization_problem_established=False)
    if residual > contract["maximum_integrality_residual"] or any(v not in (0, 1) for v in canonical):
        return dict(out, reason="outside_frozen_reference_binary_gate")
    # Exactly the original costs(np.ones(4)) Float64 computation; rational sums
    # independently check the resulting original coefficients, without GP imports.
    import numpy as np
    matrix = np.asarray(instance["phi"], dtype=float)
    if matrix.shape != (len(raw), 4) or np.any(matrix < 0):
        raise ValueError("Original worst-corner monotonicity assumptions differ")
    costs = np.asarray(instance["costs"], dtype=float) * (1.0 + matrix @ np.ones(4) / 2.0)
    total = sum((Fraction.from_float(float(c))*int(x) for c, x in zip(costs, canonical)), Fraction())
    slack = Fraction.from_float(instance["budget"]) - total
    out.update(robust_first_stage_feasible=slack >= 0, worst_cost=float(total),
               original_fractional_budget=instance["budget"], exact_budget_slack=float(slack),
               coefficient_check="Exact rational sum of original computed Float64 costs at +1 corner")
    if slack < 0:
        return dict(out, reason="projected_reference_fails_original_robust_fractional_budget")
    return dict(out, canonical_x=canonical, decision_id=decision_id(canonical), available=True,
                reason="fixed_projection_and_independent_original_robust_check_passed")


def checked_primary(arm, records_dir, context):
    path = Path(records_dir) / (arm["arm_id"] + ".json")
    record = read(path)
    if record.get("schema_version") != "cnas_cb_primary_instance_record_v2":
        raise ValueError("Wrong canonical primary schema")
    for key in ("arm_id", "instance_id", "reference_scale", "input_sha256"):
        if record.get(key) != arm[key]:
            raise ValueError("Frozen primary identity differs: " + key)
    if (record.get("capacity") != arm["K"] or record.get("protocol_sha256") != context["protocol_sha256"]
            or record.get("execution_status") not in pilot.TERMINAL):
        raise ValueError("Missing terminal primary status or wrong protocol/capacity")
    if pilot.file_sha(pilot.path_in_repo(arm["input_path"])) != arm["input_sha256"]:
        raise ValueError("Changed original primary input")
    native = None
    if record.get("native_record_path"):
        wrapper = pilot.load_hashed(record["native_record_path"], record["native_record_sha256"])
        if (wrapper.get("schema_version") != "cnas_calibrated_capital_attempt_v2"
                or wrapper.get("settings", {}).get("block_capacity") != arm["K"]
                or wrapper.get("input_sha256") != arm["input_sha256"]
                or wrapper.get("protocol_sha256") != context["protocol_sha256"]):
            raise ValueError("Native primary wrapper scope differs")
        native = wrapper.get("result")
        if native is None:
            if record["execution_status"] == "completed":
                raise ValueError("Completed primary wrapper lacks typed result")
        elif native.get("schema_version") != "cnas_calibrated_capital_result_v2":
            raise ValueError("Wrong typed primary result")
        elif native.get("phase") == "instance_setup_budget" and native.get("algorithm_entered") is False:
            if (native.get("status") != "budget" or record.get("algorithm_status") != "budget"
                    or native.get("primary_decision") is not None or native.get("archive") != {}
                    or native.get("reference_scale") is not None or native.get("fingerprint") is not None
                    or native.get("settings", {}).get("block_capacity") != arm["K"]):
                raise ValueError("Inconsistent explicitly typed primary setup budget")
            native = None
        elif (native.get("reference_scale") != arm["reference_scale"]
                or native.get("settings", {}).get("block_capacity") != arm["K"]
                or native.get("fingerprint") != pilot.original_cb_fingerprint(pilot.path_in_repo(arm["input_path"]))
                or native.get("status") != record.get("algorithm_status")):
            raise ValueError("Native primary identity/scale/status differs")
        if native and native.get("primary_decision") is not None:
            primary = native["primary_decision"]
            decision_id(primary["x"])
            if (len(primary["x"]) != arm["size"]
                    or native.get("primary_robust_feasibility", {}).get("feasible") is not True
                    or not set(primary["pool_ids"]).issubset(native["archive"])):
                raise ValueError("invariant_violation: primary return lacks original accepted feasible scope")
    elif record["execution_status"] == "completed":
        raise ValueError("Completed primary missing native artifact")
    if record.get("diagnostic_native_record_path"):
        diagnostic = pilot.path_in_repo(record["diagnostic_native_record_path"])
        if pilot.file_sha(diagnostic) != record["diagnostic_native_record_sha256"]:
            raise ValueError("Referenced diagnostic native artifact hash differs")
    if record.get("completion_record_path"):
        complete = pilot.load_hashed(record["completion_record_path"], record["completion_record_sha256"])
        if record.get("native_record_path") and complete.get("result_sha256") != record["native_record_sha256"]:
            raise ValueError("Committed native completion checksum differs")
    return dict(canonical=record, native=native, record_path=rel(path), record_sha256=pilot.file_sha(path))


def reference_payload(reference, data, contract):
    decisions, points, audits = {}, [], []
    for method in reference["methods"]:
        if method.get("available", True) is False:
            continue
        artifact = pilot.path_in_repo(method["artifact"])
        if pilot.file_sha(artifact) != method["sha256"]:
            raise ValueError("Changed archived comparator artifact")
        projected = robust_projection(method["decision"]["original_x"], data, contract)
        provenance = dict(method=method["method"], artifact=method["artifact"], artifact_sha256=method["sha256"],
                          archived_time_seconds=method.get("archived_time_seconds"),
                          archived_optimization_compatibility=reference["archived_optimization_compatibility"],
                          matched_runtime_claim_allowed=False, projection=projected)
        audits.append(provenance)
        if method["method"] in MAIN_LABELS:
            decisions[method["method"]] = dict(label=method["method"], x=projected["canonical_x"], source=provenance)
    for item in reference.get("reference_points", []):
        points.append(dict(xi=exact_point(item["xi"]), provenance=dict(
            source=item.get("source"), instance_id=reference["instance_id"],
            scope="All preserved reference uncertainty points, including K2 and K5")))
    for label in ("neur2ro", "k10"):
        decisions.setdefault(label, dict(label=label, x=None, source=dict(reason="archived_reference_unavailable")))
    return decisions, points, audits


def instance_job(arm, entry, reference, context, contract):
    fp = pilot.original_cb_fingerprint(pilot.path_in_repo(arm["input_path"]))
    data = original_data(pilot.path_in_repo(arm["input_path"]))
    refs, points, audits = reference_payload(reference, data, contract)
    native, record = entry["native"], entry["canonical"]
    primary = native.get("primary_decision") if native else None
    source = dict(canonical_record_path=entry["record_path"], canonical_record_sha256=entry["record_sha256"],
                  native_record_path=record.get("native_record_path"), native_record_sha256=record.get("native_record_sha256"),
                  algorithm_status=record.get("algorithm_status"), capacity=arm["K"])
    if primary:
        source.update(accepted_pool_version=primary["pool_version"], accepted_pool_ids=primary["pool_ids"],
                      accepted_level=primary["z"], accepted_for_current_pool=native.get("accepted_for_current_pool"))
    decisions = [dict(label="final", x=primary["x"] if primary else None, source=source), refs["neur2ro"], refs["k10"]]
    admitted = []
    if native:
        for sid, coords in sorted(native["archive"].items()):
            coords = exact_point(coords)
            if point_id(fp, coords) != sid:
                raise ValueError("Exact admitted primary scenario identity differs")
            admitted.append(dict(xi=coords, provenance=dict(source, archive_id=sid,
                                 archive_provenance=native.get("archive_provenance", {}).get(sid))))
    job = dict(schema_version="cb_common_union_job_v1", instance_id=arm["instance_id"],
               instance_path=arm["input_path"], instance_sha256=arm["input_sha256"], problem_fingerprint=fp,
               settings_block_capacity=arm["K"], core_path=context.get("core_path", rel(DEFAULT_CORE)),
               core_sha256=context["core_sha256"], evaluation_fingerprint=context["evaluation_fingerprint"],
               required_source_sha256=context["required_source_sha256"], decisions=decisions,
               reference_scenarios=points, admitted_scenarios=admitted,
               reference_projection_contract_sha256=context["reference_projection_contract_sha256"],
               saved_reference_inventory_sha256=context["saved_reference_inventory_sha256"],
               online_protocol_sha256=context["protocol_sha256"], posthoc_seconds_per_unique_decision=300,
               scope="Identical finite common union; original fractional-budget quality; no full-box or matched-runtime claim",
               reference_projection_audit=audits)
    if context.get("runtime_site_packages"):
        job["runtime_site_packages"] = context["runtime_site_packages"]
    return job


def build_jobs(plan, records_dir, context, output_dir):
    pilot.verify_context(context)
    if (plan.get("schema_version") != "cb_selected_primary_data_plan_v1" or len(plan.get("arms", [])) != 250
            or len({r["instance_id"] for r in plan["arms"]}) != 250):
        raise ValueError("Exact selected-capacity250 primary plan required")
    report = pilot.load_hashed(plan["selection_report_path"], plan["selection_report_sha256"])
    if (report.get("application") != "cb" or report.get("primary_launch_allowed") is not True
            or report.get("all_arms_terminal") is not True or report.get("invariant_anywhere") is not False
            or report.get("selected_capacity") != plan["selected_capacity"]):
        raise ValueError("Primary jobs lack a passing frozen application selection")
    identity = pilot.load_hashed(plan["identity_order_plan_path"], plan["identity_order_plan_sha256"])
    original = {r["instance_id"]: r for r in identity["instances"] if r["application"] == "cb"}
    if len(original) != 250 or set(original) != {r["instance_id"] for r in plan["arms"]}:
        raise ValueError("Primary identity set differs from the frozen original250")
    for arm in plan["arms"]:
        row = original[arm["instance_id"]]
        if (arm["input_path"] != row["input_source"] or arm["input_sha256"] != row["input_sha256"]
                or arm["size"] != row["size"] or arm["reference_scale"] != row["scale"]["S_i"]
                or arm["run_order"] != row["run_order"]):
            raise ValueError("Primary instance/input/scale/order mapping differs from the frozen inventory")
    inventory = pilot.load_hashed(context.get("saved_reference_inventory_path", rel(DEFAULT_INVENTORY)),
                                  context["saved_reference_inventory_sha256"])
    contract = pilot.load_hashed(context.get("reference_projection_contract_path", rel(DEFAULT_PROJECTION)),
                                 context["reference_projection_contract_sha256"])
    if (contract.get("schema_version") != "cnas_archived_reference_projection_contract_v1"
            or contract.get("maximum_integrality_residual") != 1e-5
            or contract.get("independent_original_robust_feasibility_required") is not True):
        raise ValueError("Explicit approved archived-reference projection contract differs")
    references = {r["instance_id"]: r for r in inventory["records"] if r["application"] == "cb"}
    if set(references) != {r["instance_id"] for r in plan["arms"]}:
        raise ValueError("Saved references and primary250 identity sets differ")
    entries = [(arm, checked_primary(arm, records_dir, context)) for arm in plan["arms"]]
    if any(arm["K"] != plan["selected_capacity"] for arm, _ in entries):
        raise ValueError("Primary capacity differs across frozen instances")
    jobs = []
    for arm, entry in entries:
        job = instance_job(arm, entry, references[arm["instance_id"]], context, contract)
        path = Path(output_dir) / "jobs" / (arm["instance_id"] + ".json")
        write_json(path, job)
        jobs.append(dict(instance_id=arm["instance_id"], run_order=arm["run_order"], job_path=rel(path),
                         job_sha256=digest(job), job_file_sha256=pilot.file_sha(path),
                         size=arm["size"], reference_scale=arm["reference_scale"],
                         canonical_record_path=entry["record_path"], canonical_record_sha256=entry["record_sha256"],
                         execution_status=entry["canonical"]["execution_status"],
                         algorithm_status=entry["canonical"].get("algorithm_status"),
                         total_online_seconds=entry["canonical"].get("total_online_seconds"),
                         available_labels=[r["label"] for r in job["decisions"] if r["x"] is not None]))
    index = dict(schema_version="cb_primary_common_job_index_v1", planned_instances=250,
                 planned_main_labels=list(MAIN_LABELS), jobs=jobs, optimization_calls=0,
                 source_context_sha256=digest(context), protocol_sha256=context["protocol_sha256"],
                 selected_capacity=plan["selected_capacity"], selection_report_sha256=plan["selection_report_sha256"],
                 status="prepared_no_optimization_launched")
    write_json(Path(output_dir) / "job_index.json", index)
    return index


def normalize_records(index, evaluations_dir):
    """Expose750 fixed labels without dropping failed/absent/partial outcomes."""
    if (index.get("schema_version") != "cb_primary_common_job_index_v1" or len(index.get("jobs", [])) != 250
            or len({j["instance_id"] for j in index["jobs"]}) != 250):
        raise ValueError("Full original CB250 common job index required")
    records, flat, core_cache = [], [], {}
    for entry in index["jobs"]:
        job = pilot.load_hashed(entry["job_path"], entry["job_file_sha256"])
        if digest(job) != entry["job_sha256"]:
            raise ValueError("Common job canonical identity changed")
        if pilot.file_sha(pilot.path_in_repo(entry["canonical_record_path"])) != entry["canonical_record_sha256"]:
            raise ValueError("Referenced primary record changed")
        folder = Path(evaluations_dir) / entry["instance_id"]
        summary_path = folder / "summary.json"
        summary = read(summary_path) if summary_path.exists() else None
        if summary and (summary.get("job_sha256") != entry["job_sha256"] or not summary.get("domain_sha256")):
            raise ValueError("Common summary belongs to a different frozen job/domain")
        expected_union = None
        if summary:
            core_key = (job.get("core_path", rel(DEFAULT_CORE)), job["core_sha256"])
            if core_key not in core_cache:
                core_cache[core_key] = pilot.load_hashed(*core_key)
            expected_union = make_union(job["problem_fingerprint"], core_cache[core_key],
                                        references=job["reference_scenarios"], admitted=job["admitted_scenarios"])
            if summary["domain_sha256"] != expected_union["domain_sha256"]:
                raise ValueError("Common summary domain omits or changes the frozen full finite union")
            if (folder / "union.json").exists() and digest(read(folder / "union.json")) != digest(expected_union):
                raise ValueError("Recorded common union differs from the frozen job's exact coordinates/provenance")
        methods = []
        for planned in job["decisions"]:
            did = decision_id(planned["x"]) if planned["x"] is not None else None
            evaluated = summary.get("decisions", {}).get(did) if summary and did else None
            if evaluated is not None:
                target = folder / ("decision_" + did + ".json")
                actual = read(target)
                if any(actual.get(k) != v for k, v in evaluated.items()):
                    raise ValueError("Common summary differs from immutable original decision evaluation")
                if (actual.get("decision_id") != did or actual.get("problem_fingerprint") != job["problem_fingerprint"]
                        or actual.get("domain_sha256") != summary["domain_sha256"]
                        or actual.get("planned_points") != expected_union["planned_points"]
                        or actual.get("job_sha256") != entry["job_sha256"]
                        or actual.get("evaluator_fingerprint") != job["evaluation_fingerprint"]
                        or actual.get("objective_units") != "original_total_adverse_loss"):
                    raise ValueError("Common decision evaluation identity/units differ")
                if actual.get("complete") is True:
                    lo, hi = actual.get("lower"), actual.get("upper")
                    if (not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (lo, hi)) or lo > hi
                            or actual.get("eligible_robust_feasible") is not True
                            or actual.get("covered_points") != actual.get("planned_points")):
                        raise ValueError("invariant_violation: complete finite-union claim lacks valid full coverage/endpoints")
                evaluated = dict(evaluated, record_path=rel(target), record_sha256=pilot.file_sha(target),
                                 summary_path=rel(summary_path), summary_sha256=pilot.file_sha(summary_path))
            item = dict(label=planned["label"], x=planned["x"], decision_id=did,
                        available=did is not None, source=deepcopy(planned.get("source")), common_evaluation=evaluated)
            methods.append(item)
            interval = evaluated or {}
            flat.append(dict(application="cb", instance_id=entry["instance_id"], label=planned["label"],
                size=entry["size"], reference_scale=entry["reference_scale"], decision_id=did, available=did is not None,
                returned_primary_decision_id=did if planned["label"] == "final" else None,
                lower=interval.get("lower"), upper=interval.get("upper"), complete=interval.get("complete") is True,
                eligible_robust_feasible=interval.get("eligible_robust_feasible"), objective_units="original_total_adverse_loss",
                domain_sha256=interval.get("domain_sha256"), problem_fingerprint=job["problem_fingerprint"],
                source_evidence=dict(canonical_record_path=entry["canonical_record_path"],
                    canonical_record_sha256=entry["canonical_record_sha256"], method_source=deepcopy(planned.get("source")),
                    native_record_path=planned.get("source", {}).get("native_record_path"),
                    native_record_sha256=planned.get("source", {}).get("native_record_sha256"),
                    common_record_path=interval.get("record_path"), common_record_sha256=interval.get("record_sha256"),
                    summary_path=interval.get("summary_path"), summary_sha256=interval.get("summary_sha256"))))
        records.append(dict(instance_id=entry["instance_id"], size=entry["size"], reference_scale=entry["reference_scale"],
                            execution_status=entry["execution_status"], algorithm_status=entry["algorithm_status"],
                            total_online_seconds=entry.get("total_online_seconds"), methods=methods,
                            paired_complete=all((m.get("common_evaluation") or {}).get("complete") is True for m in methods)))
    return dict(schema_version="cb250_primary_reference_common_records_v1", planned_instances=250,
                planned_method_labels=750, records=records, flat_records=flat, common_job_index_sha256=digest(index),
                protocol_sha256=index["protocol_sha256"], objective_units="original_total_adverse_loss",
                paired_complete=sum(r["paired_complete"] for r in records), optimization_calls_by_normalizer=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("build", "normalize"), default="build")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--records-dir", type=Path)
    ap.add_argument("--context", type=Path)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--evaluations-dir", type=Path)
    args = ap.parse_args()
    if args.mode == "build":
        if args.plan is None or args.records_dir is None or args.context is None:
            raise ValueError("Build requires selected plan, terminal records and frozen context")
        result = build_jobs(read(args.plan), args.records_dir, read(args.context), args.output_dir)
        print(json.dumps(dict(status=result["status"], instances=len(result["jobs"]), optimization_calls=0)))
    else:
        if args.evaluations_dir is None:
            raise ValueError("Normalize requires --evaluations-dir")
        result = normalize_records(read(args.output_dir / "job_index.json"), args.evaluations_dir)
        write_json(args.output_dir / "primary_reference_common_records.json", result)
        print(json.dumps(dict(status="normalized_no_optimizer", planned=250, paired_complete=result["paired_complete"])))


if __name__ == "__main__":
    main()
