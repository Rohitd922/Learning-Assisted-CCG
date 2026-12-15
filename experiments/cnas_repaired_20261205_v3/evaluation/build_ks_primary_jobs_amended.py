"""Additive KS G5 builder with truthful user-amended calibration authorization.

The original data, record, reference, identity and numerical interval helpers
are imported unchanged. Only the scheduling authorization preamble changes.
"""
from experiments.cnas_repaired_20261205_v3.evaluation.build_ks_primary_jobs import *


def build_jobs(protocol, records_dir, context, output_dir):
    verify_context(context)
    from experiments.cnas_repaired_20261205_v3.run_ks_primary_amended import check_primary_protocol
    check_primary_protocol(protocol)
    if protocol.get("correctness_gate_passed") is not True:
        raise ValueError("Unchanged source-bound numerical correctness gate required")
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
