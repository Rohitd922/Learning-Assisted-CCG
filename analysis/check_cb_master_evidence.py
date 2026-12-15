"""Verify compact extracts of the original CB master histories, without solvers.

The default check uses only distributed files.  With --source-workspace and
--terminal-manifest, the same extracts are independently rebuilt from the saved
original records; neither code path launches numerical work.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/capital_budgeting_master_evidence"
COMPARISONS = ROOT / "results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv"
MANIFEST_SHA256 = "28db9100de202b0af75655c2b479d1341f05a2737a505be7ff5e5d012cf084f3"
EXPECTED_CASES = {(n, seed) for n in (10, 20, 30, 40, 50) for seed in range(1, 51)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def aggregate(cases, solves, comparisons):
    """Require complete, unique coverage before producing any aggregate."""
    case_keys = [(int(row["project_count"]), int(row["seed"])) for row in cases]
    require(len(case_keys) == len(set(case_keys)), "duplicate terminal case")
    require(set(case_keys) == EXPECTED_CASES, "missing or unexpected terminal cases")
    comparison_map = {(int(row["project_count"]), int(row["seed"])): row for row in comparisons}
    require(len(comparisons) == 250 and set(comparison_map) == EXPECTED_CASES,
            "comparison coverage differs")
    by_case = defaultdict(list)
    seen = set()
    for row in solves:
        key = (int(row["project_count"]), int(row["seed"]))
        require(key in EXPECTED_CASES, "solve has unexpected case")
        identity = (key, int(row["attempt"]), int(row["solve_index"]))
        require(identity not in seen, "duplicate master solve")
        seen.add(identity)
        active = int(row["active_scenarios"])
        require(1 <= active <= 16, "invalid active-scenario count")
        dimensions = int(row["project_count"]) + 1 + int(row["project_count"]) * active
        for field in ("logged_variables", "logged_variables_after", "recorded_expected_variables_before", "reconstructed_variables"):
            require(int(row[field]) == dimensions, f"master dimension mismatch: {field}")
        require(int(row["master_accuracy_refinement"]) >= 0, "invalid refinement")
        by_case[key].append(row)
    require(set(by_case) == EXPECTED_CASES, "missing case solve history")
    for case, key in zip(cases, case_keys):
        comparison = comparison_map[key]
        require(case["instance_id"] == comparison["instance_id"] == f"n{key[0]}_seed{key[1]}", "case identity mismatch")
        require(case["decision_id"] == comparison["dla_ccg_decision_id"], "reported decision changed")
        seconds = float(case["algorithm_seconds"])
        require(math.isfinite(seconds) and seconds == float(comparison["dla_ccg_algorithm_seconds"]), "reported time changed")
        history = sorted(by_case[key], key=lambda row: int(row["solve_index"]))
        require([int(row["solve_index"]) for row in history] == list(range(1, len(history) + 1)), "incomplete solve sequence")
        require(all(int(row["attempt"]) == int(case["selected_attempt"]) for row in history), "attempt binding mismatch")
        require(all(row["instance_id"] == case["instance_id"] and row["source_native_sha256"] == case["source_native_sha256"] for row in history), "native-record binding mismatch")
        require(int(case["master_solves"]) == len(history), "master count mismatch")
        require(int(case["accuracy_refinement_solves"]) == sum(int(row["master_accuracy_refinement"]) > 0 for row in history), "refinement count mismatch")
        require(int(case["peak_active_scenarios"]) == max(int(row["active_scenarios"]) for row in history), "peak active count mismatch")
        require(int(case["logged_maximum_variables"]) == int(case["recorded_maximum_variables"]) == max(int(row["logged_variables"]) for row in history), "maximum variable count mismatch")
        require(1 <= int(case["final_active_scenarios"]) <= int(case["final_pool_scenarios"]), "pool and active counts inconsistent")
        last_index = int(case["final_active_last_solve_index"])
        require(int(history[last_index - 1]["active_scenarios"]) == int(case["final_active_scenarios"]), "final active history mismatch")
        require(int(history[last_index - 1]["model_version"]) == int(case["final_active_model_version"]), "final model binding mismatch")
        require(int(case["recorded_attempt_count"]) == 1 and int(case["prior_operational_attempts"]) == 0, "unexpected retry accounting")
        require(int(case["final_pool_acceptance_verified"]) == 1, "unverified final pool")
    maximum_active = max(int(row["active_scenarios"]) for row in solves)
    maximum_variables = max(int(row["logged_variables"]) for row in solves)
    maximum_pool = max(int(row["final_pool_scenarios"]) for row in cases)
    maxima = lambda field, value: [dict(instance_id=row["instance_id"], solve_index=int(row["solve_index"]), model_version=int(row["model_version"]), active_scenarios=int(row["active_scenarios"]), logged_variables=int(row["logged_variables"])) for row in solves if int(row[field]) == value]
    return dict(
        terminal_cases=len(cases), missing_cases=[], duplicate_cases=[],
        cases_per_size={str(n): sum(key[0] == n for key in case_keys) for n in (10, 20, 30, 40, 50)},
        final_pool_scenarios_mean=sum(int(row["final_pool_scenarios"]) for row in cases) / len(cases),
        final_pool_scenarios_maximum=maximum_pool,
        final_pool_maximum_cases=[dict(instance_id=row["instance_id"], final_pool_scenarios=int(row["final_pool_scenarios"]), final_active_scenarios=int(row["final_active_scenarios"]), final_active_last_solve_index=int(row["final_active_last_solve_index"]), final_active_model_version=int(row["final_active_model_version"])) for row in cases if int(row["final_pool_scenarios"]) == maximum_pool],
        final_active_scenarios_mean=sum(int(row["final_active_scenarios"]) for row in cases) / len(cases),
        final_active_scenarios_maximum=max(int(row["final_active_scenarios"]) for row in cases),
        maximum_active_scenarios=maximum_active,
        maximum_active_solves=maxima("active_scenarios", maximum_active),
        master_solves_total=len(solves),
        initial_accuracy_solves=sum(int(row["master_accuracy_refinement"]) == 0 for row in solves),
        accuracy_refinement_solves=sum(int(row["master_accuracy_refinement"]) > 0 for row in solves),
        solver_status_counts=dict(sorted(Counter(row["solver_status"] for row in solves).items())),
        maximum_logged_master_variables=maximum_variables,
        maximum_variable_solves=maxima("logged_variables", maximum_variables),
        observed_dimensions_checked=len(solves), observed_dimension_mismatches=0,
        selected_attempts=sum(int(row["recorded_attempt_count"]) for row in cases),
        selected_cases_with_prior_operational_attempts=0,
        decision_comparisons_unchanged=len(cases), time_comparisons_unchanged=len(cases))


def extract_original(workspace, manifest_path):
    """Re-extract explicit fields from SHA-bound saved records, read-only."""
    workspace = workspace.resolve()
    payload = manifest_path.read_bytes()
    require(sha256(payload) == MANIFEST_SHA256, "original terminal manifest checksum differs")
    manifest = json.loads(payload)
    require(manifest["planned"] == manifest["actual_terminal_records"] == 250, "original terminal manifest is incomplete")
    cases, solves = [], []
    selected_attempts = set()
    def bound(binding):
        path = (workspace / binding["path"]).resolve()
        require(path.is_relative_to(workspace), "original binding escapes supplied workspace")
        data = path.read_bytes()
        require(sha256(data) == binding["sha256"], f"original checksum differs: {path.name}")
        return json.loads(data)
    for record in manifest["records"]:
        arm = record["arm"]
        canonical, native, completion = (bound(record[key]) for key in ("canonical", "native", "completion"))
        result, accounting = native["result"], canonical["all_attempt_accounting"]
        require(arm["instance_id"] == canonical["instance_id"] == native["instance_id"], "original identity mismatch")
        require(arm["size"] == native["size"] and arm["seed"] == native["seed"], "original input identity mismatch")
        require(arm["input_sha256"] == canonical["input_sha256"] == native["input_sha256"] == sha256((workspace / arm["input_path"]).read_bytes()), "original input checksum mismatch")
        require(record["native_completion_verified"] and canonical["scientific_completion_verified"] and completion["execution_status"] == "completed", "unverified original completion")
        require(completion["result_sha256"] == record["native"]["sha256"], "completion record does not bind native record")
        require(canonical["total_online_seconds"] == record["all_attempt_paid_seconds"] == completion["online_through_native_write_seconds"], "original charged time mismatch")
        selected_attempts.add((workspace / record["native"]["path"]).resolve().parent)
        active, pool, history = result["final_active_ids"], result["final_pool_ids"], result["original_optimize_log"]
        require(len(set(active)) == len(active) and len(set(pool)) == len(pool) and set(active) <= set(pool), "original pool/active identity mismatch")
        matching = [i for i, log in enumerate(history, 1) if set(log["active"]) == set(active)]
        require(matching, "no solve represents final active scenario identities")
        for solve_index, log in enumerate(history, 1):
            require(len(set(log["active"])) == len(log["active"]), "duplicate original active scenario")
            solves.append(dict(instance_id=arm["instance_id"], project_count=arm["size"], seed=arm["seed"], attempt=canonical["attempt"], solve_index=solve_index, model_version=log["model_version"], active_scenarios=len(log["active"]), logged_variables=log.get("variables"), logged_variables_after=log.get("explicit_variables_after"), recorded_expected_variables_before=log.get("explicit_variables_before"), reconstructed_variables=arm["size"] + 1 + arm["size"] * len(log["active"]), master_accuracy_refinement=log.get("master_accuracy_refinement"), solver_status=log.get("solver_status"), source_native_sha256=record["native"]["sha256"]))
        cases.append(dict(instance_id=arm["instance_id"], project_count=arm["size"], seed=arm["seed"], input_sha256=arm["input_sha256"], decision_id=sha256(bytes(result["primary_decision"]["x"])), algorithm_seconds=canonical["total_online_seconds"], final_pool_scenarios=len(pool), final_active_scenarios=len(active), final_active_last_solve_index=matching[-1], final_active_model_version=history[matching[-1] - 1]["model_version"], peak_active_scenarios=max(len(log["active"]) for log in history), master_solves=len(history), accuracy_refinement_solves=sum(log.get("master_accuracy_refinement", 0) > 0 for log in history), logged_maximum_variables=max(log["variables"] for log in history), recorded_maximum_variables=result["max_original_master_variables"], selected_attempt=canonical["attempt"], recorded_attempt_count=accounting["attempt_count"], prior_operational_attempts=len(canonical["prior_operational_attempts"]), final_pool_acceptance_verified=int(result["accepted_for_current_pool"]), source_native_sha256=record["native"]["sha256"], source_canonical_sha256=record["canonical"]["sha256"], source_completion_sha256=record["completion"]["sha256"]))
    attempt_bases = {path.parent.parent for path in selected_attempts}
    saved_attempts = {path.resolve() for base in attempt_bases for path in base.glob("*/attempt_*") if path.is_dir()}
    require(saved_attempts == selected_attempts, "additional interrupted or retry attempts need accounting")
    cases.sort(key=lambda row: (row["project_count"], row["seed"]))
    solves.sort(key=lambda row: (row["project_count"], row["seed"], row["solve_index"]))
    return cases, solves


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check distributed tables, checksums, and runtime summary")
    parser.add_argument("--source-workspace", type=Path, help="optional original archive root; only read")
    parser.add_argument("--terminal-manifest", type=Path, help="original SHA-bound terminal manifest")
    parser.add_argument("--output", type=Path, help="fresh destination for re-extracted CSVs")
    args = parser.parse_args(argv)
    require(bool(args.source_workspace) == bool(args.terminal_manifest), "supply both source workspace and terminal manifest")
    require(not args.output or args.source_workspace, "output requires original artifacts")
    if args.source_workspace:
        cases, solves = extract_original(args.source_workspace, args.terminal_manifest)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            for name, rows in (("cases.csv", cases), ("master_solves.csv", solves)):
                (args.output / name).write_bytes(csv_bytes(rows))
        else:
            require(csv_bytes(cases) == (EVIDENCE / "cases.csv").read_bytes(), "case extract differs")
            require(csv_bytes(solves) == (EVIDENCE / "master_solves.csv").read_bytes(), "solve extract differs")
        # Normalize original integers through the same public CSV representation.
        cases, solves = (list(csv.DictReader(io.StringIO(csv_bytes(rows).decode()))) for rows in (cases, solves))
    else:
        cases, solves = read_csv(EVIDENCE / "cases.csv"), read_csv(EVIDENCE / "master_solves.csv")
    result = aggregate(cases, solves, read_csv(COMPARISONS))
    if args.check or not args.output:
        provenance = json.loads((EVIDENCE / "provenance.json").read_text(encoding="utf-8"))
        require(result == provenance["verified_summary"], "runtime evidence aggregate changed")
        for name, digest in provenance["public_files_sha256"].items():
            require(sha256((ROOT / name).read_bytes()) == digest, f"public evidence checksum differs: {name}")
        for case in cases:
            path = ROOT / f'experiment_capital_budgeting/data/benchmarks/CB_n{case["project_count"]}_xi4_s{case["seed"]}'
            require(sha256(path.read_bytes()) == case["input_sha256"], "public benchmark input differs")
        runtime_document = json.loads((ROOT / "results/runtime_measurements.json").read_text(encoding="utf-8"))
        runtime = runtime_document["capital_budgeting"]
        for field, value in (("observed_final_active_scenarios_mean", result["final_active_scenarios_mean"]), ("observed_master_calls_total", result["master_solves_total"]), ("observed_maximum_active_scenarios", result["maximum_active_scenarios"]), ("observed_maximum_master_variables", result["maximum_logged_master_variables"])):
            require(runtime[field] == value, f"runtime summary differs: {field}")
        require(runtime["final_pool_scenarios"]["mean"] == result["final_pool_scenarios_mean"] and runtime["final_pool_scenarios"]["maximum"] == result["final_pool_scenarios_maximum"], "runtime final pool summary differs")
        require(runtime["final_active_scenarios"]["maximum"] == result["final_active_scenarios_maximum"], "runtime final active maximum differs")
        require(provenance["original_terminal_manifest_sha256"] == runtime_document["source_sha256"]["cb_terminal_manifest"] == MANIFEST_SHA256, "terminal manifest provenance differs")
        for name in ("cases.csv", "master_solves.csv", "provenance.json"):
            require(runtime_document["source_sha256"]["cb_master_" + name.replace(".", "_")] == sha256((EVIDENCE / name).read_bytes()), "runtime evidence digest differs")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
