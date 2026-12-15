"""Report saved incumbents at termination without changing frozen experiments.

Only retained decisions and independently checked full-domain evaluation proofs
are read. This module never imports an optimizer or launches an evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import statistics
import sys

from .catalog import ROOT, resolve_member, sha256


OUTPUT = "results/incumbents_at_stop_20261213"
PROOFS = "experiments/reporting_incumbents_20261213/fallback_proofs.json"
PRIMARY_CSV = "reproduce/data/knapsack_original_observations.csv"
BASELINE_PLOT = OUTPUT + "/baseline_plot_data_501.json"
THRESHOLDS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    require(math.isfinite(result), "Nonfinite report value")
    return result


def truth(value) -> bool:
    return value is True or value in ("True", "true", "1", 1)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def binding(root: Path, path: Path) -> dict:
    path = path.resolve()
    require(path.is_relative_to(root.resolve()), "Report input outside the repository")
    return {"path": path.relative_to(root.resolve()).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


def csv_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def percentile(values: list[float], fraction: float):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def distribution(values: list, planned: int | None = None) -> dict:
    valid = [value for value in values if finite(value)]
    return {"count": len(valid), "missing": len(values) - len(valid),
            "planned": len(values) if planned is None else planned,
            "mean": statistics.mean(valid) if valid else None,
            "median": statistics.median(valid) if valid else None,
            "p95": percentile(valid, .95), "minimum": min(valid) if valid else None,
            "maximum": max(valid) if valid else None}


def interval_summary(intervals: list, planned: int | None = None) -> dict:
    """Outward interval statistics, matching the frozen analysis convention."""
    known = [pair for pair in intervals if pair is not None]
    require(all(len(pair) == 2 and all(finite(x) for x in pair) and pair[0] <= pair[1]
                for pair in known), "Invalid summary interval")
    planned = len(intervals) if planned is None else planned

    def statistic(kind):
        if not known:
            return None
        result = []
        for side in (0, 1):
            values = sorted(Fraction(pair[side]) for pair in known)
            count = len(values)
            if kind == "mean":
                exact = sum(values, Fraction()) / count
            elif kind == "median":
                exact = (values[(count - 1) // 2] + values[count // 2]) / 2
            elif kind == "max":
                exact = values[-1]
            else:
                position = Fraction(95, 100) * (count - 1)
                lo, hi = math.floor(position), math.ceil(position)
                exact = values[lo] + (position - lo) * (values[hi] - values[lo])
            rounded = float(exact)
            if side == 0 and Fraction(rounded) > exact or side == 1 and Fraction(rounded) < exact:
                rounded = math.nextafter(rounded, -math.inf if side == 0 else math.inf)
            result.append(rounded)
        return result

    mean = statistic("mean")
    return {"complete_pairs": len(known), "planned": planned, "missing_pairs": planned - len(known),
            "available_pair_mean_interval": mean,
            "all_planned_mean_interval": mean if len(known) == planned else None,
            "median_interval": statistic("median"), "p95_interval": statistic("p95"),
            "worst_interval": statistic("max"),
            "threshold_counts": {str(t): {"certain": sum(pair[0] > t for pair in known),
                                            "possible": sum(pair[1] > t for pair in known),
                                            "complete_pairs": len(known), "planned": planned}
                                 for t in THRESHOLDS}}


def reward_loss(candidate, reference, *, same_decision: bool = False):
    """Signed reward deterioration:100*(1-candidate/reference), outward rounded."""
    if candidate is None or reference is None or reference[0] <= 0:
        return None
    if same_decision:
        return [0.0, 0.0]

    def gain(a, b, direction):
        return math.nextafter(100 * math.nextafter(math.nextafter(a / b, direction) - 1, direction), direction)
    corners = [(a, b) for a in candidate for b in reference]
    return [-max(gain(a, b, math.inf) for a, b in corners),
            -min(gain(a, b, -math.inf) for a, b in corners)]


def bnp_shortfall(reward, benchmark):
    if reward is None or benchmark is None:
        return None
    scale = max(1., abs(benchmark))

    def edge(value, direction):
        difference = math.nextafter(benchmark - value, direction)
        return math.nextafter(100 * math.nextafter(difference / scale, direction), direction)
    return [edge(reward[1], -math.inf), edge(reward[0], math.inf)]


def relation(candidate, reference, *, same_decision=False):
    if candidate is None or reference is None:
        return "unknown"
    if same_decision:
        return "same_decision"
    if candidate[0] > reference[1]:
        return "robust_win"
    if candidate[1] < reference[0]:
        return "robust_loss"
    return "overlap"


def _pair(row: dict, lower: str, upper: str):
    lo, hi = number(row.get(lower)), number(row.get(upper))
    if lo is None or hi is None:
        return None
    require(lo <= hi, "Reversed reward interval")
    return [lo, hi]


def _proof_binding(root: Path, value: dict) -> dict:
    require(isinstance(value, dict) and isinstance(value.get("path"), str)
            and isinstance(value.get("sha256"), str), "Explicit proof binding required")
    path = resolve_member(root, value["path"])
    require(path.is_file() and sha256(path) == value["sha256"], "Missing or changed proof: " + value["path"])
    return binding(root, path)


def validated_fallback(root: Path, row: dict, entry: dict | None):
    """Validate the exact saved decision; absence of an endpoint stays unknown."""
    if entry is None:
        return None
    require(entry.get("case_id") == row["case_id"] and entry.get("instance_id") == row["instance_id"],
            "Fallback case/instance mismatch")
    x = entry.get("x")
    require(isinstance(x, list) and len(x) == int(row["size"])
            and all(type(value) is int and value in (0, 1) for value in x), "Invalid fallback binary decision")
    snapshot = entry.get("selected_native_snapshot") or {}
    require(snapshot.get("x") == x and snapshot.get("selector", snapshot.get("selector_keypath")) == "last_accepted.x",
            "Fallback decision differs from saved last_accepted.x")
    if "original_native_status" in snapshot:
        require(snapshot["original_native_status"] == row["native_status"], "Native excerpt termination status differs")
    if "native_online_seconds" in snapshot:
        require(snapshot["native_online_seconds"] == number(row["native_online_seconds"]), "Native excerpt stop time differs")
    if entry.get("selected_native_snapshot_binding"):
        excerpt = _proof_binding(root, entry["selected_native_snapshot_binding"])
        require(read_json(resolve_member(root, excerpt["path"])) == snapshot, "Native excerpt differs from inline snapshot")
    native = entry.get("native_binding") or snapshot.get("native_binding") or snapshot.get("native")
    require(isinstance(native, dict) and isinstance(native.get("path"), str)
            and isinstance(native.get("sha256"), str), "Original native binding required")
    native_path = resolve_member(root, native["path"])
    raw_available = native_path.is_file()
    if raw_available:
        require(sha256(native_path) == native["sha256"], "Original native result changed")
        raw = read_json(native_path)
        require((raw.get("last_accepted") or {}).get("x") == x,
                "Fallback decision does not match original native result")
    input_binding = _proof_binding(root, entry.get("input_binding") or snapshot.get("input") or {})
    require(snapshot.get("input_sha256", (snapshot.get("input") or {}).get("sha256")) == input_binding["sha256"],
            "Fallback input differs from native snapshot")
    require(entry.get("validated_robust_feasible") is True, "Fallback robust feasibility is unverified")
    proof_bindings = [_proof_binding(root, item) for item in entry.get("proof_bindings", [])]
    require(proof_bindings, "Fallback requires independently checked proof artifacts")
    if entry.get("complete") is not True:
        return None
    reward = [entry.get("reward_lower"), entry.get("reward_upper")]
    require(all(finite(value) for value in reward) and reward[0] <= reward[1], "Invalid fallback objective interval")
    scope = entry.get("evaluation_scope") or entry.get("scope") or {}
    domain = scope.get("domain") or {}
    require(entry.get("full_domain") is True or domain.get("semantics") == "full_continuous_budgeted_box",
            "Finite-pool values cannot replace a full-domain objective")
    require(scope.get("x") == x and scope.get("input_sha256", entry.get("input_sha256")) == input_binding["sha256"],
            "Evaluation proof belongs to a different decision/input")
    if domain:
        payload = read_json(resolve_member(root, input_binding["path"]))
        data = payload.get("data", payload)
        require(domain.get("application") == "ks" and domain.get("n") == len(x)
                and domain.get("lower") == 0 and domain.get("upper") == 1
                and domain.get("gamma") == data.get("budget_uncertainity_parameter"),
                "Evaluation uncertainty domain differs from original input")
    # A bound receipt must point to the actual full-domain endpoint, not just repeat numbers.
    canonical = [read_json(resolve_member(root, item["path"])) for item in proof_bindings
                 if Path(item["path"]).name == "canonical_evaluation.json"]
    def matching_endpoint(ep):
        expected_scope = "full_continuous_original_uncertainty_set_conditional_numerical_bounds"
        if ep.get("scope") != expected_scope:
            return False
        for key in ("domain_sha256", "problem_fingerprint", "canonical_original_data_sha256"):
            if scope.get(key) is not None and ep.get(key) != scope[key]:
                return False
        if entry.get("evaluation_fingerprint") is not None and ep.get("evaluation_fingerprint") != entry["evaluation_fingerprint"]:
            return False
        return (ep.get("complete") is True and ep.get("x") == x
                and ep.get("eligible_robust_feasible") is True
                and ep.get("conditional_numerical_bound_assumption") is True
                and [ep.get("reward_lower"), ep.get("reward_upper")] == reward)
    require(any(matching_endpoint(ep) for ep in canonical), "No matching validated full-domain endpoint receipt")
    new_seconds = entry.get("new_posthoc_seconds", 0.)
    require(finite(new_seconds) and new_seconds >= 0, "Invalid separate posthoc time")
    return {"x": x, "reward": reward, "new_posthoc_seconds": new_seconds,
            "precision_target_met": entry.get("precision_target_met"),
            "same_as_Neur2RO": entry.get("same_as_Neur2RO") is True,
            "proof_bindings": proof_bindings, "input_binding": input_binding,
            "native_binding": native,
            "native_provenance": "Included selected-native excerpt; original raw hash additionally checked when available, without changing report bytes.",
            "quality_mode": entry.get("quality_mode"), "reused_posthoc_seconds": entry.get("reused_posthoc_seconds", 0.),
            "selection": "last_accepted.x", "status": entry.get("evaluation_status", "validated_full_domain_interval")}


def overlay_rows(root: Path, original: list[dict], proofs: dict[str, dict]):
    result, fallbacks = [], []
    for old in original:
        row = dict(old)
        eligible = truth(old.get("native_eligible"))
        original_pair = _pair(old, "reward_lower", "reward_upper") if truth(old.get("quality_complete")) else None
        fallback = None if eligible else validated_fallback(root, old, proofs.get(old["case_id"]))
        pair = original_pair if eligible else fallback["reward"] if fallback else None
        available = pair is not None
        baseline_prefix = "Neur_"
        reference = _pair(old, baseline_prefix + "reward_lower", baseline_prefix + "reward_upper")
        if eligible:
            loss = _pair(old, "loss_vs_Neur_lower_pct", "loss_vs_Neur_upper_pct")
            same = old.get("quality_relation_to_Neur") == "same_decision"
            rel = old.get("quality_relation_to_Neur", "unknown")
            shortfall = _pair(old, "BNP_shortfall_lower_pct", "BNP_shortfall_upper_pct")
        else:
            same = fallback["same_as_Neur2RO"] if fallback else False
            loss = reward_loss(pair, reference, same_decision=same)
            rel = relation(pair, reference, same_decision=same)
            shortfall = bnp_shortfall(pair, number(old.get("BNP_reward")))
        row.update(reported_incumbent_available=available,
                   reported_selection="original_primary_return" if eligible else "last_accepted_at_stop" if fallback else "unknown",
                   reported_reward_lower=pair[0] if pair else "", reported_reward_upper=pair[1] if pair else "",
                   reported_native_online_seconds=old["native_online_seconds"],
                   reported_new_posthoc_seconds=fallback["new_posthoc_seconds"] if fallback else 0.,
                   reported_loss_lower_pct=loss[0] if loss else "", reported_loss_upper_pct=loss[1] if loss else "",
                   reported_quality_relation=rel, reported_same_reference_decision=same,
                   reported_BNP_shortfall_lower_pct=shortfall[0] if shortfall else "",
                   reported_BNP_shortfall_upper_pct=shortfall[1] if shortfall else "",
                   reported_global_certificate_added=False)
        # Preserve every original cell, including eligibility, status, endpoints and timing.
        require(all(row[key] == value for key, value in old.items()), "Original report cells changed")
        result.append(row)
        if not eligible:
            fallbacks.append({"case_id": old["case_id"], "instance_id": old["instance_id"],
                              "original_native_status": old["native_status"], "original_native_eligible": False,
                              "reported_incumbent_available": available,
                              "native_online_seconds": number(old["native_online_seconds"]),
                              "reward_interval": pair, "selection_and_proof": fallback})
    return result, fallbacks


def timing(rows: list[dict]) -> dict:
    paired = [row for row in rows if truth(row["reported_incumbent_available"])
              and number(row["native_online_seconds"]) is not None
              and number(row["Neur_archived_algorithm_seconds"]) is not None]
    native = [number(row["native_online_seconds"]) for row in paired]
    reference = [number(row["Neur_archived_algorithm_seconds"]) for row in paired]
    total_reference = sum(reference)
    ratio = sum(native) / total_reference if total_reference else None
    ratios = [a / b for a, b in zip(native, reference) if b > 0]
    savings = [100 * (1 - value) for value in ratios]
    return {"pairs": len(paired), "planned": len(rows), "native": distribution(native, len(rows)),
            "reference": distribution(reference, len(rows)), "ratio_of_means": ratio,
            "time_change_pct": 100 * (ratio - 1) if ratio is not None else None,
            "paired_ratio": distribution(ratios, len(paired)),
            "paired_saving_pct": distribution(savings, len(paired)),
            "native_faster_count": sum(a < b for a, b in zip(native, reference)),
            "native_slower_count": sum(a > b for a, b in zip(native, reference)),
            "same_time_count": sum(a == b for a, b in zip(native, reference)),
            "scope": "Original native time including serialization; added posthoc evaluation excluded. Archived reference timing boundary retained."}


def _intervals(rows, lower, upper):
    return [_pair(row, lower, upper) for row in rows]


def _positive(values):
    return [None if pair is None else [max(0., pair[0]), max(0., pair[1])] for pair in values]


def primary_summary(rows: list[dict]) -> dict:
    losses = _intervals(rows, "reported_loss_lower_pct", "reported_loss_upper_pct")
    shortfalls = _intervals(rows, "reported_BNP_shortfall_lower_pct", "reported_BNP_shortfall_upper_pct")
    neur_shortfalls = _intervals(rows, "Neur_BNP_shortfall_lower_pct", "Neur_BNP_shortfall_upper_pct")
    counts = dict(Counter(row["reported_quality_relation"] for row in rows))
    return {"planned": len(rows), "original_native_eligible": sum(truth(row["native_eligible"]) for row in rows),
            "reported_incumbents": sum(truth(row["reported_incumbent_available"]) for row in rows),
            "full_domain_quality_complete": sum(pair is not None for pair in losses),
            "native_status_counts": dict(Counter(row["native_status"] for row in rows)),
            "quality_relation_counts": counts,
            "win_tie_loss": {"win": counts.get("robust_win", 0), "tie_same_decision": counts.get("same_decision", 0),
                              "loss": counts.get("robust_loss", 0), "overlap": counts.get("overlap", 0), "unknown": counts.get("unknown", 0)},
            "signed_reward_loss_vs_Neur_pct": interval_summary(losses),
            "positive_reward_loss_vs_Neur_pct": interval_summary(_positive(losses)),
            "maximum_loss_cases": [{"case_id": row["case_id"], "instance_id": row["instance_id"], "interval": pair}
                                   for row, pair in zip(rows, losses) if pair is not None
                                   and pair[1] == max((value[1] for value in losses if value is not None), default=None)],
            "signed_BNP_shortfall_pct": interval_summary(shortfalls),
            "positive_BNP_shortfall_pct": interval_summary(_positive(shortfalls)),
            "Neur_signed_BNP_shortfall_pct": interval_summary(neur_shortfalls),
            "Neur_positive_BNP_shortfall_pct": interval_summary(_positive(neur_shortfalls)),
            "robust_BNP_beating_count": sum(number(row.get("reported_reward_lower")) is not None
                                             and number(row.get("BNP_reward")) is not None
                                             and number(row["reported_reward_lower"]) > number(row["BNP_reward"]) for row in rows),
            "Neur_robust_BNP_beating_count": sum(number(row.get("Neur_reward_lower")) is not None
                                                  and number(row.get("BNP_reward")) is not None
                                                  and number(row["Neur_reward_lower"]) > number(row["BNP_reward"]) for row in rows),
            "BNP_reported_optimal_counts": dict(Counter(row["BNP_reported_optimal"] for row in rows)),
            "timing": timing(rows),
            "new_posthoc_seconds": sum(number(row["reported_new_posthoc_seconds"]) or 0. for row in rows),
            "original_global_certificate_count": sum(row["native_status"] == "valid_full_domain_gap" for row in rows),
            "global_certificates_added": 0}


def plot_data(baseline: dict, primary: list[dict], summary: dict) -> dict:
    result = deepcopy(baseline)
    result["primary"]["ks"] = []
    for size in sorted({int(row["size"]) for row in primary}):
        group = [row for row in primary if int(row["size"]) == size]
        intervals = [pair for pair in _intervals(group, "reported_loss_lower_pct", "reported_loss_upper_pct") if pair is not None]
        mids = [(pair[0] + pair[1]) / 2 for pair in intervals]
        result["primary"]["ks"].append({"size": size, "count": len(intervals), "planned": len(group),
            "maximum_numerical_width_pct": max((pair[1] - pair[0] for pair in intervals), default=None),
            "mean_objective_gap_pct": statistics.mean(mids) if mids else None,
            "median_objective_gap_pct": statistics.median(mids) if mids else None,
            "numerical_objective_gap_intervals": intervals})
    data = result["KS_benchmark"]
    sizes = sorted({int(row["size"]) for row in primary})
    data["item_sizes"] = sizes
    data["method_mean_seconds"] = [summary["by_size"][str(size)]["timing"]["native"]["mean"] for size in sizes]
    data["Neur2RO_reported_mean_seconds"] = [summary["by_size"][str(size)]["timing"]["reference"]["mean"] for size in sizes]
    intervals = [pair for pair in _intervals(primary, "reported_loss_lower_pct", "reported_loss_upper_pct") if pair is not None]
    data["objective_gap_lower_pct_sorted"] = sorted(pair[0] for pair in intervals)
    data["objective_gap_upper_pct_sorted"] = sorted(pair[1] for pair in intervals)
    data["empirical_fraction"] = [(i + 1) / len(intervals) for i in range(len(intervals))]
    result.pop("ablations", None)
    result["definitions"]["incumbent_reporting_policy"] = "Original eligible primary decisions retained; otherwise last_accepted.x at the original stop. Full-domain proof required; original algorithm time unchanged."
    result["definitions"]["transformation"] = "Retain the original501 primary endpoints and add3 independently evaluated saved feasible incumbents. CB series unchanged."
    require(result["primary"]["cb"] == baseline["primary"]["cb"], "CB plot data changed")
    return result


def _csv_bytes(original_fields: list[str], rows: list[dict]) -> bytes:
    fields = list(original_fields)
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def build_report(root: Path, output: Path, proofs: Path, *, check: bool = False) -> dict:
    root = root.resolve()
    output = (output if output.is_absolute() else root / output).resolve()
    require(output != root and output.is_relative_to(root), "Derived output must remain inside the repository")
    resolve_member(root, output.relative_to(root).as_posix())
    proofs = proofs if proofs.is_absolute() else root / proofs
    input_paths = [PRIMARY_CSV, BASELINE_PLOT]
    inputs = {name: binding(root, resolve_member(root, name)) for name in input_paths}
    inputs["fallback_proofs"] = binding(root, proofs)
    primary_fields, originals = csv_rows(resolve_member(root, PRIMARY_CSV))
    require(len(originals) == 504, "Expected the complete original primary cohort")
    baseline = read_json(resolve_member(root, BASELINE_PLOT))
    cases = read_json(proofs).get("cases", [])
    if isinstance(cases, dict):
        cases = [dict(value, case_id=key) for key, value in cases.items()]
    require(isinstance(cases, list) and len({item["case_id"] for item in cases}) == len(cases), "Duplicate proof cases")
    proof_map = {item["case_id"]: item for item in cases}
    allowed = {row["case_id"] for row in originals if not truth(row["native_eligible"])}
    require(set(proof_map).issubset(allowed), "Proof would replace an originally eligible decision")
    rows, fallback_cases = overlay_rows(root, originals, proof_map)
    primary = primary_summary(rows)
    by_size = {str(size): primary_summary([row for row in rows if int(row["size"]) == size])
               for size in sorted({int(row["size"]) for row in rows})}
    groups = {"all": rows, "reported_optimal": [row for row in rows if truth(row["BNP_reported_optimal"])],
              "not_reported_optimal": [row for row in rows if not truth(row["BNP_reported_optimal"])]}
    summary = {"schema_version": "primary_incumbent_report_v2", "policy_date": "2026-12-13",
               "primary": primary, "by_size": by_size,
               "BNP_subsets": {name: primary_summary(group) for name, group in groups.items()},
               "fallback_cases": fallback_cases,
               "preservation": {"original_primary_rows": len(originals),
                                "original_eligible_primary_rows": sum(truth(row["native_eligible"]) for row in originals),
                                "all_original_primary_cells_preserved": True,
                                "original_native_times_unchanged": True, "global_certificates_added": 0},
               "original_summary_coverage": {"primary": sum(truth(row["native_eligible"]) for row in originals)},
               "inputs": inputs, "optimizer_calls_by_report": 0,
               "posthoc_time_scope": "Independent value-evaluation cost is separate from original algorithm time."}
    validated = [case["selection_and_proof"] for case in fallback_cases if case["selection_and_proof"] is not None]
    summary["posthoc_evaluations"] = {"unique_fixed_decisions": len(validated),
        "new_evaluations": sum(v["quality_mode"] == "new_bounded_fixed_decision_evaluation" for v in validated),
        "reused_evaluations": sum(v["quality_mode"] == "reused_exact_cached_proof" for v in validated),
        "new_owned_process_seconds": sum(v["new_posthoc_seconds"] for v in validated),
        "reused_historical_owned_process_seconds": sum(v["reused_posthoc_seconds"] or 0. for v in validated),
        "original_native_times_include_none_of_these_new_costs": True}
    plots = plot_data(baseline, rows, summary)
    provenance = {"schema_version": 2, "selection_policy": "Preserve all originally eligible decisions; use the saved last_accepted.x for the remaining three primary observations.",
                  "objective_scope": "Original full-domain fixed-decision reward intervals.",
                  "original_native_flags_and_statuses_retained": True, "new_optimality_claims": False,
                  "immutable_inputs": inputs, "proof_aggregate": binding(root, proofs),
                  "implementation": binding(root, resolve_member(root, "reproduce/incumbents.py")),
                  "fallback_cases": fallback_cases,
                  "external_raw_native_semantics": "Included numerical excerpts and objective proofs are checked; external raw records are identified by their recorded hashes."}
    fallback_rows = [{"study": "primary", "case_id": case["case_id"], "instance_id": case["instance_id"],
                      "original_termination_reason": case["original_native_status"], "original_native_eligible": False,
                      "native_online_seconds": case["native_online_seconds"],
                      "reported_incumbent_available": case["reported_incumbent_available"],
                      "reward_lower": case["reward_interval"][0] if case["reward_interval"] else "",
                      "reward_upper": case["reward_interval"][1] if case["reward_interval"] else "",
                      "selected_native_keypath": "last_accepted.x",
                      "new_posthoc_seconds": (case["selection_and_proof"] or {}).get("new_posthoc_seconds", "")}
                     for case in fallback_cases]
    outputs = {"report.json": _json_bytes(summary), "all504_incumbents.csv": _csv_bytes(primary_fields, rows),
               "plot_data.json": _json_bytes(plots), "policy_provenance.json": _json_bytes(provenance),
               "fallback_incumbents.csv": _csv_bytes([], fallback_rows)}
    if check:
        different = [name for name, content in outputs.items() if not (output / name).is_file() or (output / name).read_bytes() != content]
        require(not different, "Derived reporting artifacts differ: " + ", ".join(different))
    else:
        require(not any((output / name).exists() for name in outputs), "Derived report exists; use --check or a fresh output")
        output.mkdir(parents=True, exist_ok=True)
        for name, content in outputs.items():
            (output / name).write_bytes(content)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT))
    parser.add_argument("--proofs", type=Path, default=Path(PROOFS))
    parser.add_argument("--check", action="store_true", help="recompute and compare existing derived artifacts; write nothing")
    args = parser.parse_args(argv)
    try:
        report = build_report(ROOT, args.output, args.proofs, check=args.check)
        print(f"{'Checked' if args.check else 'Built'} incumbent report: {report['primary']['reported_incumbents']}/504 primary, "
              "original native eligibility unchanged.")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
