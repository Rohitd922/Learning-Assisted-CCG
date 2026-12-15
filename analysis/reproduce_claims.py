"""Recompute retained numerical summaries using only the Python standard library.

Reads distributed observations without running training, inference, optimization,
or network requests. Default output is JSON. --check compares derived values
with retained numerical targets at their published precision and writes nothing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
KS_PATH = "results/incumbents_at_stop_20261213/all504_incumbents.csv"
CB_PATH = "results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv"
NETWORK = "analysis/network_replication"


def number(value, label="number"):
    if value is None or str(value).strip() == "":
        raise ValueError("Missing " + label)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite " + label)
    return result


def boolean(value):
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0):
        return False
    raise ValueError("Unknown boolean: " + repr(value))


def interval(lower, upper):
    lo, hi = number(lower), number(upper)
    if lo > hi:
        raise ValueError("Inverted numerical interval")
    return (lo, hi)


def reward(row, prefix):
    value = interval(row[prefix + "lower"], row[prefix + "upper"])
    if value[0] <= 0:
        raise ValueError("Relative comparisons require strictly positive reward endpoints")
    return value


def relative(candidate, reference, identical=False):
    if identical:
        return (0.0, 0.0)
    return (100.0 * (1.0 - candidate[1] / reference[0]),
            100.0 * (1.0 - candidate[0] / reference[1]))


def relation(candidate, reference, identical=False):
    if identical:
        return "tie"
    if candidate[0] > reference[1]:
        return "win"
    if candidate[1] < reference[0]:
        return "loss"
    return "unresolved"


def mean(values):
    return math.fsum(values) / len(values) if values else None


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def pair_stat(values, function):
    if not values:
        return None
    return [function([v[0] for v in values]), function([v[1] for v in values])]


def distribution(values):
    """Monotone endpoint aggregation; missing observations never become zero."""
    positive = [(max(0.0, lo), max(0.0, hi)) for lo, hi in values]
    return {
        "count": len(values),
        "mean": pair_stat(values, mean),
        "positive_mean": pair_stat(positive, mean),
        "median": pair_stat(values, lambda v: quantile(v, .5)),
        "p95": pair_stat(values, lambda v: quantile(v, .95)),
        "positive_p95": pair_stat(positive, lambda v: quantile(v, .95)),
        "maximum": pair_stat(values, max),
        "positive_maximum": pair_stat(positive, max),
        "absolute_mean": pair_stat([
            (0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))
            for lo, hi in values
        ], mean),
        "above_1_pct_count": [sum(lo > 1 for lo, _ in values), sum(hi > 1 for _, hi in values)],
        "above_2_pct_count": [sum(lo > 2 for lo, _ in values), sum(hi > 2 for _, hi in values)],
    }


def outcomes(rows):
    return {label: sum(row["outcome"] == label for row in rows)
            for label in ("win", "tie", "loss", "unresolved")}


def timing(rows):
    own = [r["seconds"] for r in rows]
    reference = [r["reference_seconds"] for r in rows]
    if any(value < 0 for value in own + reference):
        raise ValueError("Negative recorded algorithm time")
    shorter = [r for r in rows if r["seconds"] < r["reference_seconds"]]
    bins = {
        "win": sum(r["gap"][1] < 0 for r in shorter),
        "tie": sum(r["outcome"] == "tie" for r in shorter),
        "positive_at_most_1_pct": sum(0 < r["gap"][0] and r["gap"][1] <= 1 for r in shorter),
        "above_1_pct": sum(r["gap"][0] > 1 for r in shorter),
    }
    bins["unresolved_threshold"] = len(shorter) - sum(bins.values())
    return {
        "count": len(rows), "mean_seconds": mean(own),
        "median_seconds": quantile(own, .5), "p95_seconds": quantile(own, .95),
        "maximum_seconds": max(own) if own else None,
        "reference_mean_seconds": mean(reference),
        "ratio_of_means": mean(own) / mean(reference) if reference and mean(reference) > 0 else None,
        "mean_paired_ratio": mean([a / b for a, b in zip(own, reference)])
        if reference and all(b > 0 for b in reference) else None,
        "shorter_count": len(shorter), "shorter_by_gap": bins,
    }


def read_csv(relative, source_hashes):
    path = ROOT / relative
    raw = path.read_bytes()
    source_hashes[relative] = hashlib.sha256(raw).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ks_group(rows):
    return {"count": len(rows), "outcomes": outcomes(rows),
            "gap_pct": distribution([r["gap"] for r in rows]), "timing": timing(rows),
            "BNP": {
                label: {"count": len(group),
                        "DLA_CCG": distribution([r["bnp_gap"] for r in group]),
                        "Neur2RO": distribution([r["reference_bnp_gap"] for r in group]),
                        "DLA_CCG_win_count": sum(r["outcome"] == "win" for r in group),
                        "DLA_CCG_above_BNP_count": sum(r["reward"][0] > r["bnp"] for r in group),
                        "Neur2RO_above_BNP_count": sum(r["reference_reward"][0] > r["bnp"] for r in group)}
                for label, group in (("all", rows),
                                     ("optimal", [r for r in rows if r["bnp_optimal"]]),
                                     ("nonoptimal", [r for r in rows if not r["bnp_optimal"]]))}}


def ks_summary(raw):
    if len(raw) != 504 or len({r["case_id"] for r in raw}) != 504:
        raise ValueError("Expected 504 unique KS cases")
    rows = []
    for r in raw:
        if not boolean(r["reported_incumbent_available"]):
            raise ValueError("Unavailable KS incumbent")
        own, ref = reward(r, "reported_reward_"), reward(r, "Neur_reward_")
        same = boolean(r["reported_same_reference_decision"])
        gap = relative(own, ref, same)
        # Check the independently derived interval against the retained report.
        stored = interval(r["reported_loss_lower_pct"], r["reported_loss_upper_pct"])
        if any(abs(a - b) > 2e-11 for a, b in zip(gap, stored)):
            raise ValueError("Stored KS gap disagrees with original endpoints")
        bnp = number(r["BNP_reward"])
        if bnp <= 0:
            raise ValueError("Nonpositive BNP reference")
        family = re.search(r":(UN|WC|SC|ASC)\b", r["instance_id"])
        if family is None:
            raise ValueError("Unknown KS family")
        rows.append({"case_id": r["case_id"], "size": int(r["size"]), "family": family[1],
                     "reward": own, "reference_reward": ref, "gap": gap,
                     "outcome": relation(own, ref, same), "bnp": bnp,
                     "bnp_optimal": boolean(r["BNP_reported_optimal"]),
                     "bnp_gap": relative(own, (bnp, bnp)),
                     "reference_bnp_gap": relative(ref, (bnp, bnp)),
                     "seconds": number(r["reported_native_online_seconds"]),
                     "reference_seconds": number(r["Neur_archived_algorithm_seconds"]),
                     "native_eligible": boolean(r["native_eligible"]),
                     "fallback": r["reported_selection"] != "original_primary_return"})
    by_size = {str(n): ks_group([r for r in rows if r["size"] == n]) for n in range(20, 81, 10)}
    if any(group["count"] != 72 for group in by_size.values()):
        raise ValueError("Expected 72 KS cases per size")
    return {**ks_group(rows), "native_eligible": sum(r["native_eligible"] for r in rows),
            "reported_incumbents": len(rows), "fallback_count": sum(r["fallback"] for r in rows),
            "by_size": by_size,
            "by_family": {name: ks_group([r for r in rows if r["family"] == name])
                          for name in ("UN", "WC", "SC", "ASC")},
            "by_family_size": {
                family: {str(n): {"count": len(group), "outcomes": outcomes(group),
                                   "gap_pct": distribution([r["gap"] for r in group])}
                         for n in range(20, 81, 10)
                         for group in ([r for r in rows if r["family"] == family and r["size"] == n],)}
                for family in ("UN", "WC", "SC", "ASC")},
            "nonoptimal_SC_ASC_count": sum(not r["bnp_optimal"] and r["family"] in ("SC", "ASC") for r in rows),
            "largest_gap_case": {k: max(rows, key=lambda r: r["gap"][0])[k]
                                 for k in ("case_id", "size", "family", "gap")},
            "maximum_BNP_optimal_overshoot_units": max(
                max(r["reward"][1] - r["bnp"], r["reference_reward"][1] - r["bnp"], 0.0)
                for r in rows if r["bnp_optimal"]),
            "original_501_gap_pct": distribution([r["gap"] for r in rows if r["native_eligible"]])}


def cb_group(rows):
    methods = ("dla_ccg", "neur2ro", "k10")
    comparison = {}
    for reference in ("neur2ro", "k10"):
        selected = [{"gap": r[reference + "_gap"], "outcome": r[reference + "_outcome"],
                     "seconds": r["dla_ccg_seconds"], "reference_seconds": r[reference + "_seconds"]}
                    for r in rows]
        comparison[reference] = {"outcomes": outcomes(selected),
                                 "gap_pct": distribution([r["gap"] for r in selected]),
                                 "timing": timing(selected)}
    above_either = [(max(r["neur2ro_gap"][0], r["k10_gap"][0]),
                     max(r["neur2ro_gap"][1], r["k10_gap"][1])) for r in rows]
    return {
        "count": len(rows), "comparisons": comparison,
        "methods": {method: {
            "mean_revenue": pair_stat([r[method + "_reward"] for r in rows], mean),
            "mean_recorded_seconds": mean([r[method + "_seconds"] for r in rows]),
            "gap_to_K10_pct": distribution([r[method + "_K10_gap"] for r in rows]),
            "revenue_weighted_gap_to_K10_pct": list(relative(
                pair_stat([r[method + "_reward"] for r in rows], mean),
                pair_stat([r["k10_reward"] for r in rows], mean), method == "k10")),
        } for method in methods},
        "higher_than_both_count": sum(r["neur2ro_outcome"] == r["k10_outcome"] == "win" for r in rows),
        "lower_than_both_count": sum(r["neur2ro_outcome"] == r["k10_outcome"] == "loss" for r in rows),
        "above_1_pct_either_count": [sum(a > 1 for a, _ in above_either),
                                      sum(b > 1 for _, b in above_either)],
    }


def cb_summary(raw):
    if len(raw) != 250 or len({r["instance_id"] for r in raw}) != 250:
        raise ValueError("Expected 250 unique CB cases")
    rows = []
    for r in raw:
        row = {"size": int(r["project_count"]), "seed": int(r["seed"])}
        for method in ("dla_ccg", "neur2ro", "k10"):
            if r[method + "_evaluation_status"] != "completed":
                raise ValueError("Incomplete CB common evaluation")
            row[method + "_reward"] = reward(r, method + "_revenue_")
            row[method + "_seconds"] = number(r[method + "_algorithm_seconds"])
            same_k10 = r[method + "_decision_id"] == r["k10_decision_id"]
            row[method + "_K10_gap"] = relative(row[method + "_reward"],
                                                 reward(r, "k10_revenue_"), same_k10)
        for reference in ("neur2ro", "k10"):
            identical = boolean(r["dla_ccg_identical_first_stage_to_" + reference])
            if identical != (r["dla_ccg_decision_id"] == r[reference + "_decision_id"]):
                raise ValueError("CB portfolio identity flag/hash disagreement")
            row[reference + "_gap"] = relative(row["dla_ccg_reward"], row[reference + "_reward"], identical)
            row[reference + "_outcome"] = relation(row["dla_ccg_reward"], row[reference + "_reward"], identical)
        rows.append(row)
    expected = {(n, seed) for n in range(10, 51, 10) for seed in range(1, 51)}
    if {(r["size"], r["seed"]) for r in rows} != expected:
        raise ValueError("CB instance grid differs from five sizes by 50 seeds")
    return {**cb_group(rows),
            "by_size": {str(n): cb_group([r for r in rows if r["size"] == n]) for n in range(10, 51, 10)},
            "sizes_20_to_50": cb_group([r for r in rows if r["size"] >= 20]),
            "size10_share_of_K10_revenue_pct": pair_stat([
                (r["k10_reward"][0], r["k10_reward"][1]) for r in rows if r["size"] == 10
            ], lambda v: math.fsum(v)),
            "evaluation_scenario_count_range": [min(int(r["evaluation_scenario_count"]) for r in raw),
                                                  max(int(r["evaluation_scenario_count"]) for r in raw)],
            "missing_original_termination_status": {
                method: sum(not r[method + "_termination_status"] for r in raw)
                for method in ("dla_ccg", "neur2ro", "k10")}}


def network_summary(source_hashes):
    query = read_csv(NETWORK + "/recorded/query/per_case.csv", source_hashes)
    mip = read_csv(NETWORK + "/recorded/mip_embedding/per_case.csv", source_hashes)
    expected = {(n, float(w)) for n in (20, 50, 80) for w in (1, 2, 4)}
    if {(int(r["size"]), float(r["width_scale"])) for r in query} != expected:
        raise ValueError("Width query grid changed")
    if {(int(r["size"]), float(r["width_scale"])) for r in mip} != expected:
        raise ValueError("Width MIP grid changed")
    provenance = json.loads((ROOT / NETWORK / "PROVENANCE.json").read_text(encoding="utf-8"))
    for binding in provenance["files"]:
        data = (ROOT / binding["included_relative_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != binding["sha256"]:
            raise ValueError("Original width source/evidence hash changed")
        source_hashes[binding["included_relative_path"]] = binding["sha256"]
    by_case = {}
    for q in query:
        m = next(r for r in mip if r["size"] == q["size"] and r["width_scale"] == q["width_scale"])
        by_case.setdefault(q["size"], {})[str(int(float(q["width_scale"])))] = {
            "parameters": int(q["parameter_count"]),
            "query_median_ms": number(q["cached_query_median_ms"]),
            "fixed_x_encoded_ReLUs": int(q["fixedx_mip_relu_upper_bound"]),
            "mip_general_constraints": int(m["general_constraints"]),
            "mip_solve_seconds": number(m["solve_seconds"]),
            "mip_status": m["status"], "mip_solution_count": int(m["solution_count"]),
            "mip_time_limit_seconds": number(m["time_limit_seconds"]),
        }
    return {"query_rows": query, "mip_rows": mip, "by_case": by_case,
            "maximum_forward_difference": max(number(r["function_parity_max_abs"]) for r in query),
            "architectural_counts_n80_K5": {
                str(w): {"DLA_CCG_variables": 80 + 1 + 5 * (2 * 80),
                         "DLA_CCG_scenario_rows": 5 * (2 * 80 + 2),
                         "DLA_CCG_neural_units": 0,
                         "direct_embedding_variable_input_neural_units":
                         w * (80 * (48 + 24) + 64 + 16 + 5 * 16)} for w in (1, 2, 4)},
            "recorded_mip_gurobi_version": "13.0.0",
            "historical_gurobi_ml_version": "not_recorded"}


def derive():
    hashes = {}
    ks = ks_summary(read_csv(KS_PATH, hashes))
    cb = cb_summary(read_csv(CB_PATH, hashes))
    # The ratio is a revenue share, not a mean of per-instance percentages.
    numer = cb.pop("size10_share_of_K10_revenue_pct")
    denom = cb["methods"]["k10"]["mean_revenue"]
    cb["size10_share_of_K10_revenue_pct"] = [100 * numer[0] / (250 * denom[1]),
                                                100 * numer[1] / (250 * denom[0])]
    return {"scope": "Retained objective intervals and original algorithm times; no numerical experiment rerun",
            "source_sha256": hashes, "knapsack": ks, "capital_budgeting": cb,
            "network_replication": network_summary(hashes),
            "quantile_convention": "Linear interpolation at (N-1)*p, separately for interval endpoints",
            "limitations": ["CB revenue covers a common finite scenario set, not full-box worst-case revenue",
                            "Original comparator timing environments and optimization-budget equivalence differ",
                            "Historical query/solver times are measured observations, not portable timing guarantees",
                            "Training corpora and full training reconstruction are outside these result summaries"]}


def check_targets(report):
    checks = []

    def expect(path, expected, places=None):
        value = report
        for key in path.split("/"):
            value = value[key]
        if places is None:
            passed = value == expected
        else:
            lo, hi = value if isinstance(value, (list, tuple)) else (value, value)
            tolerance = .5 * 10 ** -places + 1e-12
            passed = lo - tolerance <= expected <= hi + tolerance
        checks.append({"path": path, "expected": expected, "actual": value,
                       "decimal_places": places, "passed": passed})

    expect("knapsack/count", 504)
    expect("knapsack/native_eligible", 501)
    expect("knapsack/fallback_count", 3)
    expect("knapsack/outcomes", {"win": 240, "tie": 1, "loss": 263, "unresolved": 0})
    for key, target in (("mean", .2132), ("positive_mean", .9336), ("median", .0759),
                        ("p95", 4.1593), ("maximum", 18.9789)):
        expect("knapsack/gap_pct/" + key, target, 4)
    expect("knapsack/gap_pct/above_1_pct_count", [144, 144])
    expect("knapsack/gap_pct/above_2_pct_count", [78, 78])
    expect("knapsack/timing/mean_seconds", 7.982, 3)
    expect("knapsack/timing/reference_mean_seconds", 13.459, 3)
    expect("knapsack/timing/median_seconds", 3.844, 3)
    expect("knapsack/timing/p95_seconds", 21.361, 3)
    expect("knapsack/timing/maximum_seconds", 38.408, 3)
    expect("knapsack/timing/shorter_count", 372)
    expect("knapsack/timing/shorter_by_gap", {"win": 184, "tie": 0,
           "positive_at_most_1_pct": 85, "above_1_pct": 103, "unresolved_threshold": 0})
    expect("knapsack/original_501_gap_pct/mean", .2096, 4)
    for group, count, own, ref, own_pos, ref_pos in (
        ("all", 504, 1.3919, 1.1419, 1.4943, 1.4139),
        ("optimal", 279, 1.7795, 2.0990, None, None),
        ("nonoptimal", 225, .9113, -.0448, 1.1407, .5645),
    ):
        prefix = "knapsack/BNP/" + group
        expect(prefix + "/count", count)
        expect(prefix + "/DLA_CCG/mean", own, 4)
        expect(prefix + "/Neur2RO/mean", ref, 4)
        if own_pos is not None:
            expect(prefix + "/DLA_CCG/positive_mean", own_pos, 4)
            expect(prefix + "/Neur2RO/positive_mean", ref_pos, 4)
    expect("knapsack/BNP/all/DLA_CCG/positive_p95", 4.78, 2)
    expect("knapsack/BNP/all/Neur2RO/positive_p95", 5.59, 2)
    expect("knapsack/BNP/all/DLA_CCG/positive_maximum", 18.98, 2)
    expect("knapsack/BNP/all/Neur2RO/positive_maximum", 12.85, 2)
    expect("knapsack/BNP/optimal/DLA_CCG_above_BNP_count", 4)
    expect("knapsack/BNP/optimal/Neur2RO_above_BNP_count", 10)
    expect("knapsack/BNP/nonoptimal/DLA_CCG_above_BNP_count", 57)
    expect("knapsack/BNP/nonoptimal/Neur2RO_above_BNP_count", 111)
    expect("knapsack/nonoptimal_SC_ASC_count", 153)
    expect("knapsack/largest_gap_case/size", 20)
    expect("knapsack/largest_gap_case/family", "ASC")
    # size: W/T/L, mean, median, positive mean, max, >1%, >2%, mean times,
    # BNP means all / optimal / nonoptimal, and shorter-time classes.
    ks_targets = {
        20: ((40, 1, 31), .0751, -.1910, 1.1257, 18.9789, 22, 9, 8.231, 5.026,
             (72, 2.4605, 2.3293, None, None), (22, 6, 16, 44), (40, 0)),
        30: ((29, 0, 43), .5965, .2652, 1.0437, 7.9732, 22, 12, 8.951, 7.552,
             (65, 2.0788, 1.6461, 1.9425, -.2458), (23, 14, 11, 48), (27, 2)),
        40: ((36, 0, 36), .1796, -.0011, .8789, 6.6735, 18, 11, 7.523, 12.674,
             (49, 1.6079, 1.9310, 2.0645, .7089), (27, 16, 16, 59), (27, 9)),
        50: ((36, 0, 36), .0478, -.0990, 1.0440, 8.2549, 23, 13, 8.013, 11.075,
             (35, 1.4218, 2.4866, .9214, -.3027), (29, 8, 17, 54), (22, 14)),
        60: ((31, 0, 41), .1819, .4010, .9792, 9.0160, 22, 14, 7.478, 28.893,
             (22, 1.1179, 2.7638, 1.0926, .0377), (27, 15, 16, 58), (19, 12)),
        70: ((35, 0, 37), .1166, .1498, .7523, 6.0879, 20, 9, 7.954, 14.772,
             (18, .8221, 2.2136, .6885, .0277), (29, 12, 14, 55), (15, 20)),
        80: ((33, 0, 39), .2946, .1768, .7111, 5.7982, 17, 10, 7.726, 14.221,
             (18, .9038, 1.5897, .3346, -.3121), (27, 14, 13, 54), (15, 18)),
    }
    for n, (wtl, avg, med, pos, maximum, tail1, tail2, sec, refsec, bnp, fast, wins) in ks_targets.items():
        p = "knapsack/by_size/" + str(n)
        expect(p + "/count", 72)
        expect(p + "/outcomes", dict(zip(("win", "tie", "loss", "unresolved"), (*wtl, 0))))
        for key, target in (("mean", avg), ("median", med), ("positive_mean", pos), ("maximum", maximum)):
            expect(p + "/gap_pct/" + key, target, 4)
        expect(p + "/gap_pct/above_1_pct_count", [tail1, tail1])
        expect(p + "/gap_pct/above_2_pct_count", [tail2, tail2])
        expect(p + "/timing/mean_seconds", sec, 3)
        expect(p + "/timing/reference_mean_seconds", refsec, 3)
        optn, own, ref, nonown, nonref = bnp
        expect(p + "/BNP/optimal/count", optn)
        expect(p + "/BNP/nonoptimal/count", 72 - optn)
        expect(p + "/BNP/optimal/DLA_CCG/mean", own, 4)
        expect(p + "/BNP/optimal/Neur2RO/mean", ref, 4)
        if nonown is not None:
            expect(p + "/BNP/nonoptimal/DLA_CCG/mean", nonown, 4)
            expect(p + "/BNP/nonoptimal/Neur2RO/mean", nonref, 4)
        expect(p + "/BNP/optimal/DLA_CCG_win_count", wins[0])
        expect(p + "/BNP/nonoptimal/DLA_CCG_win_count", wins[1])
        for key, target in zip(("win", "positive_at_most_1_pct", "above_1_pct"), fast[:3]):
            expect(p + "/timing/shorter_by_gap/" + key, target)
        expect(p + "/timing/shorter_count", fast[3])
    for name, opt, above, win in (("UN", 126, 6, 104), ("WC", 54, 16, 76),
                                  ("SC", 49, 58, None), ("ASC", 50, 64, None)):
        p = "knapsack/by_family/" + name
        expect(p + "/count", 126)
        expect(p + "/BNP/optimal/count", opt)
        expect(p + "/gap_pct/above_1_pct_count", [above, above])
        if win is not None:
            expect(p + "/outcomes/win", win)
    expect("capital_budgeting/count", 250)
    for method, revenue, sec, gap, absolute in (
        ("dla_ccg", 14.044390, .955, -.2504, .5191),
        ("neur2ro", 14.008754, 550.976, .3254, .6812),
        ("k10", 14.031253, 10800.370, 0.0, 0.0),
    ):
        p = "capital_budgeting/methods/" + method
        expect(p + "/mean_revenue", revenue, 6)
        expect(p + "/mean_recorded_seconds", sec, 3)
        expect(p + "/gap_to_K10_pct/mean", gap, 4)
        expect(p + "/gap_to_K10_pct/absolute_mean", absolute, 4)
    expect("capital_budgeting/methods/dla_ccg/revenue_weighted_gap_to_K10_pct", -.094, 3)
    expect("capital_budgeting/methods/neur2ro/revenue_weighted_gap_to_K10_pct", .160, 3)
    expect("capital_budgeting/size10_share_of_K10_revenue_pct", 6.14, 2)
    expect("capital_budgeting/higher_than_both_count", 139)
    expect("capital_budgeting/lower_than_both_count", 54)
    expect("capital_budgeting/above_1_pct_either_count", [10, 10])
    for ref, wtl, avg, med, pos, maximum, above in (
        ("neur2ro", (168, 9, 73), -.6133, -.0482, .0896, 4.5312, 7),
        ("k10", (160, 8, 82), -.2504, -.0397, .1344, 4.2287, 10),
    ):
        p = "capital_budgeting/comparisons/" + ref
        expect(p + "/outcomes", dict(zip(("win", "tie", "loss", "unresolved"), (*wtl, 0))))
        for key, target in (("mean", avg), ("median", med), ("positive_mean", pos), ("maximum", maximum)):
            expect(p + "/gap_pct/" + key, target, 4)
        expect(p + "/gap_pct/above_1_pct_count", [above, above])
    # n, outcome pairs, means, medians, maxima, higher/lower both, either tail.
    cb_targets = {
        10: ((31, 8, 11), (30, 8, 12), -2.3832, -1.0498, -.8926, -.3101, 4.5312, 4.2287, 24, 7, 9),
        20: ((33, 1, 16), (34, 0, 16), -.3086, -.1056, -.0795, -.0789, 1.1651, 1.1308, 29, 11, 1),
        30: ((44, 0, 6), (37, 0, 13), -.3194, -.0421, -.0804, -.0509, .3307, .3798, 35, 4, 0),
        40: ((32, 0, 18), (31, 0, 19), -.0538, -.0461, -.0351, -.0368, .3442, .3437, 27, 14, 0),
        50: ((28, 0, 22), (28, 0, 22), -.0014, -.0083, -.0071, -.0064, .4394, .4413, 24, 18, 0),
    }
    for n, values in cb_targets.items():
        nw, kw, na, ka, nm, km, nx, kx, higher, lower, tail = values
        p = "capital_budgeting/by_size/" + str(n)
        expect(p + "/count", 50)
        for ref, wtl, avg, med, maximum in (("neur2ro", nw, na, nm, nx), ("k10", kw, ka, km, kx)):
            q = p + "/comparisons/" + ref
            expect(q + "/outcomes", dict(zip(("win", "tie", "loss", "unresolved"), (*wtl, 0))))
            for key, target in (("mean", avg), ("median", med), ("maximum", maximum)):
                expect(q + "/gap_pct/" + key, target, 4)
        expect(p + "/higher_than_both_count", higher)
        expect(p + "/lower_than_both_count", lower)
        expect(p + "/above_1_pct_either_count", [tail, tail])
    cb_value_targets = {
        10: ((4.344807, 4.249522, 4.306220), (2.0255, 2.5038), (.776, 58.765, 10800.023), 1.1588),
        20: ((9.262770, 9.233146, 9.252246), (.2915, .4250), (1.060, 323.674, 10800.036), .1979),
        30: ((14.054860, 14.011748, 14.048675), (.1121, .3422), (.819, 602.282, 10800.079), .2696),
        40: ((18.895583, 18.885616, 18.886863), (.0969, .0929), (1.088, 739.266, 10800.711), .0075),
        50: ((23.663928, 23.663740, 23.662259), (.0695, .0420), (1.031, 1030.893, 10801.001), -.0069),
    }
    for n, (revenues, absolutes, seconds, neur_gap) in cb_value_targets.items():
        p = "capital_budgeting/by_size/" + str(n) + "/methods/"
        for method, revenue, sec in zip(("dla_ccg", "neur2ro", "k10"), revenues, seconds):
            expect(p + method + "/mean_revenue", revenue, 6)
            expect(p + method + "/mean_recorded_seconds", sec, 3)
        for method, absolute in zip(("dla_ccg", "neur2ro"), absolutes):
            expect(p + method + "/gap_to_K10_pct/absolute_mean", absolute, 4)
        expect(p + "neur2ro/gap_to_K10_pct/mean", neur_gap, 4)
    expect("capital_budgeting/sizes_20_to_50/count", 200)
    expect("capital_budgeting/sizes_20_to_50/comparisons/neur2ro/outcomes/win", 137)
    expect("capital_budgeting/sizes_20_to_50/comparisons/k10/outcomes/win", 130)
    expect("capital_budgeting/sizes_20_to_50/comparisons/neur2ro/gap_pct/mean", -.1708, 4)
    expect("capital_budgeting/sizes_20_to_50/comparisons/k10/gap_pct/mean", -.0505, 4)
    expect("capital_budgeting/missing_original_termination_status", {"dla_ccg": 0, "neur2ro": 250, "k10": 250})
    expect("network_replication/maximum_forward_difference", 1.53e-5, 7)
    for width, parameters, ms, units in ((1, 9041, 1.108, 5856),
                                         (2, 33953, 2.324, 11712),
                                         (4, 131393, 7.227, 23424)):
        p = "network_replication/by_case/80/" + str(width)
        expect(p + "/parameters", parameters)
        expect(p + "/query_median_ms", ms, 3)
        expect(p + "/fixed_x_encoded_ReLUs", units)
        expect(p + "/mip_general_constraints", units)
        expect(p + "/mip_time_limit_seconds", 5.0)
        expect(p + "/mip_status", "OPTIMAL" if width == 1 else "TIME_LIMIT")
        if width > 1:
            expect(p + "/mip_solution_count", 0)
        q = "network_replication/architectural_counts_n80_K5/" + str(width)
        expect(q + "/DLA_CCG_variables", 881)
        expect(q + "/DLA_CCG_scenario_rows", 810)
        expect(q + "/DLA_CCG_neural_units", 0)
        expect(q + "/direct_embedding_variable_input_neural_units", 5920 * width)
    expect("network_replication/by_case/80/1/mip_solve_seconds", 3.65, 2)
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check numerical targets without writing files")
    args = parser.parse_args(argv)
    try:
        result = derive()
        checks = check_targets(result)
        failed = [entry for entry in checks if not entry["passed"]]
        if args.check:
            output = {"status": "fail" if failed else "pass", "checked_numeric_targets": len(checks),
                      "source_sha256": result["source_sha256"], "discrepancies": failed,
                      "native_algorithm_reexecutions": 0, "training_executions": 0}
        else:
            output = result
            output["numeric_validation"] = {"status": "fail" if failed else "pass",
                                             "checked_targets": len(checks), "discrepancies": failed}
        print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
        return 1 if failed else 0
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"status": "error", "error": str(error)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
