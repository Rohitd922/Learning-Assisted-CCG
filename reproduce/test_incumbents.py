"""Reporting-policy checks; no optimizer or experiment is launched."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .catalog import ROOT, sha256
from .incumbents import (PRIMARY_CSV, csv_rows, interval_summary, overlay_rows,
                         primary_summary, relation, reward_loss, validated_fallback)


class IncumbentReportingTests(unittest.TestCase):
    def row(self):
        return dict(case_id="test", instance_id="n2", size="2", native_eligible="False",
                    native_status="budget_unresolved", native_online_seconds="3.9898860999383032",
                    quality_complete="False", reward_lower="", reward_upper="",
                    Neur_reward_lower="10", Neur_reward_upper="10", BNP_reward="15",
                    BNP_reported_optimal="0", Neur_archived_algorithm_seconds="5",
                    Neur_BNP_shortfall_lower_pct="33.3", Neur_BNP_shortfall_upper_pct="33.4")

    def proof(self, root):
        def write(name, value):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf-8")
            return dict(path=name, sha256=sha256(path))
        original = write("native.json", {"last_accepted": {"x": [1, 0]}})
        inputs = write("input.json", {"data": {"budget_uncertainity_parameter": 1}})
        endpoint = write("canonical_evaluation.json", dict(complete=True, x=[1, 0],
                         eligible_robust_feasible=True, conditional_numerical_bound_assumption=True,
                         scope="full_continuous_original_uncertainty_set_conditional_numerical_bounds",
                         reward_lower=12., reward_upper=13.))
        return dict(case_id="test", instance_id="n2", x=[1, 0], native_binding=original,
                    input_binding=inputs, input_sha256=inputs["sha256"],
                    selected_native_snapshot=dict(x=[1, 0], selector="last_accepted.x", input_sha256=inputs["sha256"]),
                    validated_robust_feasible=True, complete=True, full_domain=True,
                    evaluation_scope=dict(x=[1, 0], input_sha256=inputs["sha256"]),
                    reward_lower=12., reward_upper=13., proof_bindings=[endpoint],
                    new_posthoc_seconds=60., native_online_seconds=999.)

    def test_no_endpoint_stays_unknown_instead_of_zero_or_success(self):
        rows, _ = overlay_rows(ROOT, [self.row()], {})
        self.assertFalse(rows[0]["reported_incumbent_available"])
        self.assertEqual(rows[0]["reported_reward_lower"], "")
        summary = primary_summary(rows)
        self.assertEqual(summary["full_domain_quality_complete"], 0)
        self.assertIsNone(summary["signed_reward_loss_vs_Neur_pct"]["all_planned_mean_interval"])

    def test_fallback_preserves_stop_time_status_and_native_ineligibility(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows, _ = overlay_rows(root, [self.row()], {"test": self.proof(root)})
            row = rows[0]
            self.assertTrue(row["reported_incumbent_available"])
            self.assertEqual(row["native_eligible"], "False")
            self.assertEqual(row["native_status"], "budget_unresolved")
            self.assertEqual(row["reported_native_online_seconds"], self.row()["native_online_seconds"])
            self.assertEqual(row["reported_new_posthoc_seconds"], 60.)
            self.assertFalse(row["reported_global_certificate_added"])
            self.assertEqual(primary_summary(rows)["original_global_certificate_count"], 0)

    def test_exact_saved_decision_is_required(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.proof(root)
            entry["x"] = [0, 1]
            with self.assertRaisesRegex(ValueError, "saved last_accepted"):
                validated_fallback(root, self.row(), entry)

    def test_different_input_or_evaluation_decision_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.proof(root)
            entry["evaluation_scope"]["x"] = [0, 1]
            with self.assertRaisesRegex(ValueError, "different decision/input"):
                validated_fallback(root, self.row(), entry)

    def test_finite_pool_endpoint_is_not_a_full_domain_objective(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.proof(root)
            entry["full_domain"] = False
            with self.assertRaisesRegex(ValueError, "Finite-pool"):
                validated_fallback(root, self.row(), entry)

    def test_changed_proof_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.proof(root)
            (root / "canonical_evaluation.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed proof"):
                validated_fallback(root, self.row(), entry)

    def test_external_raw_availability_does_not_change_derived_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.proof(root)
            before = validated_fallback(root, self.row(), entry)
            (root / "native.json").unlink()
            self.assertEqual(validated_fallback(root, self.row(), entry), before)

    def test_all_original_501_rows_and_values_are_preserved(self):
        _, original = csv_rows(ROOT / PRIMARY_CSV)
        retained = [row for row in original if row["native_eligible"] == "True"]
        self.assertEqual(len(retained), 501)
        before = deepcopy(retained)
        rows, _ = overlay_rows(ROOT, retained, {})
        for old, new in zip(before, rows):
            for key, value in old.items():
                self.assertEqual(new[key], value)
            self.assertEqual(new["reported_reward_lower"], float(old["reward_lower"]))
            self.assertEqual(new["reported_reward_upper"], float(old["reward_upper"]))

    def test_interval_comparison_and_same_decision_ties(self):
        loss = reward_loss([90., 91.], [100., 100.])
        self.assertLessEqual(loss[0], 9.)
        self.assertGreaterEqual(loss[1], 10.)
        self.assertEqual(reward_loss([99., 101.], [99., 101.], same_decision=True), [0., 0.])
        self.assertEqual(relation([12., 13.], [10., 11.]), "robust_win")
        self.assertEqual(relation([10., 11.], [12., 13.]), "robust_loss")
        self.assertEqual(relation([10., 12.], [11., 13.]), "overlap")

    def test_aggregate_rounds_outward_and_preserves_missing_coverage(self):
        values = [[.1, .2], [.2, .3]]
        summary = interval_summary(values + [None])
        mean = summary["available_pair_mean_interval"]
        exact_lower = (Fraction(.1) + Fraction(.2)) / 2
        exact_upper = (Fraction(.2) + Fraction(.3)) / 2
        self.assertLessEqual(Fraction(mean[0]), exact_lower)
        self.assertGreaterEqual(Fraction(mean[1]), exact_upper)
        self.assertEqual(summary["complete_pairs"], 2)
        self.assertIsNone(summary["all_planned_mean_interval"])


if __name__ == "__main__":
    unittest.main()
