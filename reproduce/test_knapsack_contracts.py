"""Solver-free contracts of the retained public KS policy and controller.

The adapter below supplies explicit synthetic original-model endpoints and
resource counts. It does not import campaign tooling, models, or optimizers.
"""
from __future__ import annotations

import math
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.cnas_ks_budget_tuning_20261209_v1 import controller, policy


class OriginalModelFixture:
    """Five-block original-model API with an authoritative master-call ledger."""

    fingerprint = "synthetic-original-knapsack"
    evaluator_version = "synthetic-exact-endpoints-v1"
    base_rows = 1
    base_variables = 1

    def __init__(self, *, total_used=0, eligible=True, quality=True,
                 feasible=True, wrong_rows=False):
        self.ids = tuple(f"scenario_{i}" for i in range(5))
        self.block_rows = dict.fromkeys(self.ids, 1)
        self.block_variables = dict.fromkeys(self.ids, 1)
        self.total_used, self.inner_used = total_used, 0
        self.solve_calls = 0
        self.eligible, self.quality = eligible, quality
        self.feasible, self.wrong_rows = feasible, wrong_rows

    def begin_master_invocation(self):
        self.inner_used = 0

    def master_budget_state(self):
        return dict(policy.budget_policy_record("B"), total_used=self.total_used,
                    inner_used=self.inner_used)

    def rank(self, x, ids):
        return {sid: float(i) for i, sid in enumerate(ids)}

    def solve(self, active, installed_bound, deadline, guard):
        rows = self.base_rows + len(active) + int(math.isfinite(installed_bound))
        guard(rows + int(self.wrong_rows), self.base_variables + len(active),
              ("base", "scenario", "bound"))
        self.solve_calls += 1
        self.total_used += 1
        self.inner_used += 1
        return controller.MasterResult(
            x=(1, 0), z=10., solver_bound=0., delta=0.,
            eligible=self.eligible, status="OPTIMAL" if self.quality else "TIME_LIMIT",
            metadata=dict(validated_primal=self.eligible,
                          master_comparison_quality_adequate=self.quality))

    def validate_decision(self, x):
        return tuple(x)

    def evaluate(self, x, sid, deadline, *, refinement):
        return controller.Endpoint(10., 10., self.feasible, "synthetic exact recourse")


def make_controller(adapter, *, clock=lambda: 0.):
    return controller.Controller(
        adapter,
        controller.Config(sense="min", row_budget=7, block_cap=16,
                          epsilon_pool=1., tau_num=1e-8, variable_budget=6,
                          lower_target=5),
        initial_bound=0., clock=clock)


def episode(engine, adapter, *, version=1, deadline=100.):
    return engine.run_episode(adapter.ids, version, (1, 0), deadline)


class KnapsackContracts(unittest.TestCase):
    def setUp(self):
        # These contracts must not become dependent on private campaign gates.
        self.enterContext(patch.object(Path, "read_text", side_effect=AssertionError(
            "Numerical contract tests must not read campaign/provenance files")))
        self.enterContext(patch.object(Path, "open", side_effect=AssertionError(
            "Numerical contract tests must not open campaign files")))

    def test_primary_budget_b_and_strict_ledger_configuration(self):
        budget = policy.budget_policy_record("B")
        self.assertEqual((budget["outer_search_round_limit"], budget["total_master_budget"],
                          budget["inner_master_budget"], budget["routine_admission_limit"],
                          budget["closing_master_reserve"]), (5, 8, 3, 1, 1))
        self.assertEqual(policy.validate_budget_policy(budget), budget)
        for field, value in [("total_master_budget", 9), ("inner_master_budget", 4),
                             ("routine_admission_limit", True), ("extra", 1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy.validate_budget_policy(dict(budget, **{field: value}))
        budget["total_master_budget"] = 999
        self.assertEqual(policy.budget_policy_record("B")["total_master_budget"], 8)

    def test_accuracy_contract_rejects_changed_gaps_and_type_coercion(self):
        record = policy.policy_record()
        self.assertEqual((record["master_relative_gap"], record["master_absolute_gap"],
                          record["pool_relative_accuracy"], record["global_normalized_accuracy"]),
                         (.0125, 0., .01, .01))
        self.assertTrue(record["pool_gap_is_diagnostic_only"])
        self.assertFalse(record["automatic_zero_gap_tail"])
        for field, value in [("master_relative_gap", .01), ("online_seconds", True),
                             ("require_pool_gap_for_handoff", True)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy.validate_policy(dict(record, **{field: value}))

    def test_reference_scale_and_configured_stop_do_not_imply_a_certificate(self):
        self.assertEqual(policy.epsilon_pool(200.), 2.)
        for bad in (0., True, math.inf, math.nan):
            with self.subTest(scale=bad), self.assertRaises(ValueError):
                policy.epsilon_pool(bad)
        diagnostic = policy.native_target_sufficiency(100., 0., 1.)
        self.assertFalse(diagnostic["configured_pool_certificate_promised"])
        self.assertFalse(diagnostic["actual_sufficient_if_full_archive_audit_passes"])
        self.assertIsNone(diagnostic["actual_outward_raw_gap_plus_delta_mu"])
        attained = policy.native_target_sufficiency(
            100., 0., 1., raw_bound=99.5, bound_status_valid=True)
        self.assertTrue(attained["actual_sufficient_if_full_archive_audit_passes"])
        self.assertGreaterEqual(attained["actual_outward_raw_gap_plus_delta_mu"], .5)

    def test_native_quality_uses_attained_gap_or_optimal_status(self):
        self.assertTrue(policy.master_quality_adequate("OPTIMAL", None))
        self.assertTrue(policy.master_quality_adequate("TIME_LIMIT", .0125))
        for gap in (None, .0125001, math.nan, math.inf):
            with self.subTest(gap=gap):
                self.assertFalse(policy.master_quality_adequate("TIME_LIMIT", gap))

    def test_handoff_acceptance_does_not_fabricate_a_pool_certificate(self):
        audited = dict(complete=True, audit_pass=True, eligible=True)
        result = policy.handoff_diagnostics(10., 1., 1e-8, **audited)
        self.assertEqual(result["handoff_certification"],
                         "full_archive_level_audited_pool_gap_uncertified")
        self.assertFalse(result["pool_gap_certified"])
        self.assertTrue(policy.handoff_diagnostics(.5, 1., 1e-8, **audited)["pool_gap_certified"])
        for field in audited:
            result = policy.handoff_diagnostics(.5, 1., 1e-8, **dict(audited, **{field: False}))
            self.assertEqual(result["handoff_certification"], "not_an_accepted_handoff")

    def test_full_domain_gap_requires_feasibility_identity_and_ordered_bounds(self):
        args = dict(robust_feasible=True, decision_id="exact-binary-decision",
                    provenance="synthetic original-domain bounds")
        result = policy.ks_global_gap(99.5, 100., **args)
        self.assertTrue(result["met"])
        self.assertEqual(result["normalized_gap"], .005)
        for field, value in [("robust_feasible", False), ("decision_id", None),
                             ("provenance", None)]:
            self.assertFalse(policy.ks_global_gap(99.5, 100., **dict(args, **{field: value}))["met"])
        self.assertFalse(policy.ks_global_gap(None, 100., **args)["met"])
        with self.assertRaises(ValueError):
            policy.ks_global_gap(101., 100., **args)
        with self.assertRaises(ValueError):
            policy.ks_global_gap(99.5, 100., target=.1, **args)

    def test_controller_accepts_audited_handoff_with_uncertified_gap(self):
        adapter = OriginalModelFixture()
        result = episode(make_controller(adapter), adapter)
        self.assertEqual(result["status"], "accepted_for_adversary")
        self.assertEqual(adapter.solve_calls, 1)
        self.assertTrue(result["accepted_for_current_pool"])
        self.assertFalse(result["last_accepted"]["pool_gap_certified"])
        self.assertIsNone(result["global_gap"])

    def test_controller_rejects_unvalidated_primal_after_a_complete_audit(self):
        adapter = OriginalModelFixture(eligible=False)
        result = episode(make_controller(adapter), adapter)
        self.assertEqual((result["status"], result["detail"]),
                         ("native_primal_unresolved", "original_native_primal_not_validated"))
        self.assertTrue(result["records"][0]["audit_pass"])
        self.assertFalse(result["accepted_for_current_pool"])
        self.assertIsNone(result["last_accepted"])

    def test_unknown_recourse_feasibility_is_not_an_accepted_decision(self):
        adapter = OriginalModelFixture(feasible=None)
        result = episode(make_controller(adapter), adapter)
        self.assertEqual(result["status"], "audit_unresolved")
        self.assertFalse(result["accepted_for_current_pool"])
        self.assertIsNone(result["last_accepted"])

    def test_total_master_cap_blocks_another_solve_and_terminal_replay(self):
        adapter = OriginalModelFixture(total_used=8)
        engine = make_controller(adapter)
        result = episode(engine, adapter)
        self.assertEqual((result["status"], result["detail"]),
                         ("master_budget_exhausted", "total_actual_master_limit"))
        self.assertEqual(adapter.solve_calls, 0)
        self.assertEqual(episode(engine, adapter), result)
        self.assertEqual(adapter.solve_calls, 0)

    def test_last_allowed_master_is_paid_before_total_cap_stops_refinement(self):
        adapter = OriginalModelFixture(total_used=7, eligible=False, quality=False)
        result = episode(make_controller(adapter), adapter)
        self.assertEqual(result["status"], "master_budget_exhausted")
        self.assertEqual((adapter.total_used, adapter.solve_calls), (8, 1))
        self.assertFalse(result["accepted_for_current_pool"])

    def test_quality_refinement_consumes_the_three_call_invocation_cap(self):
        adapter = OriginalModelFixture(eligible=False, quality=False)
        result = episode(make_controller(adapter), adapter)
        self.assertEqual((result["status"], result["detail"]),
                         ("inner_budget_exhausted", "invocation_actual_master_limit"))
        self.assertEqual((adapter.inner_used, adapter.total_used, adapter.solve_calls), (3, 3, 3))
        self.assertEqual(result["accuracy_master_calls"], 2)
        self.assertFalse(result["accepted_for_current_pool"])

    def test_original_row_accounting_is_guarded_before_a_solve(self):
        adapter = OriginalModelFixture(wrong_rows=True)
        result = episode(make_controller(adapter), adapter)
        self.assertEqual(result["status"], "invariant_violation")
        self.assertIn("row/variable/count invariant", result["detail"])
        self.assertEqual(adapter.solve_calls, 0)
        self.assertFalse(result["accepted_for_current_pool"])

    def test_shared_deadline_prevents_a_new_solve(self):
        adapter = OriginalModelFixture()
        result = episode(make_controller(adapter, clock=lambda: 100.), adapter)
        self.assertEqual(result["status"], "budget")
        self.assertEqual(adapter.solve_calls, 0)


if __name__ == "__main__":
    unittest.main()
