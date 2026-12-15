"""Regressions for complete CB runtime coverage and historical observations."""
from copy import deepcopy
import unittest

from analysis.check_cb_master_evidence import (
    COMPARISONS, EVIDENCE, aggregate, read_csv,
)


class CapitalMasterEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = read_csv(EVIDENCE / "cases.csv")
        cls.solves = read_csv(EVIDENCE / "master_solves.csv")
        cls.comparisons = read_csv(COMPARISONS)

    def check_rows(self, cases=None, solves=None):
        return aggregate(self.cases if cases is None else cases,
                         self.solves if solves is None else solves,
                         self.comparisons)

    def test_supported_counts_and_maxima(self):
        summary = self.check_rows()
        self.assertEqual(summary["terminal_cases"], 250)
        self.assertEqual(summary["master_solves_total"], 852)
        self.assertEqual(summary["initial_accuracy_solves"], 834)
        self.assertEqual(summary["accuracy_refinement_solves"], 18)
        self.assertEqual(summary["final_active_scenarios_mean"], 5.472)
        self.assertEqual(summary["maximum_active_scenarios"], 10)
        self.assertEqual(summary["maximum_logged_master_variables"], 401)
        self.assertEqual(summary["maximum_variable_solves"][0]["instance_id"], "n50_seed26")
        self.assertEqual(summary["maximum_variable_solves"][0]["solve_index"], 4)

    def test_pool_and_active_are_distinct(self):
        summary = self.check_rows()
        self.assertEqual(summary["final_pool_scenarios_mean"], 5.484)
        self.assertEqual(summary["final_pool_scenarios_maximum"], 11)
        largest_pool = summary["final_pool_maximum_cases"][0]
        self.assertEqual(largest_pool["instance_id"], "n10_seed38")
        self.assertEqual(largest_pool["final_active_scenarios"], 9)

    def test_missing_case_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing.*terminal cases"):
            self.check_rows(cases=self.cases[:-1])

    def test_duplicate_case_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate terminal case"):
            self.check_rows(cases=self.cases + [self.cases[0]])

    def test_duplicate_solve_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate master solve"):
            self.check_rows(solves=self.solves + [self.solves[0]])

    def test_missing_solve_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete solve sequence"):
            self.check_rows(solves=self.solves[1:])

    def test_logged_dimensions_checked_independently(self):
        for field in ("logged_variables", "logged_variables_after",
                      "recorded_expected_variables_before", "reconstructed_variables"):
            with self.subTest(field=field):
                solves = deepcopy(self.solves)
                solves[0][field] = str(int(solves[0][field]) + 1)
                with self.assertRaisesRegex(ValueError, "master dimension mismatch"):
                    self.check_rows(solves=solves)

    def test_reported_observations_are_immutable(self):
        for field, value in (("algorithm_seconds", "1.0"), ("decision_id", "0" * 64)):
            with self.subTest(field=field):
                cases = deepcopy(self.cases)
                cases[0][field] = value
                with self.assertRaisesRegex(ValueError, "reported.*changed"):
                    self.check_rows(cases=cases)

    def test_refinement_accounting_cannot_be_dropped(self):
        cases = deepcopy(self.cases)
        case = next(row for row in cases if int(row["accuracy_refinement_solves"]) > 0)
        case["accuracy_refinement_solves"] = "0"
        with self.assertRaisesRegex(ValueError, "refinement count mismatch"):
            self.check_rows(cases=cases)


if __name__ == "__main__":
    unittest.main()
