"""Keep the reviewed objective/time observations intact during release updates."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
KS = "results/incumbents_at_stop_20261213/all504_incumbents.csv"
CB = "results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv"
# Original bytes at reviewed commit f2847494e5cf18fe533eb1c8159ff7d6465d2fba.
IDENTITIES = {
    KS: "570bcd256ccefede5f3bfff4c139ad45b809a399832f719de1d7d06beb62eb31",
    CB: "5861947fb35312448896baf2f2c8ddda826b5a12ec94adb9ea90ea2b6196f822",
    "reproduce/data/knapsack_original_observations.csv":
        "81ec65d152c82195e841d13b83f7a938a145a03efee67e1257d1aaaf904e15ea",
    "reproduce/data/capital_original_method_values.csv":
        "f5c907075550560d0bc667837a7c6bcd4d2e9440afe4da42bc5facd2dd65f750",
}


def rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ObservationIdentityTests(unittest.TestCase):
    def test_reviewed_observation_bytes_unchanged(self):
        for relative, expected in IDENTITIES.items():
            with self.subTest(path=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_knapsack_benchmark_coverage(self):
        data = rows(KS)
        self.assertEqual(len(data), 504)
        self.assertEqual(len({row["instance_id"] for row in data}), 504)
        self.assertEqual(Counter(int(row["size"]) for row in data),
                         Counter({size: 72 for size in range(20, 81, 10)}))

    def test_capital_benchmark_coverage(self):
        data = rows(CB)
        self.assertEqual(len(data), 250)
        expected = {(n, seed) for n in range(10, 51, 10) for seed in range(1, 51)}
        self.assertEqual({(int(row["project_count"]), int(row["seed"])) for row in data}, expected)
        self.assertEqual(len({row["instance_id"] for row in data}), 250)


if __name__ == "__main__":
    unittest.main()
