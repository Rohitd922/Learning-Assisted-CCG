"""Protect model provenance and the distinction between unknown and zero."""
import copy
import unittest

from training.verify_capital_optimizer import EVIDENCE, read_json, verify


class CapitalOptimizerEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = read_json(EVIDENCE)

    def test_released_lineage_and_saved_epoch_selection(self):
        self.assertEqual(verify(evidence=self.evidence)["ranking_selected_epoch"], 17)

    def test_unknown_warm_decay_is_not_zero(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["mse_pretraining"]["historical_weight_decay"] = 0.0
        with self.assertRaisesRegex(ValueError, "was imputed"):
            verify(evidence=evidence)

    def test_selected_model_cannot_be_assigned_another_warm_checkpoint(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["ranking_fine_tuning"]["warm_model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "warm checkpoint"):
            verify(evidence=evidence)

    def test_optimizer_cannot_be_relabelled_adamw(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["ranking_fine_tuning"]["historical_optimizer_class"] = "torch.optim.AdamW"
        with self.assertRaisesRegex(ValueError, "constructor-default"):
            verify(evidence=evidence)


if __name__ == "__main__":
    unittest.main()
