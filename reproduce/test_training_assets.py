"""Focused release checks; no training, inference, or optimization."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from training import assets


class TrainingAssetsTests(unittest.TestCase):
    def test_original_corpora_and_split_inventories_are_complete(self):
        report = assets.verify_included()
        self.assertEqual(report["knapsack_archive_members"], 504)
        self.assertEqual(report["splits"]["knapsack"], {"train": 399, "validation": 101})
        self.assertEqual(report["splits"]["capital_budgeting"], {"train": 400, "validation": 50, "test": 50})

    def test_archive_does_not_accept_extra_or_duplicate_members(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w") as source:
                source.writestr("data.csv", b"x\n1\n")
                source.writestr("extra.txt", b"not a released asset")
            expected = [{"path": "data.csv", "bytes": 4, "sha256": hashlib.sha256(b"x\n1\n").hexdigest()}]
            with self.assertRaisesRegex(ValueError, "member set"):
                assets.extract_verified(archive, root / "output", expected)
            self.assertFalse((root / "output").exists())

    def test_archive_member_hash_is_checked_and_existing_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w") as source:
                source.writestr("data.csv", b"x\n1\n")
            expected = [{"path": "data.csv", "bytes": 4, "sha256": "0" * 64}]
            with self.assertRaisesRegex(ValueError, "digest changed"):
                assets.extract_verified(archive, root / "output", expected)
            with self.assertRaises(FileExistsError):
                assets.extract_verified(archive, root / "output", expected)

    def test_archive_paths_cannot_escape_the_new_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w") as source:
                source.writestr("../escape.csv", b"x")
            expected = [{"path": "../escape.csv", "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}]
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                assets.extract_verified(archive, root / "output", expected)
            self.assertFalse((root / "escape.csv").exists())


if __name__ == "__main__":
    unittest.main()
