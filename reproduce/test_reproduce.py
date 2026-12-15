"""Temporary-tree checks of binding failures, export safety and standalone use."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .bundle import export
from .catalog import load_manifest, resolve_member, sha256
from .verify import check_files, verify


class CompanionTests(unittest.TestCase):
    def fixture(self, root: Path) -> dict:
        records = {}
        for relative, content, role, included in (
            ("science/source.py", b"VALUE = 1\n", "source", True),
            ("inputs/model.pth", b"small fixed artifact\n", "model", True),
            ("traces/optional.json", b"{}\n", "evidence", False),
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            records[relative] = dict(sha256=sha256(path), bytes=len(content), roles=[role], included=included)
        package = root / "reproduce"
        package.mkdir()
        # Real package code in the fixture makes standalone CLI use meaningful.
        for path in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(path, package / path.name)
        manifest = dict(schema_version=1, files=records, studies=[])
        (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_missing_and_changed_bindings_are_distinguished(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            (root / "science/source.py").write_text("VALUE = 2\n", encoding="utf-8")
            (root / "inputs/model.pth").unlink()
            result = verify(root, manifest, assets=True)
            self.assertFalse(result.ok)
            self.assertEqual(result.changed, ["science/source.py"])
            self.assertEqual(result.missing, ["inputs/model.pth"])

    def test_invalid_catalog_paths_and_external_symlink_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ("../outside", "C:/outside", "/outside", ".git/config", ".GIT/config", "folder\\file"):
                with self.assertRaises(ValueError):
                    resolve_member(root, relative)
            link = root / "link"
            try:
                link.symlink_to(root.parent, target_is_directory=True)
            except OSError:
                return  # Windows may not grant symlink creation privileges.
            with self.assertRaises(ValueError):
                resolve_member(root, "link/outside")

    def test_existing_outside_and_source_directory_outputs_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            existing = root / "existing"
            existing.mkdir()
            (existing / "preserve.txt").write_text("preserve", encoding="utf-8")
            for output in (existing, root, root.parent / "outside-companion", root / "science/nested"):
                with self.assertRaises(ValueError):
                    export(root, manifest, output)
            self.assertEqual((existing / "preserve.txt").read_text(), "preserve")

    def test_missing_or_changed_included_asset_prevents_output_creation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            artifact = root / "inputs/model.pth"
            artifact.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source bindings failed"):
                export(root, manifest, root / "dist/changed")
            self.assertFalse((root / "dist/changed").exists())
            artifact.unlink()
            with self.assertRaisesRegex(ValueError, "source bindings failed"):
                export(root, manifest, root / "dist/missing")
            self.assertFalse((root / "dist/missing").exists())

    def test_clean_export_is_standalone_and_excludes_builds_and_optional_traces(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            for relative in ("paper/article.tex", "paper/figures/plot.pdf", "docs/setup.md",
                             "analysis/figures/generate.py", "results/observations.csv",
                             "paper/article.pdf", "paper/build/intermediate.tex", "unused/private.env"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            destination, _ = export(root, manifest, root / "dist/companion")
            self.assertTrue((destination / "analysis/figures/generate.py").is_file())
            self.assertTrue((destination / "results/observations.csv").is_file())
            for relative in ("paper/article.tex", "paper/figures/plot.pdf", "paper/article.pdf", "paper/build/intermediate.tex", "unused/private.env", "traces/optional.json"):
                self.assertFalse((destination / relative).exists(), relative)
            self.assertTrue(check_files(destination, {
                path: item for path, item in manifest["files"].items() if item["included"]
            }).ok)
            result = subprocess.run([sys.executable, "-B", "-m", "reproduce", "verify", "--assets"],
                                    cwd=destination, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("1 missing", result.stdout)  # Clearly identifies optional external trace.
            full = verify(destination, load_manifest(destination), full_evidence=True)
            self.assertEqual(full.missing, ["traces/optional.json"])


if __name__ == "__main__":
    unittest.main()
