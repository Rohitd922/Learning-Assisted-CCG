"""Public-protocol tampering and command tests; no numerical launches."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from . import native


class PublicProtocolTests(unittest.TestCase):
    def fixture(self, root, application):
        records = {}
        sources = [native.KS_ENTRY, native.CB_ENTRY, "reproduce/native.py", "Project.toml", "Manifest.toml",
                   *native.KS_EXTRA_SOURCES, *(native.KS_CORE + name for name in native.KS_NATIVE_FILES)]
        models = ([native.KS_MODEL + "/size_20/best_model.pth"] if application == "ks" else
                  [native.CB_MODEL + "/" + name for name in ("architecture.json", "scalers.json", "best_model_state.pt")])
        for relative in sources + models:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"# test binding; never executed\n")
            records[relative] = {"roles": ["model" if relative in models else "source"]}
        (root / "reproduce/manifest.json").write_text(json.dumps({"files": records}), encoding="utf-8")
        path = root / "input.json"
        content = {"instance_id": "public-test", "data": {"p_bar": [1] * 20}}
        path.write_text(json.dumps(content) if application == "ks" else "1 10 4 20.5 0\n", encoding="utf-8")
        return native.prepare(application, path, root / "runs/test/protocol.json",
                              root / "runs/test/native", Path(sys.executable),
                              Path(sys.executable) if application == "ks" else None, root=root)

    def test_preparation_records_fresh_method_and_does_not_launch(self):
        for application in ("ks", "cb"):
            with self.subTest(application=application), TemporaryDirectory() as directory:
                root = Path(directory)
                protocol = self.fixture(root, application)
                self.assertFalse(protocol["historical_campaign_replay"])
                self.assertEqual(native.validate_protocol(protocol, application, root), native.SETTINGS[application])
                self.assertFalse((root / protocol["output_path"]).exists())
                if application == "ks":
                    self.assertEqual(protocol["budget_policy"]["arm"], "B")
                    self.assertEqual(protocol["budget_policy"]["routine_admission_limit"], 1)

    def test_source_input_and_model_changes_are_rejected(self):
        for kind in ("source_sha256", "input_sha256", "model_sha256"):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                root = Path(directory)
                protocol = self.fixture(root, "cb")
                (root / next(iter(protocol[kind]))).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    native.validate_protocol(protocol, "cb", root)

    def test_old_schema_changed_method_and_runtime_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture(root, "cb")
            variants = []
            item = deepcopy(original); item["schema_version"] = "historical"; variants.append(item)
            item = deepcopy(original); item["settings"]["online_seconds"] = 601; variants.append(item)
            item = deepcopy(original); item["python_sha256"] = "0" * 64; variants.append(item)
            for protocol in variants:
                with self.assertRaises(ValueError):
                    native.validate_protocol(protocol, "cb", root)

    def test_fresh_output_and_inside_checkout_paths_are_required(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = self.fixture(root, "cb")
            for relative in ("../outside", "C:/outside", "/outside", "folder\\file"):
                with self.assertRaises(ValueError):
                    native.member(root, relative)
            output = root / protocol["output_path"]
            output.mkdir()
            with self.assertRaises(ValueError):
                native.command(protocol, root / protocol["protocol_path"], root)

    def test_commands_preserve_main_settings(self):
        for application in ("ks", "cb"):
            with self.subTest(application=application), TemporaryDirectory() as directory:
                root = Path(directory)
                protocol = self.fixture(root, application)
                cmd = native.command(protocol, root / protocol["protocol_path"], root)
                self.assertIn(native.STAGE, cmd)
                self.assertEqual(cmd[cmd.index("--lower-target") + 1], "5" if application == "ks" else "8")
                self.assertEqual(cmd[cmd.index("--K" if application == "ks" else "--capacity") + 1], "16")


if __name__ == "__main__":
    unittest.main()
