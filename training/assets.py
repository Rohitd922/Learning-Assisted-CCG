"""Verify released training assets and prepare fresh, portable data directories.

This module uses only the standard library. It never labels data, trains a model,
runs inference, or invokes a solver. Network access requires --download.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "training/assets.json"
CB_WARM = ROOT / "experiment_capital_budgeting/artifacts/deepset/exp_2026-08-22_05-12-53_tag_capital_budgeting_total_objective_milpsafe_v002"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verify_included() -> dict:
    data = metadata()
    for record in data["included_files"]:
        path = ROOT / record["path"]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError("Training asset changed: " + record["path"])
    splits = {}
    for application, expected in (("knapsack", {"train": 399, "validation": 101}), ("capital_budgeting", {"train": 400, "validation": 50, "test": 50})):
        corpus = data["corpora"][application]
        with (ROOT / corpus["split_record"]).open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        if len(rows) != 500 or Counter(row["split"] for row in rows) != expected:
            raise ValueError("Training split coverage changed: " + application)
        identity = "logical_instance" if application == "knapsack" else "global_instance_group"
        if len({row[identity] for row in rows}) != 500:
            raise ValueError("Duplicate training instance: " + application)
        splits[application] = expected
    corpus = data["corpora"]["knapsack"]
    members = corpus["archive"]["files"]
    if len(members) != 504 or len({row["path"] for row in members}) != 504:
        raise ValueError("Knapsack archive must contain 500 labeled CSVs and four allocation manifests")
    if sum(row["kind"] == "labeled_instance_csv" for row in members) != 500:
        raise ValueError("Knapsack training instance count changed")
    return {"included_files": len(data["included_files"]), "splits": splits, "knapsack_archive_members": len(members)}


def extract_verified(archive: Path, destination: Path, records: list[dict]) -> None:
    if destination.exists():
        raise FileExistsError("Use a fresh training data destination: " + str(destination))
    expected = {row["path"]: row for row in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate expected archive member")
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
        if len(infos) != len(expected) or {info.filename for info in infos} != set(expected):
            raise ValueError("Archive member set differs from released inventory")
        for info in infos:
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in info.filename or ":" in info.filename:
                raise ValueError("Unsafe archive member")
            if info.file_size != expected[info.filename]["bytes"]:
                raise ValueError("Archive member length changed: " + info.filename)
        destination.mkdir(parents=True)
        for info in infos:
            output = destination.joinpath(*PurePosixPath(info.filename).parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with source.open(info) as stream, output.open("xb") as target:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    target.write(block)
                    digest.update(block)
            if digest.hexdigest() != expected[info.filename]["sha256"]:
                raise ValueError("Archive member digest changed: " + info.filename)


def prepare_ks(archive: Path, destination: Path, download: bool = False) -> None:
    record = metadata()["corpora"]["knapsack"]["archive"]
    if download and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_name(archive.name + ".partial")
        with urllib.request.urlopen(record["url"]) as source, temporary.open("xb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if temporary.stat().st_size != record["bytes"] or sha256(temporary) != record["sha256"]:
            raise ValueError("Downloaded archive differs from released checksum; partial file preserved")
        temporary.rename(archive)
    if archive.stat().st_size != record["bytes"] or sha256(archive) != record["sha256"]:
        raise ValueError("Knapsack training archive differs from released checksum")
    extract_verified(archive, destination, record["files"])


def prepare_cb_warm(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError("Use a fresh capital warm-artifact destination")
    data_run = ROOT / metadata()["corpora"]["capital_budgeting"]["data_run"]
    names = ("architecture.json", "best_model_state.pt", "scalers.json", "config.json", "acceptance.json")
    for name in names:
        if not (CB_WARM / name).is_file():
            raise FileNotFoundError(CB_WARM / name)
    verify_included()
    destination.mkdir(parents=True)
    for name in names:
        shutil.copyfile(CB_WARM / name, destination / name)
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    config["data_run"] = str(data_run.resolve())
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (destination / "PUBLIC_PREPARATION.json").write_text(json.dumps({
        "original_config_sha256": sha256(CB_WARM / "config.json"),
        "changes": "Only data_run in this fresh copy points to the released original corpus on this host.",
        "model_weights_changed": False,
        "training_launched": False,
    }, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Verify included assets and both training split inventories")
    ks = sub.add_parser("prepare-ks", help="Verify and losslessly extract the original KS corpus")
    ks.add_argument("--archive", type=Path, required=True)
    ks.add_argument("--output", type=Path, required=True)
    ks.add_argument("--download", action="store_true", help="Download the public release asset if the archive does not exist")
    cb = sub.add_parser("prepare-cb-warm", help="Copy the original CB warm artifact with a portable data_run")
    cb.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify_included(), indent=2))
    elif args.command == "prepare-ks":
        prepare_ks(args.archive, args.output, args.download)
        print("Verified and extracted original KS training data: " + str(args.output))
    else:
        prepare_cb_warm(args.output)
        print("Prepared fresh CB warm-artifact copy: " + str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
