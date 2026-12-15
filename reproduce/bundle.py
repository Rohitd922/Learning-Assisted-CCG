"""Export benchmark code and numerical artifacts without manuscript contents."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from .catalog import resolve_member, sha256
from .verify import check_files


ROOT_SETUP = (
    "README.md", ".gitignore", ".gitattributes", ".editorconfig", "Project.toml", "Manifest.toml",
    "LICENSE", "CITATION.md", "THIRD_PARTY_NOTICES.md",
    "pyproject.toml", "requirements.txt", "requirements-dev.txt", "requirements-cuda.txt",
    "scripts/check_repo_readiness.py", "scripts/update_tracking.py", "experiment_knapsack/README.md",
    "scripts/check_code_scope.py",
    "scripts/check_links.py",
    "experiment_capital_budgeting/README.md", "experiments/.gitignore",
    "experiment_knapsack/.gitignore", "experiment_capital_budgeting/.gitignore",
    "examples/summarize_results.py", "reproduce/EXPORT_RECEIPT.json",
)
TEXT_SUFFIXES = {".py", ".jl", ".md", ".txt", ".json", ".csv", ".toml", ".yml", ".yaml"}
EXCLUDED_PARTS = {".git", "__pycache__", ".pytest_cache", "build", "builds", "validation", "archive", "archives"}


def export_members(root: Path, manifest: dict) -> set[str]:
    members = {path for path, item in manifest["files"].items() if item["included"]}
    members.add("reproduce/manifest.json")
    # The package is flat; protocol snapshots are already explicit catalog files.
    package = root / "reproduce"
    if package.is_dir():
        members.update(path.relative_to(root).as_posix() for path in package.iterdir()
                       if path.is_file() and path.suffix in {".py", ".md"})
    for relative in ROOT_SETUP:
        if resolve_member(root, relative).is_file():
            members.add(relative)
    # These are compact source directories, never experiment/run directories.
    for folder in ("analysis", "results", "training", "docs", ".github/workflows"):
        directory = root / folder
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            relative = path.relative_to(root)
            if any(part in EXCLUDED_PARTS for part in relative.parts) or not path.is_file():
                continue
            if path.suffix.lower() in TEXT_SUFFIXES:
                members.add(relative.as_posix())
    for relative in members:
        resolve_member(root, relative)
    return members


def export(root: Path, manifest: dict, output: Path) -> tuple[Path, int]:
    root = root.resolve()
    raw_output = output if output.is_absolute() else root / output
    if os.path.lexists(raw_output):
        raise ValueError("Export destination already exists; choose a fresh directory")
    destination = raw_output.resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("Export destination must be a fresh directory inside the repository")
    if any(part in EXCLUDED_PARTS - {"build", "builds"} for part in destination.relative_to(root).parts):
        raise ValueError("Export destination cannot be an internal cache, archive, or Git directory")
    members = export_members(root, manifest)
    # A new export creates its own receipt; never hash an old receipt as itself.
    members.discard("reproduce/EXPORT_RECEIPT.json")
    source_roots = {Path(relative).parts[0] for relative in members if len(Path(relative).parts) > 1}
    if destination.relative_to(root).parts[0] in source_roots:
        raise ValueError("Export destination must be separate from included source directories")
    # Validate every included asset before creating an output directory.
    registered = {path: item for path, item in manifest["files"].items() if item["included"]}
    checked = check_files(root, registered)
    if not checked.ok:
        sample = (checked.missing + checked.changed + checked.unreadable)[:5]
        raise ValueError(f"Export source bindings failed: {len(checked.missing)} missing, "
                         f"{len(checked.changed)} changed, {len(checked.unreadable)} unreadable; {sample!r}")
    for relative in members:
        if not resolve_member(root, relative).is_file():
            raise ValueError(f"Missing export source: {relative!r}")
    destination.mkdir(parents=True, exist_ok=False)
    receipt = {}
    # A failed export remains reviewable; no existing tree is deleted or replaced.
    for relative in sorted(members):
        source = resolve_member(root, relative)
        target = resolve_member(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = sha256(target)
        expected = registered.get(relative, {}).get("sha256")
        if expected is not None and digest != expected:
            raise ValueError(f"Source changed while exporting: {relative!r}")
        receipt[relative] = {"sha256": digest, "bytes": target.stat().st_size}
    (destination / "reproduce/EXPORT_RECEIPT.json").write_text(json.dumps({
        "schema_version": 1, "scope": "LG-CCG benchmark code, inputs, models and numerical artifacts; manuscript excluded",
        "optional_large_evidence_included": False, "files": receipt,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination, len(members)
