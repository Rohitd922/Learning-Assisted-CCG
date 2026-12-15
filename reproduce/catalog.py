"""Read the explicit, immutable-path catalog without importing application code."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "reproduce/manifest.json"
SOURCE_ROLES = {"source", "dependency", "protocol", "protocol_snapshot", "support_source"}
ASSET_ROLES = {"input", "model", "evidence"}


def resolve_member(root: Path, relative: str) -> Path:
    """Reject absolute paths, parent traversal and symlinks escaping the root."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("Catalog paths must be nonempty relative POSIX paths")
    posix, windows = PurePosixPath(relative), PureWindowsPath(relative)
    if posix.is_absolute() or windows.drive or ".." in posix.parts or any(part.lower() == ".git" for part in posix.parts):
        raise ValueError(f"Unsafe catalog path: {relative!r}")
    root = root.resolve()
    member = root.joinpath(*posix.parts)
    if not member.resolve().is_relative_to(root):
        raise ValueError(f"Catalog path escapes the repository: {relative!r}")
    return member


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(root: Path = ROOT) -> dict:
    manifest = json.loads(resolve_member(root, MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("Unsupported companion catalog")
    for relative, record in manifest["files"].items():
        resolve_member(root, relative)
        digest = record.get("sha256", "")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Invalid catalog digest: {relative!r}")
        if not isinstance(record.get("roles"), list) or type(record.get("included")) is not bool:
            raise ValueError(f"Invalid catalog record: {relative!r}")
    return manifest


def selected_files(manifest: dict, *, assets: bool = False, full_evidence: bool = False) -> dict:
    selected = {}
    for relative, record in manifest["files"].items():
        roles = set(record["roles"])
        if (roles & SOURCE_ROLES or assets and record["included"] and roles & ASSET_ROLES
                or full_evidence and "evidence" in roles):
            selected[relative] = record
    return selected
