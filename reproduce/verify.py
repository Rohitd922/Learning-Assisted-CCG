"""Verify catalog bindings and distinguish included assets from optional traces."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .catalog import ASSET_ROLES, resolve_member, selected_files, sha256


@dataclass
class Verification:
    checked: int = 0
    missing: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.changed or self.unreadable)


def check_files(root: Path, records: dict) -> Verification:
    result = Verification()
    for relative, record in sorted(records.items()):
        try:
            path = resolve_member(root, relative)
            if not path.is_file():
                result.missing.append(relative)
                continue
            result.checked += 1
            if sha256(path) != record["sha256"]:
                result.changed.append(relative)
        except FileNotFoundError:
            result.missing.append(relative)
        except (OSError, ValueError):
            result.unreadable.append(relative)
    return result


def availability(root: Path, records: dict) -> dict[str, int]:
    counts = {"present": 0, "missing": 0, "unreadable": 0}
    for relative in records:
        try:
            path = resolve_member(root, relative)
            path.stat()
            counts["present" if path.is_file() else "missing"] += 1
        except FileNotFoundError:
            counts["missing"] += 1
        except (OSError, ValueError):
            counts["unreadable"] += 1
    return counts


def verify(root: Path, manifest: dict, *, assets: bool = False,
           full_evidence: bool = False) -> Verification:
    return check_files(root, selected_files(manifest, assets=assets or full_evidence,
                                            full_evidence=full_evidence))


def asset_groups(manifest: dict) -> tuple[dict, dict]:
    included, optional = {}, {}
    for relative, record in manifest["files"].items():
        if set(record["roles"]) & ASSET_ROLES:
            (included if record["included"] else optional)[relative] = record
    return included, optional
