#!/usr/bin/env python3
"""Check candidate Git files for common publication mistakes.

The default checks tracked and non-ignored untracked working-tree files. Use
--staged to check only added/changed index entries, including their staged bytes.
Known token/private-key patterns are checked in non-NUL files up to 2 MiB;
larger files still receive filename and size checks.
This is a limited secret check, not a full secret scanner or a history audit.
It does not change files, the index, or Git configuration, and uses no network.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterator


MIB = 1024 * 1024
MAX_TEXT_BYTES = 2 * MIB
BATCH_BYTES = 16 * MIB
SECRET_PATTERNS = (
    ("private-key header", rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    ("GitHub token", rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b"),
    ("AWS access-key identifier", rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    ("OpenAI-style secret key", rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
    ("Slack token", rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    ("Google API key", rb"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("Stripe live secret key", rb"\bsk_live_[A-Za-z0-9]{16,}\b"),
    ("Hugging Face token", rb"\bhf_[A-Za-z0-9]{30,}\b"),
    ("npm token", rb"\bnpm_[A-Za-z0-9]{36,}\b"),
)
SECRET_PATTERNS = tuple((label, re.compile(pattern)) for label, pattern in SECRET_PATTERNS)


class InspectionError(Exception):
    """An inspection could not be completed safely."""


@dataclass(frozen=True)
class Entry:
    mode: str
    oid: str
    stage: int


@dataclass(frozen=True)
class Finding:
    level: str
    path: str
    message: str


def git(root: Path | None, *args: str, data: bytes | None = None) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, input=data, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False,
        )
    except OSError as exc:
        raise InspectionError(f"cannot execute Git ({type(exc).__name__})") from exc
    if result.returncode:
        # Git's output may contain filenames or other user data; do not echo it.
        raise InspectionError(f"Git {args[0]} failed with exit code {result.returncode}")
    return result.stdout


def decode_path(raw: bytes) -> str:
    return raw.decode("utf-8", errors="surrogateescape")


def index_entries(root: Path) -> dict[str, list[Entry]]:
    entries: dict[str, list[Entry]] = {}
    for record in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        entries.setdefault(decode_path(raw_path), []).append(Entry(mode, oid, int(stage)))
    return entries


def sensitive_name(path: str) -> bool:
    parts = path.replace("\\", "/").lower().split("/")
    name = parts[-1]
    example = name.endswith((".example", ".template", ".sample"))
    if (name == ".env" or name.startswith(".env.") or name.endswith(".env")) and not example:
        return True
    if name in {
        "gurobi.lic", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
        ".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials",
    }:
        return True
    if name.endswith((".key", ".p12", ".pfx")):
        return True
    return any(
        parts[i:i + 2] in ([".aws", "credentials"], [".docker", "config.json"])
        for i in range(len(parts) - 1)
    )


def inspect_size(path: str, size: int, findings: list[Finding]) -> None:
    if size > 100 * MIB:
        findings.append(Finding("ERROR", path, f"file exceeds 100 MiB ({size:,} bytes)"))
    elif size > 50 * MIB:
        findings.append(Finding("WARNING", path, f"file exceeds 50 MiB ({size:,} bytes)"))


def inspect_content(path: str, content: bytes, findings: list[Finding]) -> None:
    if b"\0" in content:
        return
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(content):
            findings.append(Finding("ERROR", path, f"possible {label}; matching value withheld"))


def inspect_worktree(root: Path, paths: list[str], entries: dict[str, list[Entry]],
                     findings: list[Finding]) -> None:
    for path in paths:
        if any(entry.mode == "160000" for entry in entries.get(path, ())):
            findings.append(Finding("ERROR", path, "Gitlink requires review before publishing"))
            continue
        full_path = root / path
        try:
            info = full_path.lstat()
            if stat.S_ISDIR(info.st_mode):
                if os.path.lexists(full_path / ".git"):
                    message = "nested Git repository requires review before publishing"
                else:
                    message = "candidate directory could not be inspected as a file"
                findings.append(Finding("ERROR", path, message))
                continue
            if stat.S_ISLNK(info.st_mode):
                # Inspect the link itself; never follow it outside the repository.
                content = os.fsencode(os.readlink(full_path))
                inspect_size(path, len(content), findings)
                inspect_content(path, content, findings)
                continue
            if not stat.S_ISREG(info.st_mode):
                findings.append(Finding("ERROR", path, "unsupported file type"))
                continue
            inspect_size(path, info.st_size, findings)
            if info.st_size <= MAX_TEXT_BYTES:
                with full_path.open("rb") as handle:
                    content = handle.read(MAX_TEXT_BYTES + 1)
                if len(content) > MAX_TEXT_BYTES:
                    findings.append(Finding("ERROR", path, "file changed during inspection; rerun check"))
                else:
                    inspect_content(path, content, findings)
        except OSError as exc:
            findings.append(Finding("ERROR", path, f"cannot inspect file ({type(exc).__name__})"))


def blob_contents(root: Path, blobs: list[tuple[str, int]]) -> Iterator[tuple[str, bytes]]:
    """Read index blobs in bounded batches without shell quoting or pathname parsing."""
    batch: list[tuple[str, int]] = []
    batch_size = 0
    for blob in [*blobs, ("", 0)]:
        oid, size = blob
        if batch and (not oid or batch_size + size > BATCH_BYTES):
            output = git(root, "cat-file", "--batch", data="".join(
                f"{item_oid}\n" for item_oid, _ in batch
            ).encode("ascii"))
            offset = 0
            for expected_oid, expected_size in batch:
                end = output.find(b"\n", offset)
                if end < 0:
                    raise InspectionError("incomplete staged blob response")
                expected_header = f"{expected_oid} blob {expected_size}".encode("ascii")
                if output[offset:end] != expected_header:
                    raise InspectionError("unexpected staged blob metadata")
                offset = end + 1
                content = output[offset:offset + expected_size]
                offset += expected_size
                if len(content) != expected_size or output[offset:offset + 1] != b"\n":
                    raise InspectionError("incomplete staged blob content")
                offset += 1
                yield expected_oid, content
            if offset != len(output):
                raise InspectionError("unexpected trailing staged blob data")
            batch = []
            batch_size = 0
        if oid:
            batch.append(blob)
            batch_size += size


def inspect_index(root: Path, paths: list[str], entries: dict[str, list[Entry]],
                  findings: list[Finding]) -> None:
    oid_paths: dict[str, list[str]] = {}
    for path in paths:
        versions = entries.get(path, [])
        if len(versions) != 1 or versions[0].stage != 0:
            findings.append(Finding("ERROR", path, "unmerged or missing index entry"))
        elif versions[0].mode == "160000":
            findings.append(Finding("ERROR", path, "Gitlink requires review before publishing"))
        else:
            oid_paths.setdefault(versions[0].oid, []).append(path)
    if not oid_paths:
        return
    sizes = git(root, "cat-file", "--batch-check", data="".join(
        f"{oid}\n" for oid in oid_paths
    ).encode("ascii")).splitlines()
    if len(sizes) != len(oid_paths):
        raise InspectionError("incomplete staged blob size response")
    small_blobs = []
    for expected_oid, line in zip(oid_paths, sizes):
        fields = line.decode("ascii").split()
        if len(fields) != 3 or fields[:2] != [expected_oid, "blob"]:
            raise InspectionError("cannot inspect staged blob metadata")
        size = int(fields[2])
        for path in oid_paths[expected_oid]:
            inspect_size(path, size, findings)
        if size <= MAX_TEXT_BYTES:
            small_blobs.append((expected_oid, size))
    for oid, content in blob_contents(root, small_blobs):
        for path in oid_paths[oid]:
            inspect_content(path, content, findings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staged", action="store_true", help="inspect added/changed staged blobs, not working-tree bytes")
    args = parser.parse_args()
    findings: list[Finding] = []
    try:
        root = Path(decode_path(git(None, "rev-parse", "--show-toplevel").rstrip(b"\r\n")))
        entries = index_entries(root)
        if args.staged:
            raw_paths = git(root, "diff", "--cached", "--name-only", "--no-renames",
                            "--diff-filter=ACMRTUX", "-z")
        else:
            raw_paths = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
        paths = sorted({decode_path(path) for path in raw_paths.split(b"\0") if path})
        for path in paths:
            if sensitive_name(path):
                findings.append(Finding("ERROR", path, "sensitive filename requires review before publishing"))
        if args.staged:
            inspect_index(root, paths, entries, findings)
        else:
            inspect_worktree(root, paths, entries, findings)
    except (InspectionError, ValueError, UnicodeError) as exc:
        print(f"ERROR: inspection failed ({exc})")
        return 1
    for finding in findings:
        print(f"{finding.level}: {ascii(finding.path)}: {finding.message}")
    errors = sum(finding.level == "ERROR" for finding in findings)
    warnings = sum(finding.level == "WARNING" for finding in findings)
    source = "staged index" if args.staged else "working tree"
    print(f"Checked {len(paths)} candidate paths ({source}); {errors} errors, {warnings} warnings.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
