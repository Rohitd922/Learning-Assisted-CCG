"""Check repository-local Markdown links using only the standard library.

Checks tracked paths with GitHub's case sensitivity. An exported ZIP can use
its receipt when no checkout is present. External sites are not requested.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "/Rohitd922/Learning-Assisted-CCG"
LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(?:<([^>\n]+)>|([^\s)]+))(?:\s+[\"'][^\n]*[\"'])?\s*\)")
REFERENCE = re.compile(r"^\s{0,3}\[[^\]\n]+\]:\s*<?([^\s>]+)>?", re.MULTILINE)


def inventory() -> set[str]:
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                            capture_output=True, text=True)
    if result.returncode == 0 and Path(result.stdout.strip()).resolve() == ROOT:
        paths = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
        return set(filter(None, paths.decode("utf-8").split("\0")))
    receipt = json.loads((ROOT / "reproduce/EXPORT_RECEIPT.json").read_text(encoding="utf-8"))
    return set(receipt["files"]) | {"reproduce/EXPORT_RECEIPT.json"}


def without_code(text: str) -> str:
    # Replacing with blank lines preserves source line numbers in diagnostics.
    lines, fence = [], None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
            lines.append("\n")
        else:
            lines.append("\n" if fence else line)
    return "".join(lines)


def anchors(text: str) -> set[str]:
    result, counts = set(), {}
    for line in without_code(text).splitlines():
        match = re.match(r"^ {0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$", line)
        if match:
            heading = re.sub(r"<[^>]+>", "", match.group(1)).lower()
            slug = re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")
            number = counts.get(slug, 0)
            counts[slug] = number + 1
            result.add(slug + ("-" + str(number) if number else ""))
    result.update(re.findall(r"<(?:a|h[1-6])\b[^>]*\b(?:id|name)=[\"']([^\"']+)", text))
    return result


def local_target(source: str, url: str):
    parsed = urlsplit(url)
    path, fragment = unquote(parsed.path), unquote(parsed.fragment)
    if parsed.scheme or parsed.netloc:
        if parsed.netloc == "github.com" and path.startswith(REPOSITORY + "/"):
            remainder = path[len(REPOSITORY) + 1:]
            for prefix in ("blob/main/", "tree/main/"):
                if remainder.startswith(prefix):
                    return posixpath.normpath(remainder[len(prefix):]), fragment
        return None
    if not path:
        return source, fragment
    if path.startswith("/"):
        raise ValueError("root-relative URL does not resolve within this repository")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
    if target == ".." or target.startswith("../"):
        raise ValueError("link escapes the repository")
    return target, fragment


def main() -> int:
    files = inventory()
    directories = {"."}
    for name in files:
        directories.update(str(parent) for parent in PurePosixPath(name).parents)
    checked, errors, markdown = 0, [], sorted(p for p in files if p.lower().endswith(".md"))
    for source in markdown:
        text = without_code((ROOT / source).read_text(encoding="utf-8-sig"))
        links = [(m.start(), m.group(1) or m.group(2)) for m in LINK.finditer(text)]
        links.extend((m.start(), m.group(1)) for m in REFERENCE.finditer(text))
        for start, url in links:
            try:
                resolved = local_target(source, url)
                if resolved is None:
                    continue
                target, fragment = resolved
                checked += 1
                if target not in files and target not in directories:
                    raise ValueError("target is absent or its case differs from the tracked path")
                if target in files and not (ROOT / target).is_file():
                    raise ValueError("tracked target is missing from the checkout")
                anchor_file = target
                if target in directories:
                    anchor_file = next((p for p in (posixpath.join(target, "README.md"),)
                                        if p.removeprefix("./") in files), "")
                    anchor_file = anchor_file.removeprefix("./")
                if fragment and anchor_file.lower().endswith(".md"):
                    available = anchors((ROOT / anchor_file).read_text(encoding="utf-8-sig"))
                    if fragment.removeprefix("user-content-") not in available:
                        raise ValueError("Markdown heading anchor is absent")
            except (OSError, ValueError) as error:
                errors.append(f"{source}:{text.count(chr(10), 0, start) + 1}: {url}: {error}")
    for error in errors:
        print("BROKEN:", error)
    print(f"Checked {checked} local links in {len(markdown)} Markdown files; {len(errors)} broken.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
