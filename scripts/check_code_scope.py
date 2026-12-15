"""Reject private development material and manuscript assets in tracked files."""
import json
from pathlib import Path, PurePosixPath
import subprocess


def main():
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf-8").split("\0")
    forbidden_extensions = {".tex", ".bib", ".cls", ".sty", ".bst", ".pdf", ".docx", ".odt"}
    forbidden_roots = {"paper", "manuscripts", "research_revision"}
    private_fields = {"performance_gate_question", "performance_gate_reply",
                      "primary_completion_request", "completion_user_authorization"}

    def private_payload(value):
        if isinstance(value, dict):
            if private_fields.intersection(value):
                return True
            for key, item in value.items():
                if key in {"diff", "patch"} and isinstance(item, str) and (
                        "@@ " in item or "diff --git " in item or "--- a/" in item):
                    return True
                if private_payload(item):
                    return True
        elif isinstance(value, list):
            return any(private_payload(item) for item in value)
        return False
    bad = []
    for name in filter(None, tracked):
        path = PurePosixPath(name)
        if path.suffix.lower() in forbidden_extensions or path.parts[0].lower() in forbidden_roots:
            bad.append(name)
        elif path.suffix.lower() == ".json":
            if private_payload(json.loads(Path(name).read_text(encoding="utf-8-sig"))):
                bad.append(name)
    if bad:
        for name in bad:
            print("Private development or manuscript asset excluded from this repository:", name)
        return 1
    print("Public scope checked: no private research tree, planning payloads, or manuscript assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
