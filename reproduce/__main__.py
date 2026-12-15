"""Inspect and export the current paper companion without starting experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .catalog import ROOT, load_manifest
from .bundle import export
from .verify import asset_groups, availability, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="show current studies and their native entrypoints")
    check = subparsers.add_parser("verify", help="verify source bindings and report asset availability")
    check.add_argument("--assets", action="store_true", help="also require/hash included inputs, models and compact evidence")
    check.add_argument("--full-evidence", action="store_true", help="also require/hash optional large audit traces (implies --assets)")
    bundle = subparsers.add_parser("export", help="create a fresh source/input/model/compact-evidence directory")
    bundle.add_argument("--output", required=True, type=Path, help="fresh directory inside the repository")
    report = subparsers.add_parser("report-incumbents", help="derive value/time reports for saved terminal incumbents")
    report.add_argument("--check", action="store_true", help="check the derived report without writing files")
    report.add_argument("--proofs", type=Path, help="bound full-domain evaluation proofs for retained incumbents")
    report.add_argument("--output", type=Path, help="directory for the derived report")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest()
        if args.command == "report-incumbents":
            from .incumbents import main as report_main
            forwarded = ["--check"] if args.check else []
            for option in ("proofs", "output"):
                value = getattr(args, option)
                if value is not None:
                    forwarded.extend(("--" + option, str(value)))
            return report_main(forwarded)
        if args.command == "list":
            for study in manifest["studies"]:
                print(f"{study['id']}: {study['description']}")
                print(f"  entrypoint: {study['entrypoint']}")
                print(f"  protocol: {study['protocol']['path']}")
            return 0
        if args.command == "export":
            destination, count = export(ROOT, manifest, args.output)
            print(f"Exported {count} files to {destination}")
            print("Includes registered inputs, models and compact evidence; large audit traces and installed runtimes remain external.")
            return 0
        result = verify(ROOT, manifest, assets=args.assets, full_evidence=args.full_evidence)
        for label, paths in (("MISSING", result.missing), ("CHANGED", result.changed), ("UNREADABLE", result.unreadable)):
            for path in paths:
                print(f"{label}: {ascii(path)}")
        scope = "sources and full evidence" if args.full_evidence else "sources and included assets" if args.assets else "source bindings"
        print(f"Checked {result.checked} {scope}; {len(result.missing)} missing, {len(result.changed)} changed, {len(result.unreadable)} unreadable.")
        included, optional = asset_groups(manifest)
        for label, records in (("Included inputs/models/compact evidence", included), ("Optional large audit traces", optional)):
            state = availability(ROOT, records)
            print(f"{label}: {state['present']} present, {state['missing']} missing, {state['unreadable']} unreadable.")
        if not args.assets and not args.full_evidence:
            print("Asset contents were not hash-verified; use verify --assets before reproducing results.")
        if not args.full_evidence:
            print("Large audit traces were not hash-verified; use --full-evidence for the complete registered evidence set.")
        print("Installed runtimes/licenses and the separate KS training download require additional setup; see training/README.md.")
        return 0 if result.ok else 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
