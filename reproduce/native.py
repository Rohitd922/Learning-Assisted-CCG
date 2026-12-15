"""Prepare, validate, and explicitly run a fresh public single-case protocol.

Preparation and validation use the standard library and do not import a solver.
The run command starts numerical work only after checking the recorded bindings.
This protocol is distinct from the historical campaign protocols.
Executable hashes do not certify installed packages, the Julia/Python bridge,
or a solver license; those must be configured before a numerical launch.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "public_native_reproduction_v1"
STAGE = "public_reproduction"
KS_ENTRY = "experiment_knapsack/scripts/cnas_ks_budget_tuning_20261209_v1/entry.jl"
CB_ENTRY = "experiment_capital_budgeting/scripts/49_run_runtime_instance_20261205_v5.py"
KS_MODEL = ("experiment_knapsack/artifacts/second_stage_deepset/"
            "deepset_v15p1_solver_ready/knapsack_v15p1_scaleaware_rank_20260901")
CB_MODEL = "experiment_capital_budgeting/artifacts/deepset/capital_v18_scaleaware_rank_20260918"
SETTINGS = {
    "ks": {"online_seconds": 600, "lower_target": 5, "block_cap": 16,
           "outer_search_round_limit": 5, "total_master_budget": 8,
           "inner_master_budget": 3, "routine_admission_limit": 1, "budget_arm": "B"},
    "cb": {"online_seconds": 600, "lower_target": 8, "block_cap": 16,
           "outer_search_round_limit": None},
}
KS_CORE = "experiment_knapsack/src/cnas_ks_budget_tuning_20261209_v1/"
KS_NATIVE_FILES = ("clock.jl", "controller.jl", "master_budget.jl", "native_bridge.py",
                   "neural_worker.py", "original_adapter.jl", "original_neural.jl",
                   "outer.jl", "persistent_master.jl", "policy.jl", "pricing.jl")
KS_EXTRA_SOURCES = (
    "experiments/cnas_repaired_20261205_v3/timing.py",
    "experiment_knapsack/src/persistent_active_exact_master_aro_v22.jl",
    "experiment_knapsack/src/ro_functions.jl",
    "experiment_knapsack/src/selective_exact_pricing_aro_v22.jl",
    "experiment_knapsack/scripts/aro/gap_reduction_v5/adversarial_ap_lp_ascent_deepset_gapred.jl",
    "experiment_knapsack/scripts/aro/gap_reduction_v5/candidate_portfolio_oracle.jl",
    "experiment_knapsack/scripts/aro/gap_reduction_v5/lp_ascent_restart_selection.jl",
    "experiment_knapsack/scripts/aro/gap_reduction_fixedx_batchrestart_v7/adversarial_ap_lp_ascent_deepset_fixedx_batchrestart.jl",
    "experiment_knapsack/scripts/aro/gap_reduction_fixedx_fast_v6/fixed_x_deepset_backend.py",
    "experiment_knapsack/scripts/aro/gap_reduction_fixedx_batchrestart_v7/batch_restart_backend.py",
    "experiment_knapsack/scripts/second_stage_deepset/py_training_deepset_all_sizes.py",
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def member(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("Expected a relative POSIX path")
    path = PurePosixPath(relative)
    if (path.is_absolute() or PureWindowsPath(relative).drive or ".." in path.parts
            or any(part.lower() == ".git" for part in path.parts)):
        raise ValueError("Path escapes the checkout")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Path escapes the checkout")
    return result


def relative(root, path):
    result = Path(path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Source, model, input, and output paths must be inside the checkout")
    return result.relative_to(root.resolve()).as_posix()


def source_files(root, application=None):
    """Explicit Julia/dynamic seeds plus static local Python import closure.

    No campaign directories or historical source tables are traversed. Numeric
    imports are parsed as syntax, never executed while constructing this map.
    """
    applications = (application,) if application else ("ks", "cb")
    files = {"reproduce/native.py", "Project.toml", "Manifest.toml"}
    for app in applications:
        if app == "ks":
            files.update({KS_ENTRY, *KS_EXTRA_SOURCES, *(KS_CORE + name for name in KS_NATIVE_FILES)})
        elif app == "cb":
            files.add(CB_ENTRY)
        else:
            raise ValueError("Unknown native application")
    bases = (root, root / "experiment_capital_budgeting/src", root / "experiment_knapsack/src")

    def find_module(name, current):
        parts = name.split(".")
        for base in (*bases, current.parent):
            stem = base.joinpath(*parts)
            for path in (stem.with_suffix(".py"), stem / "__init__.py"):
                if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                    return path.relative_to(root).as_posix()
        return None

    inspected = set()
    while True:
        pending = sorted(path for path in files if path.endswith(".py") and path not in inspected)
        if not pending:
            break
        for name in pending:
            inspected.add(name)
            path = member(root, name)
            for parent in path.parents:
                if parent == root or not parent.is_relative_to(root):
                    break
                initializer = parent / "__init__.py"
                if initializer.is_file():
                    files.add(initializer.relative_to(root).as_posix())
            if name == "reproduce/native.py":
                continue  # Packaging helper imports both applications conditionally.
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            local = name
            for prefix in ("experiment_capital_budgeting/src/", "experiment_knapsack/src/"):
                if local.startswith(prefix):
                    local = local[len(prefix):]
            module = local[:-3].replace("/", ".")
            package = module.rsplit(".", 1)[0]
            for node in ast.walk(tree):
                imports = []
                if isinstance(node, ast.Import):
                    imports = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ""
                    if node.level:
                        parent = package.split(".")[:len(package.split(".")) - node.level + 1]
                        base = ".".join([*parent, *([base] if base else [])])
                    imports = [base, *(base + "." + item.name for item in node.names)]
                    if (base.startswith(("experiments.", "capital_budgeting.", "reproduce."))
                            and find_module(base, path) is None
                            and not any(base_dir.joinpath(*base.split(".")).is_dir() for base_dir in bases)):
                        raise ValueError("Missing local Python dependency: " + base)
                for imported in imports:
                    found = find_module(imported, path)
                    if found:
                        files.add(found)
    for name in files:
        if not member(root, name).is_file():
            raise ValueError("Native source dependency is missing: " + name)
    return sorted(files)


def model_files(root, application):
    prefix = KS_MODEL if application == "ks" else CB_MODEL
    if application == "cb":
        return [prefix + "/" + name for name in ("architecture.json", "scalers.json", "best_model_state.pt")]
    catalog = json.loads((root / "reproduce/manifest.json").read_text(encoding="utf-8"))
    files = sorted(path for path, record in catalog["files"].items()
                   if path.startswith(prefix + "/") and "model" in record["roles"])
    if not files:
        raise ValueError("No registered knapsack model assets")
    return files


def validate_protocol(protocol, application=None, root=ROOT):
    application = application or protocol.get("application")
    if application not in SETTINGS or protocol.get("schema_version") != SCHEMA or protocol.get("stage") != STAGE:
        raise ValueError("A fresh public native protocol is required")
    if protocol.get("application") != application or protocol.get("settings") != SETTINGS[application]:
        raise ValueError("Public method settings differ from the reported method")
    if protocol.get("historical_campaign_replay") is not False:
        raise ValueError("Fresh protocols must not claim historical campaign replay")
    sources = protocol.get("source_sha256")
    if not isinstance(sources, dict) or set(sources) != set(source_files(root, application)):
        raise ValueError("Current public source bindings are incomplete or stale")
    for name, expected in sources.items():
        if sha(member(root, name)) != expected:
            raise ValueError("Public source changed: " + name)
    input_path = protocol.get("input_path")
    if protocol.get("input_sha256") != {input_path: sha(member(root, input_path))}:
        raise ValueError("Input binding changed")
    models = protocol.get("model_sha256")
    if not isinstance(models, dict) or set(models) != set(model_files(root, application)):
        raise ValueError("Public model bindings are incomplete")
    for name, expected in models.items():
        if sha(member(root, name)) != expected:
            raise ValueError("Public model changed: " + name)
    for runtime in ("python", "julia") if application == "ks" else ("python",):
        path, expected = protocol.get(runtime + "_path"), protocol.get(runtime + "_sha256")
        if not isinstance(path, str) or not Path(path).is_absolute() or sha(path) != expected:
            raise ValueError("Runtime executable changed: " + runtime)
    if protocol.get("model_root") != (KS_MODEL if application == "ks" else CB_MODEL):
        raise ValueError("Public model root differs")
    if application == "ks":
        from experiments.cnas_ks_budget_tuning_20261209_v1.policy import policy_record, budget_policy_record
        if protocol.get("accuracy_policy") != policy_record() or protocol.get("budget_policy") != budget_policy_record("B"):
            raise ValueError("Original numerical KS accuracy/B budget policy differs")
    output = member(root, protocol["output_path"])
    runs = (root / "runs").resolve()
    if not runs.is_relative_to(root.resolve()) or output == runs or not output.is_relative_to(runs):
        raise ValueError("Fresh native output must be below runs/")
    return dict(SETTINGS[application])


def prepare(application, input_path, protocol_path, output_path, python_path, julia_path=None, root=ROOT):
    root = root.resolve()
    input_name = relative(root, input_path)
    protocol_name, output_name = relative(root, protocol_path), relative(root, output_path)
    protocol_file, output = member(root, protocol_name), member(root, output_name)
    if protocol_file.exists() or output.exists() or protocol_file.is_relative_to(output):
        raise ValueError("Choose fresh, separate protocol and native output paths")
    if not protocol_file.is_relative_to((root / "runs").resolve()):
        raise ValueError("Prepare fresh protocols below runs/")
    if application == "ks":
        raw = json.loads(member(root, input_name).read_text(encoding="utf-8-sig"))
        data = raw["data"]
        size = int(data.get("n", len(data.get("profits", data.get("p", [])))))
        if size not in range(20, 81, 10):
            # Materialized capsules retain their native item count explicitly.
            size = len(data.get("p_bar", data.get("v", [])))
        if size not in range(20, 81, 10):
            raise ValueError("Cannot determine a supported KS model size from this input capsule")
        identity = raw["instance_id"]
        if not julia_path:
            raise ValueError("Knapsack requires the configured Julia executable")
    else:
        header = member(root, input_name).read_text(encoding="utf-8-sig").splitlines()[0].split()
        size, identity = int(header[1]), "n" + str(int(header[1])) + "_seed" + str(int(header[0]))
        if size not in range(10, 51, 10):
            raise ValueError("Unsupported capital-budgeting project count")
    protocol = {"schema_version": SCHEMA, "stage": STAGE, "application": application,
                "historical_campaign_replay": False, "settings": dict(SETTINGS[application]),
                "input_path": input_name, "input_sha256": {input_name: sha(member(root, input_name))},
                "model_root": KS_MODEL if application == "ks" else CB_MODEL,
                "model_sha256": {name: sha(member(root, name)) for name in model_files(root, application)},
                "source_sha256": {name: sha(member(root, name)) for name in source_files(root, application)},
                "output_path": output_name, "protocol_path": protocol_name,
                "instance_id": identity, "size": size, "recorded_prepare_platform": platform.platform(),
                "python_path": str(Path(python_path).resolve()), "python_sha256": sha(python_path)}
    if application == "ks":
        from experiments.cnas_ks_budget_tuning_20261209_v1.policy import policy_record, budget_policy_record
        protocol.update(julia_path=str(Path(julia_path).resolve()), julia_sha256=sha(julia_path),
                        accuracy_policy=policy_record(), budget_policy=budget_policy_record("B"))
    validate_protocol(protocol, application, root)
    protocol_file.parent.mkdir(parents=True, exist_ok=True)
    with protocol_file.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    return protocol


def command(protocol, protocol_path, root=ROOT):
    app = protocol["application"]
    validate_protocol(protocol, app, root)
    if Path(protocol_path).resolve() != member(root, protocol["protocol_path"]):
        raise ValueError("Protocol file location differs from its public binding")
    output = member(root, protocol["output_path"])
    if output.exists() or (app == "cb" and output.with_name(output.name + ".started.json").exists()):
        raise ValueError("Native output already exists; preserve it and prepare a separate run")
    if app == "ks":
        return [protocol["julia_path"], "--startup-file=no", "--project=" + str(root), str(root / KS_ENTRY),
                "--input", str(member(root, protocol["input_path"])), "--output", str(output),
                "--K", "16", "--lower-target", "5", "--stage", STAGE,
                "--protocol", str(protocol_path), "--protocol-sha256", sha(protocol_path),
                "--size", str(protocol["size"]), "--python", protocol["python_path"],
                "--model-root", str(root / KS_MODEL)]
    return [protocol["python_path"], "-B", str(root / CB_ENTRY),
            "--instance", str(member(root, protocol["input_path"])), "--artifact", str(root / CB_MODEL),
            "--capacity", "16", "--lower-target", "8", "--output", str(output),
            "--stage", STAGE, "--protocol", str(protocol_path)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare", help="Write a fresh, locally bound protocol; no numerical launch")
    create.add_argument("application", choices=("ks", "cb"))
    create.add_argument("--input", type=Path, required=True)
    create.add_argument("--protocol", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--python", type=Path, default=Path(sys.executable))
    create.add_argument("--julia", type=Path)
    for action in ("validate", "run"):
        item = sub.add_parser(action, help="Validate bindings" if action == "validate" else "Launch one fresh numerical case")
        item.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            value = prepare(args.application, args.input, args.protocol, args.output, args.python, args.julia)
            print(json.dumps({"status": "prepared", "protocol": relative(ROOT, args.protocol),
                              "application": value["application"], "numerical_launches": 0}))
            return 0
        path = args.protocol.resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        cmd = command(value, path)
        if args.action == "validate":
            print(json.dumps({"status": "validated", "command": cmd, "numerical_launches": 0}))
            return 0
        if os.name != "nt":
            raise ValueError("The retained native clock/process contracts require Windows")
        return subprocess.run(cmd, cwd=ROOT, check=False).returncode
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
