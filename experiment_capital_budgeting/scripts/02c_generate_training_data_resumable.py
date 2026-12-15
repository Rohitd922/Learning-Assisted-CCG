from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = ROOT / "scripts" / "02_generate_training_data.py"
spec = importlib.util.spec_from_file_location("cb_exact_data_generator", GENERATOR_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load generator: {GENERATOR_PATH}")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def contract(args: argparse.Namespace, sizes: list[int]) -> dict:
    return {
        "schema_version": 2,
        "tag": args.tag,
        "generator": "paper-consistent independent synthetic instances",
        "evaluation_seed_overlap": False,
        "sizes": sizes,
        "seed": args.seed,
        "instances_per_size": args.instances,
        "total_synthetic_instances": args.instances * len(sizes),
        "first_stage_samples_per_instance": args.x_per_instance,
        "uncertainty_samples_per_first_stage": args.xi_per_x,
        "uncertainty_set": {
            "type": "box",
            "dimension": 4,
            "lower": -1.0,
            "upper": 1.0,
        },
        "prediction_target": "negative_total_revenue",
        "scenario_sampling": "shared_pool_per_instance_with_box_corners",
        "first_stage_sampling": "robustly_feasible",
        "feasibility_target": "first_stage_uncertain_cost",
        "exact_binary_recourse_required": True,
    }


def validate_existing(run_dir: Path, manifest: dict) -> bool:
    for summary in manifest.get("files", []):
        path = run_dir / summary["file"]
        if not path.is_file() or generator.digest(path) != summary["sha256"]:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable exact capital-budgeting data generation.")
    parser.add_argument("--sizes", default="10,20,30,40,50")
    parser.add_argument("--instances", type=int, default=100)
    parser.add_argument("--x-per-instance", type=int, default=10)
    parser.add_argument("--xi-per-x", type=int, default=50)
    parser.add_argument("--seed", type=int, default=73001)
    parser.add_argument("--recourse-time-limit", type=float, default=60.0)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "training")
    parser.add_argument("--resume-latest", action="store_true")
    args = parser.parse_args()
    if min(args.instances, args.x_per_instance, args.xi_per_x) <= 0:
        raise ValueError("Sampling counts must be positive")
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    expected = contract(args, sizes)

    candidates = sorted(
        args.output_root.glob(f"run_*_tag_{args.tag}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    run_dir = None
    manifest = None
    if args.resume_latest:
        for candidate in candidates:
            manifest_path = candidate / "manifest.json"
            if not manifest_path.is_file():
                continue
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(payload.get(key) == value for key, value in expected.items()):
                run_dir, manifest = candidate, payload
                break
    if run_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = args.output_root / f"run_{timestamp}_tag_{args.tag}"
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            **expected,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "files": [],
        }
        write_manifest(run_dir / "manifest.json", manifest)
    elif manifest.get("status") == "completed" and validate_existing(run_dir, manifest):
        print(f"[OK] Reusing complete verified training-data run: {run_dir}")
        return 0

    summaries = {int(item["size"]): item for item in manifest.get("files", [])}
    for size in sizes:
        existing = summaries.get(size)
        output = run_dir / f"size_{size}.npz"
        if existing and output.is_file() and generator.digest(output) == existing["sha256"]:
            print(f"[SKIP] verified size={size}: {output}")
            continue
        summary = generator.generate_size(
            size,
            args.instances,
            args.x_per_instance,
            args.xi_per_x,
            args.seed,
            output,
            args.recourse_time_limit,
        )
        summaries[size] = summary
        manifest["files"] = [summaries[key] for key in sorted(summaries)]
        manifest["status"] = "running"
        manifest["last_checkpoint_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(run_dir / "manifest.json", manifest)
        print(f"[OK] checkpointed size={size} samples={summary['sample_count']}")

    manifest["files"] = [summaries[size] for size in sizes]
    manifest["status"] = "completed"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_manifest(run_dir / "manifest.json", manifest)
    print(f"[OK] Complete indexed training-data run: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
