from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

import train_recallaware_ablation_v9 as recall_v9


runner = recall_v9.runner
base = runner.base

SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
BASE_ARTIFACT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_shared_v9"
    / "knapsack_neur2ro_joint_shared_v9_20260830"
    / "wider48"
)
LEGACY_ROOT = EXPERIMENT_ROOT / "data" / "training_consistent"
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_hybrid_v10"
    / "knapsack_joint_hybrid_recallaware_v10_20260830"
)
SIZES = [20, 30, 40, 50, 60, 70, 80]
CATEGORIES = [
    "almost_strongly_correlated",
    "strongly_correlated",
    "uncorrelated",
    "weakly_correlated",
]

# V9 showed that top1_coefficient=0.35 often selected effectively the same checkpoint
# as pairwise ranking. V10 freezes a stronger adversarial-selection signal before any
# V10 outcome is observed; the offline gate still caps MSE regression.
runner.ABLATIONS["recall_listwise"] = {
    "regression": "mse",
    "rank_coefficient": 0.25,
    "top1_coefficient": 0.75,
    "tail_weight": 1.0,
    "underprediction_coefficient": 0.0,
    "ranking_loss_normalization": "detached_batchwise_match_to_regression",
    "top1_loss": "exact_adversary_cross_entropy",
}
runner.ABLATIONS["recall_listwise_tail"] = {
    "regression": "mse",
    "rank_coefficient": 0.25,
    "top1_coefficient": 0.75,
    "tail_weight": 2.0,
    "underprediction_coefficient": 0.25,
    "ranking_loss_normalization": "detached_batchwise_match_to_regression",
    "top1_loss": "exact_adversary_cross_entropy",
}


class IdentityScaler:
    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def deterministic_legacy_files(files_per_category_size: int, seed: int) -> list[Path]:
    selected: list[Path] = []
    for size in SIZES:
        for category in CATEGORIES:
            root = LEGACY_ROOT / category / f"size_{size}"
            candidates = sorted(root.rglob("*.csv"))
            if len(candidates) < files_per_category_size:
                raise FileNotFoundError(
                    f"Need {files_per_category_size} legacy files under {root}; found {len(candidates)}"
                )
            scored = sorted(
                candidates,
                key=lambda path: hashlib.sha256(
                    f"{seed}|{path.relative_to(LEGACY_ROOT).as_posix()}".encode("utf-8")
                ).hexdigest(),
            )
            selected.extend(scored[:files_per_category_size])
    return selected


def file_manifest(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        records.append(
            {
                "path": str(path.resolve()),
                "relative_path": path.relative_to(LEGACY_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": runner.sha256(path),
            }
        )
    return records


def merge_canonical_data(samples_per_group: int) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    merged_x: list[np.ndarray] = []
    merged_xi: list[np.ndarray] = []
    merged_targets: list[np.ndarray] = []
    merged_groups: list[str] = []
    train_indices: list[int] = []
    val_indices: list[int] = []
    by_size: dict[int, dict[str, Any]] = {}

    for size in SIZES:
        data = runner.load_size_data(
            size,
            BASE_ARTIFACT_ROOT / f"size_{size}",
            max_groups_per_split=None,
            samples_per_group=samples_per_group,
        )
        by_size[size] = data
        offset = len(merged_x)
        merged_x.extend(data["x_samples"])
        merged_xi.extend(data["xi_samples"])
        merged_targets.extend(np.asarray(data["targets_scaled"], dtype=np.float32))
        merged_groups.extend(
            [f"canonical|size_{size}|{name}" for name in data["decision_groups"]]
        )
        train_indices.extend(offset + int(index) for index in data["train_indices"])
        val_indices.extend(offset + int(index) for index in data["val_indices"])

    return (
        {
            "x_samples": merged_x,
            "xi_samples": merged_xi,
            "targets_scaled": np.asarray(merged_targets, dtype=np.float32).reshape(-1, 1),
            "decision_groups": merged_groups,
            "train_indices": train_indices,
            "val_indices": val_indices,
        },
        by_size,
    )


def append_legacy_support(
    merged: dict[str, Any],
    by_size: dict[int, dict[str, Any]],
    selected_files: list[Path],
    seed: int,
) -> dict[str, Any]:
    model_config = copy.deepcopy(by_size[80]["config"])
    base.config.clear()
    base.config.update(model_config)
    (
        x_samples,
        xi_samples,
        targets,
        sample_sizes,
        instance_groups,
        dropped_rows,
        total_rows,
        rows_per_size,
    ) = base.load_multisize_samples(
        [str(path) for path in selected_files],
        max_samples_per_size=None,
        seed=seed,
        logger=None,
        log_every_n_files=4,
        csv_chunk_rows=2000,
    )
    if dropped_rows:
        raise RuntimeError(f"Hybrid legacy loader dropped {dropped_rows}/{total_rows} rows")
    if sorted(set(int(value) for value in sample_sizes)) != SIZES:
        raise RuntimeError(f"Hybrid legacy data do not cover all sizes: {sorted(set(sample_sizes))}")

    x_scaler = joblib.load(BASE_ARTIFACT_ROOT / "size_20" / "x_set_scaler.pkl")
    xi_scaler = joblib.load(BASE_ARTIFACT_ROOT / "size_20" / "xi_set_scaler.pkl")
    binary_columns = [
        index
        for index, feature in enumerate(base.X_INPUT_FEATURE_ORDER)
        if feature in base.BINARY_X_FEATURES
    ]
    base.scale_samples_in_place(x_samples, x_scaler, preserve_cols=binary_columns)
    base.scale_samples_in_place(xi_samples, xi_scaler)
    targets_scaled = np.empty_like(targets, dtype=np.float32)
    sample_sizes_array = np.asarray(sample_sizes, dtype=np.int64)
    for size in SIZES:
        index = np.where(sample_sizes_array == size)[0]
        scaler = by_size[size]["output_scaler"]
        targets_scaled[index] = scaler.transform(targets[index]).astype(np.float32)

    decision_groups = [
        runner.decision_group_id(f"legacy|{instance_group}", x_sample)
        for instance_group, x_sample in zip(instance_groups, x_samples)
    ]
    offset = len(merged["x_samples"])
    merged["x_samples"].extend(x_samples)
    merged["xi_samples"].extend(xi_samples)
    merged["targets_scaled"] = np.vstack([merged["targets_scaled"], targets_scaled])
    merged["decision_groups"].extend(decision_groups)
    merged["train_indices"].extend(range(offset, offset + len(x_samples)))

    return {
        "rows_seen": int(total_rows),
        "loaded_rows": len(x_samples),
        "dropped_rows": int(dropped_rows),
        "rows_per_size": {str(key): int(value) for key, value in rows_per_size.items()},
        "instance_groups": len(set(instance_groups)),
        "decision_groups": len(set(decision_groups)),
        "files": len(selected_files),
    }


def group_stats(merged: dict[str, Any]) -> dict[str, Any]:
    train_names = [merged["decision_groups"][index] for index in merged["train_indices"]]
    val_names = [merged["decision_groups"][index] for index in merged["val_indices"]]
    overlap = set(train_names).intersection(val_names)
    if overlap:
        raise RuntimeError(f"Hybrid train/validation decision-group leakage: {sorted(overlap)[:3]}")
    train_counts = Counter(train_names)
    val_counts = Counter(val_names)
    return {
        "train_samples": len(train_names),
        "validation_samples": len(val_names),
        "train_decision_groups": len(train_counts),
        "validation_decision_groups": len(val_counts),
        "train_validation_group_overlap": 0,
        "train_group_size_min": min(train_counts.values()),
        "train_group_size_max": max(train_counts.values()),
        "validation_group_size_min": min(val_counts.values()),
        "validation_group_size_max": max(val_counts.values()),
    }


def materialize_shared_artifacts(
    output_root: Path,
    ablation: str,
    trained: torch.nn.Module,
    best_model: torch.nn.Module,
    train_losses: list[float],
    val_losses: list[float],
    joint_metrics: dict[str, Any],
    by_size: dict[int, dict[str, Any]],
    manifest_path: Path,
    device: torch.device,
) -> None:
    for size in SIZES:
        artifact_dir = output_root / f"size_{size}" / ablation
        artifact_dir.mkdir(parents=True, exist_ok=True)
        runner.copy_scalers(BASE_ARTIFACT_ROOT / f"size_{size}", artifact_dir)
        config = copy.deepcopy(by_size[size]["config"])
        config["device"] = device
        config["artifact_dir"] = str(artifact_dir)
        config["experiment_group"] = "deepset_joint_hybrid_v10"
        config["run_tag"] = output_root.name
        config["split_strategy"] = "group"
        config["nn_params"]["max_items"] = size
        config["joint_shared_training"] = {
            "enabled": True,
            "sizes": SIZES,
            "one_checkpoint_for_all_sizes": True,
            "hybrid_support": True,
        }
        config["hybrid_training"] = {
            "canonical_data_root": config["data_root"],
            "legacy_manifest": str(manifest_path),
            "legacy_role": "training-only optimized/boundary hard-support groups",
            "validation_role": "canonical V9 instance-group holdout only",
            "neur2ro_outputs_used": False,
        }
        config["ranktail_ablation"] = {
            "name": ablation,
            "loss_configuration": runner.ABLATIONS[ablation],
            "tail_quantile": joint_metrics["tail_quantile"],
            "rank_temperature": joint_metrics["rank_temperature"],
            "decision_group_definition": "instance fingerprint + exact first-stage feature hash",
            "warm_start_checkpoint": str(BASE_ARTIFACT_ROOT / "size_80" / "best_model.pth"),
        }
        metrics = {
            "schema_version": 1,
            "instance_size": size,
            "ablation": ablation,
            "shared_joint_validation": joint_metrics,
            "hard_negative_data_used": True,
            "same_shared_weights_all_sizes": True,
        }
        base.save_artifacts(
            model=trained,
            best_model=best_model,
            train_losses=train_losses,
            val_losses=val_losses,
            metrics_dict=metrics,
            config_dict=config,
            exp_dir=str(artifact_dir),
            max_items=size,
            logger=None,
        )
        write_json(
            artifact_dir / "architecture_selection_summary.json",
            {
                "selected_architecture": "frozen_wider48",
                "requires_new_milp_hardcode": False,
                "architecture_changed": False,
                "same_shared_weights_all_sizes": True,
                "base_checkpoint_sha256": runner.sha256(
                    BASE_ARTIFACT_ROOT / "size_80" / "best_model.pth"
                ),
            },
        )
        write_json(
            artifact_dir / "status.json",
            {"status": "completed", "finished_utc": utc_now()},
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="V10 joint all-size hybrid adversarial-ranking trainer")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ablations", default="recall_listwise,recall_listwise_tail")
    parser.add_argument("--legacy-files-per-category-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--samples-per-group", type=int, default=50)
    parser.add_argument("--tail-quantile", type=float, default=0.8)
    parser.add_argument("--rank-temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    ablations = [value.strip() for value in args.ablations.split(",") if value.strip()]
    unknown = sorted(set(ablations).difference(runner.ABLATIONS))
    if unknown:
        raise ValueError(f"Unknown V10 ablations: {unknown}")
    if args.samples_per_group != 50:
        raise ValueError("V10 requires all 50 scenarios per decision group")

    selected_files = deterministic_legacy_files(args.legacy_files_per_category_size, args.seed)
    manifest_path = output_root / "legacy_support_manifest.json"
    manifest = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "selection_seed": args.seed,
        "files_per_category_size": args.legacy_files_per_category_size,
        "sizes": SIZES,
        "categories": CATEGORIES,
        "file_count": len(selected_files),
        "files": file_manifest(selected_files),
        "policy": "training-only; no paper benchmark or Neur2RO output used",
    }
    if manifest_path.exists() and args.resume:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("files") != manifest["files"]:
            raise ValueError("Existing V10 legacy manifest differs from deterministic selection")
    else:
        write_json(manifest_path, manifest)

    print("[DATA] loading canonical V9 grouped data", flush=True)
    merged, by_size = merge_canonical_data(args.samples_per_group)
    print(f"[DATA] loading {len(selected_files)} deterministic legacy support files", flush=True)
    legacy_preflight = append_legacy_support(merged, by_size, selected_files, args.seed)
    split_preflight = group_stats(merged)
    preflight = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "legacy": legacy_preflight,
        "combined": split_preflight,
        "canonical_by_size": {
            str(size): by_size[size]["preflight"] for size in SIZES
        },
    }
    write_json(output_root / "preflight.json", preflight)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = args.seed
    runner.set_seed(seed)
    train_loader, train_sampler, val_loader, _, _ = runner.build_loaders(
        merged, args.batch_size, args.samples_per_group, seed
    )
    identity_scaler = IdentityScaler()
    model_config = by_size[80]["config"]
    baseline_path = output_root / "baseline_joint_metrics.json"
    if not baseline_path.exists():
        baseline_model = runner.build_model(
            model_config, BASE_ARTIFACT_ROOT / "size_80" / "best_model.pth"
        )
        baseline = runner.evaluate_model(
            baseline_model.to(device),
            val_loader,
            device,
            identity_scaler,
            {"rank_coefficient": 0.0, "top1_coefficient": 0.0, "tail_weight": 1.0},
            args.tail_quantile,
            args.rank_temperature,
        )
        write_json(baseline_path, baseline)
        del baseline_model

    records = []
    for ablation_index, ablation in enumerate(ablations):
        status_path = output_root / "shared" / ablation / "status.json"
        if status_path.exists() and args.resume:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") == "completed":
                print(f"[SKIP] completed shared ablation={ablation}", flush=True)
                records.append(status)
                continue
        status_path.parent.mkdir(parents=True, exist_ok=True)
        runner.set_seed(seed + 1000 * (ablation_index + 1))
        started = time.perf_counter()
        print(f"[TRAIN] shared hybrid ablation={ablation}", flush=True)
        model = runner.build_model(
            model_config, BASE_ARTIFACT_ROOT / "size_80" / "best_model.pth"
        )
        trained, best_model, train_losses, val_losses, best_metrics = runner.train_ablation(
            model,
            train_loader,
            train_sampler,
            val_loader,
            identity_scaler,
            device,
            runner.ABLATIONS[ablation],
            args.epochs,
            args.patience,
            args.learning_rate,
            float(model_config["training_params"].get("weight_decay", 5e-5)),
            args.tail_quantile,
            args.rank_temperature,
            status_path.parent / "training.log",
        )
        final_metrics = runner.evaluate_model(
            best_model.to(device),
            val_loader,
            device,
            identity_scaler,
            runner.ABLATIONS[ablation],
            args.tail_quantile,
            args.rank_temperature,
        )
        joint_metrics = {
            **final_metrics,
            "best_validation_during_training": best_metrics,
            "tail_quantile": args.tail_quantile,
            "rank_temperature": args.rank_temperature,
            "epochs_completed": len(train_losses),
            "runtime_sec": time.perf_counter() - started,
        }
        materialize_shared_artifacts(
            output_root,
            ablation,
            trained,
            best_model,
            train_losses,
            val_losses,
            joint_metrics,
            by_size,
            manifest_path,
            device,
        )
        status = {
            "status": "completed",
            "ablation": ablation,
            "finished_utc": utc_now(),
            "epochs_completed": len(train_losses),
            "runtime_sec": joint_metrics["runtime_sec"],
            "validation": final_metrics,
        }
        write_json(status_path, status)
        records.append(status)
        del model, trained, best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(
        output_root / "summary.json",
        {
            "schema_version": 1,
            "created_utc": utc_now(),
            "status": "completed",
            "records": records,
            "preflight": preflight,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
