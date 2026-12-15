from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parents[1]
BASE_TRAINER_PATH = SCRIPT_DIR / "py_training_deepset_all_sizes.py"
DEFAULT_DATA_ROOT = EXPERIMENT_ROOT / "data" / "training_neur2ro_joint_v9_20260830"
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_shared_v9"
    / "knapsack_neur2ro_joint_shared_v9_20260830"
)

ARCHITECTURES = {
    "neur2ro_tiny": {
        "phi_x_dims": [32, 16],
        "rho_x_dims": [64, 8],
        "phi_xi_dims": [32, 16],
        "rho_xi_dims": [64, 8],
        "value_dims": [8],
    },
    "wider48": {
        "phi_x_dims": [48, 24],
        "rho_x_dims": [64, 16],
        "phi_xi_dims": [48, 24],
        "rho_xi_dims": [64, 16],
        "value_dims": [16],
    },
}


def load_base_module() -> Any:
    spec = importlib.util.spec_from_file_location("knapsack_v9_base_trainer", BASE_TRAINER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import base trainer: {BASE_TRAINER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Keep scalers readable by the established downstream loaders.
    setattr(sys.modules["__main__"], "OnlineMinMaxScaler", module.OnlineMinMaxScaler)
    module.OnlineMinMaxScaler.__module__ = "__main__"
    return module


base = load_base_module()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def per_size_output_scalers(
    targets: np.ndarray,
    sample_sizes: list[int],
    train_indices: np.ndarray,
) -> dict[int, Any]:
    by_size: dict[int, list[int]] = {}
    for index in train_indices.tolist():
        by_size.setdefault(int(sample_sizes[index]), []).append(index)
    scalers: dict[int, Any] = {}
    for size, indices in sorted(by_size.items()):
        scaler = base.OnlineMinMaxScaler().fit([targets[np.asarray(indices, dtype=np.int64)]])
        scalers[size] = scaler
    return scalers


def scale_targets_by_size(
    targets: np.ndarray,
    sample_sizes: list[int],
    scalers: dict[int, Any],
) -> np.ndarray:
    scaled = np.empty_like(targets, dtype=np.float32)
    size_array = np.asarray(sample_sizes, dtype=np.int64)
    for size, scaler in scalers.items():
        indices = np.where(size_array == size)[0]
        scaled[indices] = scaler.transform(targets[indices])
    return scaled


def make_loader(
    x_samples: list[np.ndarray],
    xi_samples: list[np.ndarray],
    targets_scaled: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = base.DeepSetKnapsackDataset(x_samples, xi_samples, targets_scaled, indices)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=base.collate_deepset_batch,
        generator=generator,
        num_workers=0,
    )


def evaluate_by_size(
    model: torch.nn.Module,
    x_samples: list[np.ndarray],
    xi_samples: list[np.ndarray],
    targets_scaled: np.ndarray,
    sample_sizes: list[int],
    indices: np.ndarray,
    output_scalers: dict[int, Any],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    size_array = np.asarray(sample_sizes, dtype=np.int64)
    records: dict[str, Any] = {}
    for size in sorted(output_scalers):
        size_indices = indices[size_array[indices] == size]
        loader = make_loader(
            x_samples,
            xi_samples,
            targets_scaled,
            size_indices,
            batch_size,
            False,
            0,
        )
        records[str(size)] = base.evaluate_regression_metrics(
            model,
            loader,
            device,
            y_scaler=output_scalers[size],
        )
        records[str(size)]["samples"] = int(len(size_indices))
    return records


def artifact_config(
    args: argparse.Namespace,
    architecture: str,
    nn_params: dict[str, Any],
    size: int,
    device: torch.device,
    train_count: int,
    validation_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "seed": args.seed,
        "strict_determinism": True,
        "data_root": str(args.data_root.resolve()),
        "categories": None,
        "instance_sizes": [size],
        "instance_size": size,
        "split_ratio": {"train": 80, "val": 20},
        "split_strategy": "group",
        "target_column": "second_stage_obj",
        "aggregation": "sum",
        "nn_params": nn_params,
        "selected_architecture": {
            "name": architecture,
            "requires_new_milp_hardcode": architecture != "wider48",
        },
        "training_params": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "adamw",
            "weight_decay": args.weight_decay,
            "grad_clip_norm": 1.0,
            "loss": "mse",
        },
        "lr_reduce_factor": 0.5,
        "patience": 6,
        "min_lr": 1e-7,
        "early_stop_lr_threshold": 1e-7,
        "early_stop_monitor": "val",
        "early_stop_patience_epochs": args.patience,
        "early_stop_min_delta": 1e-8,
        "device": device,
        "export_onnx": True,
        "onnx_exporter": "legacy",
        "onnx_opset_version": 18,
        "onnx_dynamic_shapes": True,
        "onnx_verify": False,
        "onnx_verify_runtime": False,
        "onnx_export_device": "cpu",
        "experiment_group": "deepset_joint_shared_v9",
        "run_tag": args.output_root.name,
        "joint_shared_training": {
            "enabled": True,
            "sizes": args.sizes,
            "train_instances_are_disjoint_from_validation": True,
            "feature_scaler": "one common x-fitted minmax scaler for x and xi",
            "uncertainty_scaler_bounds": [0.0, 1.0],
            "label_scaler": "per-size train-only minmax, matching Neur2RO",
            "gamma_feature_retained": True,
            "train_samples_all_sizes": train_count,
            "validation_samples_all_sizes": validation_count,
        },
    }


def train_architecture(
    args: argparse.Namespace,
    architecture: str,
    x_samples: list[np.ndarray],
    xi_samples: list[np.ndarray],
    targets_scaled: np.ndarray,
    sample_sizes: list[int],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    input_scaler: Any,
    output_scalers: dict[int, Any],
    device: torch.device,
) -> dict[str, Any]:
    variant_root = args.output_root / architecture
    completion = variant_root / "run_summary.json"
    if completion.is_file() and args.resume:
        print(f"[SKIP] completed architecture={architecture} root={variant_root}", flush=True)
        return json.loads(completion.read_text(encoding="utf-8"))
    variant_root.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed + (0 if architecture == "neur2ro_tiny" else 10000))

    train_loader = make_loader(
        x_samples,
        xi_samples,
        targets_scaled,
        train_indices,
        args.batch_size,
        True,
        args.seed,
    )
    validation_loader = make_loader(
        x_samples,
        xi_samples,
        targets_scaled,
        validation_indices,
        args.batch_size,
        False,
        0,
    )
    dims = copy.deepcopy(ARCHITECTURES[architecture])
    dims["x_in_dim"] = int(x_samples[0].shape[1])
    dims["xi_in_dim"] = int(xi_samples[0].shape[1])
    dims["max_items"] = int(max(sample_sizes))
    run_cfg = artifact_config(
        args,
        architecture,
        dims,
        max(sample_sizes),
        device,
        len(train_indices),
        len(validation_indices),
    )
    model = base.build_deepset_model(
        x_in_dim=dims["x_in_dim"],
        xi_in_dim=dims["xi_in_dim"],
        nn_params=dims,
        aggregation="sum",
    )
    recovery_path = variant_root / "shared_training_checkpoint.pth"
    checkpoint_contract = {
        "schema_version": 1,
        "architecture": architecture,
        "dims": dims,
        "data_root": str(Path(args.data_root).resolve()),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "train_indices_sha256": hashlib.sha256(
            np.ascontiguousarray(train_indices, dtype=np.int64).tobytes()
        ).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(
            np.ascontiguousarray(validation_indices, dtype=np.int64).tobytes()
        ).hexdigest(),
    }
    if recovery_path.is_file() and args.resume:
        try:
            recovery = torch.load(recovery_path, map_location="cpu", weights_only=True)
        except TypeError:
            recovery = torch.load(recovery_path, map_location="cpu")
        if recovery.get("contract") != checkpoint_contract:
            raise RuntimeError(
                f"Refusing incompatible shared checkpoint resume: {recovery_path}"
            )
        trained_model = copy.deepcopy(model)
        trained_model.load_state_dict(recovery["trained_model_state_dict"])
        best_model = copy.deepcopy(model)
        best_model.load_state_dict(recovery["best_model_state_dict"])
        train_losses = [float(value) for value in recovery["train_losses"]]
        validation_losses = [float(value) for value in recovery["validation_losses"]]
        runtime = float(recovery["runtime_sec"])
        print(
            f"[RESUME] shared training checkpoint architecture={architecture} "
            f"epochs={len(train_losses)} path={recovery_path}",
            flush=True,
        )
    else:
        started = time.perf_counter()
        trained_model, best_model, train_losses, validation_losses = base.train(
            model,
            train_loader,
            validation_loader,
            run_cfg,
            logger=None,
            log_every_n_batches=100,
            log_every_n_epochs=1,
        )
        runtime = time.perf_counter() - started
        recovery = {
            "contract": checkpoint_contract,
            "trained_model_state_dict": trained_model.state_dict(),
            "best_model_state_dict": best_model.state_dict(),
            "train_losses": [float(value) for value in train_losses],
            "validation_losses": [float(value) for value in validation_losses],
            "runtime_sec": float(runtime),
        }
        temporary_recovery = recovery_path.with_suffix(recovery_path.suffix + ".tmp")
        torch.save(recovery, temporary_recovery)
        os.replace(temporary_recovery, recovery_path)
        print(
            f"[CHECKPOINT] shared training architecture={architecture} "
            f"epochs={len(train_losses)} path={recovery_path}",
            flush=True,
        )
    train_by_size = evaluate_by_size(
        best_model,
        x_samples,
        xi_samples,
        targets_scaled,
        sample_sizes,
        train_indices,
        output_scalers,
        args.batch_size,
        device,
    )
    validation_by_size = evaluate_by_size(
        best_model,
        x_samples,
        xi_samples,
        targets_scaled,
        sample_sizes,
        validation_indices,
        output_scalers,
        args.batch_size,
        device,
    )

    for size in sorted(output_scalers):
        size_root = variant_root / f"size_{size}"
        size_root.mkdir(parents=True, exist_ok=True)
        size_train_count = int(sum(sample_sizes[index] == size for index in train_indices.tolist()))
        size_val_count = int(sum(sample_sizes[index] == size for index in validation_indices.tolist()))
        size_dims = copy.deepcopy(dims)
        size_dims["max_items"] = int(size)
        size_cfg = artifact_config(
            args,
            architecture,
            size_dims,
            size,
            device,
            len(train_indices),
            len(validation_indices),
        )
        metrics = {
            "schema_version": 2,
            "instance_size": size,
            "rows_seen": int(len(targets_scaled)),
            "dropped_rows": 0,
            "train_samples": size_train_count,
            "test_samples": size_val_count,
            "selected_architecture": architecture,
            "selected_requires_new_milp_hardcode": architecture != "wider48",
            "best_train_loss_scaled": float(min(train_losses)),
            "best_test_loss_scaled": float(min(validation_losses)),
            "final_train_loss_scaled": float(train_losses[-1]),
            "final_test_loss_scaled": float(validation_losses[-1]),
            "train_errors": train_by_size[str(size)],
            "test_errors": validation_by_size[str(size)],
            "shared_training_runtime_sec": runtime,
        }
        joblib.dump(input_scaler, size_root / "x_set_scaler.pkl")
        joblib.dump(input_scaler, size_root / "xi_set_scaler.pkl")
        joblib.dump(output_scalers[size], size_root / "output_scaler.pkl")
        base.save_artifacts(
            model=trained_model,
            best_model=best_model,
            train_losses=train_losses,
            val_losses=validation_losses,
            metrics_dict=metrics,
            config_dict=size_cfg,
            exp_dir=str(size_root),
            max_items=size,
            logger=None,
        )
        write_json(
            size_root / "architecture_selection_summary.json",
            {
                "selected_architecture": architecture,
                "requires_new_milp_hardcode": architecture != "wider48",
                "architecture_changed": architecture != "wider48",
                "shared_across_all_sizes": True,
            },
        )

    summary = {
        "schema_version": 2,
        "created_utc": utc_now(),
        "status": "completed",
        "architecture": architecture,
        "runtime_sec": runtime,
        "epochs_completed": len(train_losses),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "train_by_size": train_by_size,
        "validation_by_size": validation_by_size,
        "artifact_root": str(variant_root.resolve()),
    }
    write_json(completion, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="V9 shared all-size MSE DeepSet training")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sizes", default="20,30,40,50,60,70,80")
    parser.add_argument("--architectures", default="neur2ro_tiny,wider48")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    args.sizes = [int(value.strip()) for value in args.sizes.split(",") if value.strip()]
    architectures = [value.strip() for value in args.architectures.split(",") if value.strip()]
    unknown = sorted(set(architectures) - set(ARCHITECTURES))
    if unknown:
        raise ValueError(f"Unknown architectures: {unknown}")
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base.config["uncertainty_set_filter"]["enabled"] = False
    csv_files = base.collect_csv_files(str(args.data_root), None, args.sizes)
    if not csv_files:
        raise RuntimeError(f"No training CSVs found under {args.data_root}")
    print(f"[DATA] files={len(csv_files)} device={device}", flush=True)
    (
        x_samples,
        xi_samples,
        targets,
        sample_sizes,
        group_ids,
        dropped_rows,
        total_rows,
        rows_per_size,
    ) = base.load_multisize_samples(
        csv_files,
        max_samples_per_size=None,
        seed=args.seed,
        logger=None,
        log_every_n_files=25,
        csv_chunk_rows=25000,
    )
    if dropped_rows:
        raise RuntimeError(f"Canonical V9 load dropped {dropped_rows} rows")
    train_indices, validation_indices = base.grouped_stratified_split(
        sample_sizes,
        group_ids,
        0.8,
        args.seed,
    )
    overlap = set(group_ids[index] for index in train_indices).intersection(
        group_ids[index] for index in validation_indices
    )
    if overlap:
        raise RuntimeError(f"Instance leakage detected: {len(overlap)} overlapping groups")

    # Neur2RO fits one scaler on x features and applies it to both x and xi.
    input_scaler = base.OnlineMinMaxScaler().fit(x_samples[index] for index in train_indices)
    input_scaler.min_[0] = 0.0
    input_scaler.max_[0] = 1.0
    output_scalers = per_size_output_scalers(targets, sample_sizes, train_indices)
    targets_scaled = scale_targets_by_size(targets, sample_sizes, output_scalers)
    base.scale_samples_in_place(x_samples, input_scaler, preserve_cols=[0])
    base.scale_samples_in_place(xi_samples, input_scaler)

    manifest = {
        "schema_version": 2,
        "created_utc": utc_now(),
        "experiment": "knapsack_v9_neur2ro_joint_shared_mse",
        "data_root": str(args.data_root),
        "source_csv_count": len(csv_files),
        "rows_seen": int(total_rows),
        "loaded_rows": int(len(targets)),
        "dropped_rows": int(dropped_rows),
        "rows_per_size": {str(key): int(value) for key, value in rows_per_size.items()},
        "instances_total": len(set(group_ids)),
        "train_instances": len(set(group_ids[index] for index in train_indices)),
        "validation_instances": len(set(group_ids[index] for index in validation_indices)),
        "group_overlap": 0,
        "train_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "train_rows_per_size": dict(Counter(sample_sizes[index] for index in train_indices)),
        "validation_rows_per_size": dict(Counter(sample_sizes[index] for index in validation_indices)),
        "architectures": architectures,
        "feature_contract": {
            "x": base.X_INPUT_FEATURE_ORDER,
            "xi": base.XI_INPUT_FEATURE_ORDER,
            "common_x_fitted_scaler_for_both_sets": True,
            "uncertainty_bounds_for_scaling": [0.0, 1.0],
            "gamma_feature_retained_as_proposed_method_extension": True,
        },
        "label_contract": "train-only minmax separately by size",
        "neur2ro_outputs_used_for_training": False,
    }
    write_json(args.output_root / "run_manifest.json", manifest)

    summaries = []
    for architecture in architectures:
        print(f"[TRAIN] shared architecture={architecture}", flush=True)
        summaries.append(
            train_architecture(
                args,
                architecture,
                x_samples,
                xi_samples,
                targets_scaled,
                sample_sizes,
                train_indices,
                validation_indices,
                input_scaler,
                output_scalers,
                device,
            )
        )
    write_json(args.output_root / "summary.json", {"status": "completed", "records": summaries})
    print(f"[OK] shared V9 MSE training complete root={args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
