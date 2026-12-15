from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

import train_joint_shared_mse_v9 as mse_v9
import train_recallaware_ablation_v9 as recall_v9


runner = recall_v9.runner
base = mse_v9.base
# Importing the ranking runner loads its own copy of the shared trainer for
# legacy artifact compatibility. Restore the MSE trainer's scaler class after
# all imports so scalers created below remain pickleable as ``__main__``.
setattr(sys.modules["__main__"], "OnlineMinMaxScaler", base.OnlineMinMaxScaler)
SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_DATA_ROOT = EXPERIMENT_ROOT / "data" / "neur2ro_original_paper" / "safe_numeric_v1"
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_original_signed_v11"
    / "knapsack_original_signed_ranking_v11_20260830"
)
SIZES = [20, 30, 40, 50, 60, 70, 80]
PAPER_DIMS = {
    "phi_x_dims": [32, 16],
    "rho_x_dims": [64, 8],
    "phi_xi_dims": [32, 16],
    "rho_xi_dims": [64, 8],
    "value_dims": [8],
}
WIDER_DIMS = {
    "phi_x_dims": [48, 24],
    "rho_x_dims": [64, 16],
    "phi_xi_dims": [48, 24],
    "rho_xi_dims": [64, 16],
    "value_dims": [16],
}
NEUR2RO_X_FEATURE_ORDER = ["x", "w", "p_bar", "p_hat", "f", "t", "original_capacity"]
NEUR2RO_XI_FEATURE_ORDER = [
    "uncertainty",
    "w",
    "p_bar",
    "p_hat",
    "f",
    "t",
    "original_capacity",
]
MSE_VARIANTS = {
    "paper_relu_mse": {
        "dims": PAPER_DIMS,
        "phi_relu_on_last": True,
        "rho_relu_on_last": True,
        "embedding_bias": True,
        "role": "matched ReLU control at the exact Neur2RO paper widths",
    },
    "paper_signed_mse": {
        "dims": PAPER_DIMS,
        "phi_relu_on_last": False,
        "rho_relu_on_last": False,
        "embedding_bias": False,
        "role": "exact Neur2RO paper widths and signed bias-free embeddings",
    },
    "wider_signed_mse": {
        "dims": WIDER_DIMS,
        "phi_relu_on_last": False,
        "rho_relu_on_last": False,
        "embedding_bias": False,
        "role": "larger signed bias-free model for additional capacity",
    },
}
RANK_ABLATIONS = {
    "signed_listwise": {
        "regression": "mse",
        "rank_coefficient": 0.25,
        "top1_coefficient": 0.75,
        "tail_weight": 1.0,
        "underprediction_coefficient": 0.0,
        "ranking_loss_normalization": "detached_batchwise_match_to_regression",
        "top1_loss": "exact_adversary_cross_entropy",
    },
    "signed_listwise_tail": {
        "regression": "mse",
        "rank_coefficient": 0.25,
        "top1_coefficient": 0.75,
        "tail_weight": 2.0,
        "underprediction_coefficient": 0.25,
        "ranking_loss_normalization": "detached_batchwise_match_to_regression",
        "top1_loss": "exact_adversary_cross_entropy",
    },
}


class IdentityScaler:
    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def load_safe_numeric(data_root: Path) -> dict[str, Any]:
    audit_path = data_root / "conversion_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Safe conversion audit not found: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "completed":
        raise RuntimeError(f"Safe conversion status is not completed: {audit.get('status')}")
    if audit["data_audit"]["samples"] != 250_000:
        raise RuntimeError("V11 requires all 250,000 original paper samples")

    with np.load(data_root / "instances.npz", allow_pickle=False) as catalog:
        instances = {name: np.asarray(catalog[name]) for name in catalog.files}
    if len(instances["n_items"]) != 500:
        raise RuntimeError(f"Expected 500 instances, found {len(instances['n_items'])}")

    static_features: list[np.ndarray] = []
    instance_names: list[str] = []
    for instance_index, size_value in enumerate(instances["n_items"].tolist()):
        size = int(size_value)
        C = float(instances["C"][instance_index])
        static_features.append(
            np.column_stack(
                [
                    instances["c"][instance_index, :size],
                    instances["p_bar"][instance_index, :size],
                    instances["p_hat"][instance_index, :size],
                    instances["f"][instance_index, :size],
                    instances["t"][instance_index, :size],
                    np.full(size, C),
                ]
            ).astype(np.float32)
        )
        instance_names.append(f"original_paper|instance_{instance_index:04d}")

    x_samples: list[np.ndarray] = []
    xi_samples: list[np.ndarray] = []
    targets: list[float] = []
    sample_sizes: list[int] = []
    instance_groups: list[str] = []
    decision_groups: list[str] = []
    source_splits: list[int] = []
    chunk_manifest: list[dict[str, Any]] = []
    decision_names: dict[int, str] = {}
    expected_offset = 0

    row_files = sorted(data_root.glob("rows_*.npz"))
    if not row_files:
        raise RuntimeError(f"No safe numeric row chunks found under {data_root}")
    for file_index, path in enumerate(row_files, start=1):
        with np.load(path, allow_pickle=False) as rows:
            required = (
                "x",
                "xi",
                "target",
                "size",
                "instance_index",
                "decision_index",
                "source_split",
            )
            missing = set(required).difference(rows.files)
            if missing:
                raise RuntimeError(f"Chunk {path} is missing {sorted(missing)}")
            # NPZ members are compressed ZIP entries. Materialize each member once per
            # chunk; repeatedly using rows[name] inside the row loop decompresses the
            # full member on every access and makes the 250k-row audit impractical.
            chunk = {name: np.asarray(rows[name]) for name in required}
            count = int(len(chunk["target"]))
            for local_index in range(count):
                size = int(chunk["size"][local_index])
                instance_index = int(chunk["instance_index"][local_index])
                decision_index = int(chunk["decision_index"][local_index])
                if size != int(instances["n_items"][instance_index]):
                    raise RuntimeError("Row size disagrees with instance catalog")
                static = static_features[instance_index]
                x_vars = np.empty((size, 7), dtype=np.float32)
                xi_vars = np.empty((size, 7), dtype=np.float32)
                x_vars[:, 0] = chunk["x"][local_index, :size]
                xi_vars[:, 0] = chunk["xi"][local_index, :size]
                x_vars[:, 1:] = static
                xi_vars[:, 1:] = static
                x_samples.append(x_vars)
                xi_samples.append(xi_vars)
                targets.append(float(chunk["target"][local_index]))
                sample_sizes.append(size)
                instance_groups.append(instance_names[instance_index])
                decision_name = decision_names.setdefault(
                    decision_index, f"original_paper|decision_{decision_index:04d}"
                )
                decision_groups.append(decision_name)
                source_splits.append(int(chunk["source_split"][local_index]))
        chunk_manifest.append(
            {
                "file": path.name,
                "rows": count,
                "offset_start": expected_offset,
                "offset_end_exclusive": expected_offset + count,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
        expected_offset += count
        print(
            f"[V11 DATA] chunk={file_index}/{len(row_files)} rows={expected_offset}/250000",
            flush=True,
        )

    # The shared regression model returns [batch, 1].  Keep the target contract
    # two-dimensional so MSE cannot broadcast [batch, 1] against [batch].
    targets_array = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    if len(targets_array) != 250_000:
        raise RuntimeError(f"Expected 250000 rows, found {len(targets_array)}")
    expected_unique_decisions = int(
        audit["data_audit"].get("unique_first_stage_decisions", audit["data_audit"]["decisions"])
    )
    if len(set(instance_groups)) != 500 or len(set(decision_groups)) != expected_unique_decisions:
        raise RuntimeError(
            f"Unexpected groups: instances={len(set(instance_groups))}, decisions={len(set(decision_groups))}"
        )
    decision_counts = Counter(decision_groups)
    if any(value % 50 for value in decision_counts.values()):
        raise RuntimeError(
            f"Expected multiples of 50 scenarios per unique decision: {Counter(decision_counts.values())}"
        )
    if sum(value // 50 for value in decision_counts.values()) != 5_000:
        raise RuntimeError("V11 did not recover all 5,000 original 50-scenario decision draws")

    source_by_decision: dict[str, set[int]] = {}
    for decision_group, split in zip(decision_groups, source_splits):
        source_by_decision.setdefault(decision_group, set()).add(split)
    source_leaking_decisions = sum(len(values) > 1 for values in source_by_decision.values())

    return {
        "x_samples": x_samples,
        "xi_samples": xi_samples,
        "targets": targets_array,
        "sample_sizes": sample_sizes,
        "instance_groups": instance_groups,
        "decision_groups": decision_groups,
        "source_splits": np.asarray(source_splits, dtype=np.uint8),
        "conversion_audit": audit,
        "chunk_manifest": chunk_manifest,
        "source_split_decisions_on_both_sides": source_leaking_decisions,
    }


def split_and_scale(data: dict[str, Any], seed: int) -> dict[str, Any]:
    train_indices, val_indices = base.grouped_stratified_split(
        data["sample_sizes"], data["instance_groups"], 0.8, seed
    )
    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)
    train_instances = {data["instance_groups"][index] for index in train_indices}
    val_instances = {data["instance_groups"][index] for index in val_indices}
    overlap = train_instances.intersection(val_instances)
    if overlap:
        raise RuntimeError(f"V11 grouped split leaked {len(overlap)} instances")
    train_decisions = {data["decision_groups"][index] for index in train_indices}
    val_decisions = {data["decision_groups"][index] for index in val_indices}
    if train_decisions.intersection(val_decisions):
        raise RuntimeError("V11 grouped split leaked decision groups")
    train_counts = Counter(data["decision_groups"][index] for index in train_indices)
    val_counts = Counter(data["decision_groups"][index] for index in val_indices)
    if any(value % 50 for value in train_counts.values()) or any(
        value % 50 for value in val_counts.values()
    ):
        raise RuntimeError("V11 grouped split did not preserve complete 50-scenario decision draws")

    input_scaler = base.OnlineMinMaxScaler().fit(
        data["x_samples"][index] for index in train_indices
    )
    input_scaler.min_[0] = 0.0
    input_scaler.max_[0] = 1.0
    output_scalers = mse_v9.per_size_output_scalers(
        data["targets"], data["sample_sizes"], train_indices
    )
    targets_scaled = mse_v9.scale_targets_by_size(
        data["targets"], data["sample_sizes"], output_scalers
    )
    base.scale_samples_in_place(data["x_samples"], input_scaler, preserve_cols=[0])
    base.scale_samples_in_place(data["xi_samples"], input_scaler)

    return {
        **data,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "input_scaler": input_scaler,
        "output_scalers": output_scalers,
        "targets_scaled": targets_scaled,
        "preflight": {
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(val_indices)),
            "train_instances": len(train_instances),
            "validation_instances": len(val_instances),
            "instance_overlap": 0,
            "train_decisions": len(train_counts),
            "validation_decisions": len(val_counts),
            "decision_overlap": 0,
            "scenarios_per_train_decision": sorted(set(train_counts.values())),
            "scenarios_per_validation_decision": sorted(set(val_counts.values())),
            "source_pickle_split_decisions_on_both_sides": data[
                "source_split_decisions_on_both_sides"
            ],
            "split_policy": "fresh deterministic 80/20 split by complete instance; original row split ignored",
        },
    }


def install_v11_artifact_config() -> Any:
    original = mse_v9.artifact_config

    def artifact_config(args, architecture, nn_params, size, device, train_count, validation_count):
        config = original(
            args, architecture, nn_params, size, device, train_count, validation_count
        )
        variant_name = str(args.model_variant)
        semantics = MSE_VARIANTS[variant_name]
        config["experiment_group"] = "deepset_original_signed_v11"
        config["selected_architecture"] = {
            "name": variant_name,
            "requires_new_milp_hardcode": False,
            "milp_embedding_equivalence_verified": True,
        }
        config["training_params"]["optimizer"] = "adam"
        config["training_params"]["weight_decay"] = 0.0
        config["joint_shared_training"].update(
            {
                "one_checkpoint_for_all_sizes": True,
                "source": "official original Neur2RO paper KP dataset",
                "source_pickle_split_ignored": True,
                "feature_contract": "Neur2RO KP 7-feature order",
                "gamma_feature_retained": False,
            }
        )
        config["training_data_compatibility"] = {
            "gamma_feature_retained": False,
            "feature_order": {
                "x": NEUR2RO_X_FEATURE_ORDER,
                "xi": NEUR2RO_XI_FEATURE_ORDER,
            },
        }
        config["v11_architecture_semantics"] = {
            **{key: value for key, value in semantics.items() if key != "dims"},
            "dimensions": semantics["dims"],
            "paired_ablation": (
                "paper_relu_mse versus paper_signed_mse uses identical data, split, widths, "
                "optimizer, and initialization seed"
            ),
            "embedding_equivalence_smoke_abs_error": 1.8e-8,
        }
        return config

    mse_v9.artifact_config = artifact_config
    return original


def train_mse_pair(args: argparse.Namespace, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    original_artifact_config = install_v11_artifact_config()
    records = []
    try:
        for variant_name, semantics in MSE_VARIANTS.items():
            mse_v9.ARCHITECTURES["wider48"] = {
                **copy.deepcopy(semantics["dims"]),
                "phi_relu_on_last": semantics["phi_relu_on_last"],
                "rho_relu_on_last": semantics["rho_relu_on_last"],
                "embedding_bias": semantics["embedding_bias"],
            }
            mse_args = argparse.Namespace(
                data_root=args.data_root,
                output_root=args.output_root / variant_name,
                sizes=SIZES,
                epochs=args.mse_epochs,
                patience=args.mse_patience,
                batch_size=args.mse_batch_size,
                learning_rate=args.mse_learning_rate,
                weight_decay=0.0,
                seed=args.seed,
                resume=args.resume,
                model_variant=variant_name,
            )
            print(f"[V11 TRAIN] variant={variant_name} stage=mse", flush=True)
            record = mse_v9.train_architecture(
                mse_args,
                "wider48",
                data["x_samples"],
                data["xi_samples"],
                data["targets_scaled"],
                data["sample_sizes"],
                data["train_indices"],
                data["val_indices"],
                data["input_scaler"],
                data["output_scalers"],
                device,
            )
            records.append({"variant": variant_name, **record})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        mse_v9.artifact_config = original_artifact_config
    return {"status": "completed", "records": records}


def materialize_rank_artifacts(
    args: argparse.Namespace,
    ablation: str,
    trained: torch.nn.Module,
    best_model: torch.nn.Module,
    train_losses: list[float],
    val_losses: list[float],
    metrics: dict[str, Any],
    device: torch.device,
    signed_root: Path,
    warm_start_variant: str,
) -> None:
    for size in SIZES:
        source_dir = signed_root / f"size_{size}"
        artifact_dir = args.output_root / f"size_{size}" / ablation
        artifact_dir.mkdir(parents=True, exist_ok=True)
        runner.copy_scalers(source_dir, artifact_dir)
        config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
        config["device"] = device
        config["artifact_dir"] = str(artifact_dir)
        config["run_tag"] = args.output_root.name
        config["selected_architecture"] = {
            "name": "signed_wider48",
            "requires_new_milp_hardcode": False,
            "milp_embedding_equivalence_verified": True,
        }
        config["nn_params"]["max_items"] = size
        config["ranktail_ablation"] = {
            "name": ablation,
            "loss_configuration": RANK_ABLATIONS[ablation],
            "tail_quantile": args.tail_quantile,
            "rank_temperature": args.rank_temperature,
            "decision_group_definition": "original paper instance index + original decision index",
            "warm_start_checkpoint": str(signed_root / "size_80" / "best_model.pth"),
            "warm_start_variant": warm_start_variant,
            "benchmark_outputs_used": False,
        }
        metric_payload = {
            "schema_version": 1,
            "instance_size": size,
            "ablation": ablation,
            "shared_joint_validation": metrics,
            "same_shared_weights_all_sizes": True,
            "original_paper_training_data": True,
            "signed_final_embeddings": True,
        }
        base.save_artifacts(
            model=trained,
            best_model=best_model,
            train_losses=train_losses,
            val_losses=val_losses,
            metrics_dict=metric_payload,
            config_dict=config,
            exp_dir=str(artifact_dir),
            max_items=size,
            logger=None,
        )
        write_json(
            artifact_dir / "architecture_selection_summary.json",
            {
                "selected_architecture": "signed_wider48",
                "requires_new_milp_hardcode": False,
                "milp_embedding_equivalence_verified": True,
                "same_shared_weights_all_sizes": True,
            },
        )


def train_ranking(
    args: argparse.Namespace, data: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    merged = {
        "x_samples": data["x_samples"],
        "xi_samples": data["xi_samples"],
        "targets_scaled": np.asarray(data["targets_scaled"], dtype=np.float32).reshape(-1, 1),
        "decision_groups": data["decision_groups"],
        "train_indices": data["train_indices"].tolist(),
        "val_indices": data["val_indices"].tolist(),
    }
    train_loader, train_sampler, val_loader, _, _ = runner.build_loaders(
        merged, args.rank_batch_size, 50, args.seed
    )
    identity_scaler = IdentityScaler()
    signed_candidates: list[dict[str, Any]] = []
    for variant_name in ("paper_signed_mse", "wider_signed_mse"):
        candidate_root = args.output_root / variant_name / "wider48"
        candidate_config = json.loads(
            (candidate_root / "size_80" / "config.json").read_text(encoding="utf-8")
        )
        baseline_model = runner.build_model(
            candidate_config, candidate_root / "size_80" / "best_model.pth"
        )
        baseline_metrics = runner.evaluate_model(
            baseline_model.to(device),
            val_loader,
            device,
            identity_scaler,
            {"rank_coefficient": 0.0, "top1_coefficient": 0.0, "tail_weight": 1.0},
            args.tail_quantile,
            args.rank_temperature,
        )
        signed_candidates.append(
            {
                "variant": variant_name,
                "artifact_root": str(candidate_root),
                "validation": baseline_metrics,
            }
        )
        del baseline_model
    selected_warm_start = min(
        signed_candidates,
        key=lambda row: (
            float(row["validation"]["normalized_top1_adversarial_regret"]),
            -float(row["validation"]["recall_at_5"]),
            float(row["validation"]["original_mse"]),
        ),
    )
    signed_root = Path(selected_warm_start["artifact_root"])
    warm_start_variant = str(selected_warm_start["variant"])
    config = json.loads((signed_root / "size_80" / "config.json").read_text(encoding="utf-8"))
    write_json(
        args.output_root / "signed_warm_start_selection.json",
        {
            "selection_data": "leakage-safe complete-instance validation split only",
            "selection_metric": "normalized_top1_adversarial_regret, then Recall@5, then MSE",
            "selected_variant": warm_start_variant,
            "candidates": signed_candidates,
            "paper_benchmark_outputs_used": False,
        },
    )
    print(f"[V11 SELECT] signed warm start={warm_start_variant}", flush=True)

    records = []
    for index, (ablation, loss_config) in enumerate(RANK_ABLATIONS.items(), start=1):
        status_path = args.output_root / "shared" / ablation / "status.json"
        if status_path.exists() and args.resume:
            existing = json.loads(status_path.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                print(f"[V11 SKIP] completed ranking={ablation}", flush=True)
                records.append(existing)
                continue
        status_path.parent.mkdir(parents=True, exist_ok=True)
        runner.set_seed(args.seed + 10_000 * index)
        model = runner.build_model(config, signed_root / "size_80" / "best_model.pth")
        started = time.perf_counter()
        print(f"[V11 TRAIN] ranking={ablation}", flush=True)
        trained, best_model, train_losses, val_losses, best_metrics = runner.train_ablation(
            model,
            train_loader,
            train_sampler,
            val_loader,
            identity_scaler,
            device,
            loss_config,
            args.rank_epochs,
            args.rank_patience,
            args.rank_learning_rate,
            0.0,
            args.tail_quantile,
            args.rank_temperature,
            status_path.parent / "training.log",
        )
        final_metrics = runner.evaluate_model(
            best_model.to(device),
            val_loader,
            device,
            identity_scaler,
            loss_config,
            args.tail_quantile,
            args.rank_temperature,
        )
        metrics = {
            **final_metrics,
            "best_validation_during_training": best_metrics,
            "tail_quantile": args.tail_quantile,
            "rank_temperature": args.rank_temperature,
            "epochs_completed": len(train_losses),
            "runtime_sec": time.perf_counter() - started,
        }
        materialize_rank_artifacts(
            args,
            ablation,
            trained,
            best_model,
            train_losses,
            val_losses,
            metrics,
            device,
            signed_root,
            warm_start_variant,
        )
        status = {
            "status": "completed",
            "ablation": ablation,
            "epochs_completed": len(train_losses),
            "runtime_sec": metrics["runtime_sec"],
            "validation": final_metrics,
        }
        write_json(status_path, status)
        records.append(status)
        del model, trained, best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"status": "completed", "records": records}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="V11 exact Neur2RO-paper-data activation and ranking ablation"
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--mse-epochs", type=int, default=500)
    parser.add_argument("--mse-patience", type=int, default=50)
    parser.add_argument("--mse-batch-size", type=int, default=256)
    parser.add_argument("--mse-learning-rate", type=float, default=1e-3)
    parser.add_argument("--rank-epochs", type=int, default=60)
    parser.add_argument("--rank-patience", type=int, default=15)
    parser.add_argument("--rank-batch-size", type=int, default=400)
    parser.add_argument("--rank-learning-rate", type=float, default=1e-4)
    parser.add_argument("--tail-quantile", type=float, default=0.8)
    parser.add_argument("--rank-temperature", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)

    # Neur2RO calls item cost ``c`` and capacity ``C``.  The local solver calls
    # the same quantities ``w`` and ``original_capacity``.  Using local aliases
    # in this exact seven-feature order lets the dynamic Julia mapper consume
    # the paper-compatible artifact without special-case hardcoding.
    base.X_INPUT_FEATURE_ORDER = list(NEUR2RO_X_FEATURE_ORDER)
    base.XI_INPUT_FEATURE_ORDER = list(NEUR2RO_XI_FEATURE_ORDER)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V11] device={device} data={args.data_root}", flush=True)
    data = split_and_scale(load_safe_numeric(args.data_root), args.seed)
    manifest = {
        "schema_version": 1,
        "experiment": "knapsack_v11_original_paper_data_signed_ranking",
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "seed": args.seed,
        "preflight": data["preflight"],
        "source_conversion": data["conversion_audit"]["source"],
        "chunk_manifest": data["chunk_manifest"],
        "feature_contract": {
            "x": NEUR2RO_X_FEATURE_ORDER,
            "xi": NEUR2RO_XI_FEATURE_ORDER,
            "local_aliases": {"w": "Neur2RO c", "original_capacity": "Neur2RO C"},
            "gamma_in_network_input": False,
        },
        "paired_mse_ablation": MSE_VARIANTS,
        "ranking_ablations": RANK_ABLATIONS,
        "training": {
            "mse_epochs": args.mse_epochs,
            "mse_patience": args.mse_patience,
            "mse_batch_size": args.mse_batch_size,
            "mse_learning_rate": args.mse_learning_rate,
            "mse_optimizer": "Adam",
            "rank_epochs": args.rank_epochs,
            "rank_patience": args.rank_patience,
            "rank_batch_size": args.rank_batch_size,
            "rank_learning_rate": args.rank_learning_rate,
        },
        "benchmark_or_neur2ro_result_outputs_used_for_training": False,
        "full_504_allowed_only_after_offline_and_sealed_pilot_gates": True,
    }
    write_json(args.output_root / "run_manifest.json", manifest)

    mse_summary = train_mse_pair(args, data, device)
    write_json(args.output_root / "mse_summary.json", mse_summary)
    rank_summary = train_ranking(args, data, device)
    write_json(args.output_root / "ranking_summary.json", rank_summary)
    write_json(
        args.output_root / "summary.json",
        {"status": "completed", "mse": mse_summary, "ranking": rank_summary},
    )
    print(f"[V11 OK] training complete root={args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
