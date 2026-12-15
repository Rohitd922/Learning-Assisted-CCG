from __future__ import annotations

"""V15 V9-only exact-ID shared DeepSet ranking fine-tune.

This trainer is deliberately terminal at internal V9 development metrics.  It
does not import or invoke an external evaluator, Julia, a solver, or the 504
benchmark panel.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import torch
import torch.nn.functional as F

import train_v10_tail_on_original_ranking_v12 as v12


SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
base = v12.base
runner = v12.runner
setattr(sys.modules["__main__"], "OnlineMinMaxScaler", base.OnlineMinMaxScaler)

SIZES = (20, 30, 40, 50, 60, 70, 80)
SCENARIOS_PER_GROUP = 50
SPLIT_SEED = 20260830
TRAIN_INSTANCE_COUNTS = (63, 62, 56, 62, 55, 49, 52)
VALIDATION_INSTANCE_COUNTS = (16, 16, 14, 16, 14, 12, 13)

MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 10
BATCH_SIZE = 400
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 5e-5
GRAD_CLIP_NORM = 1.0
LR_FACTOR = 0.5
LR_PATIENCE = 3
MIN_LR = 1e-7
MSE_CAP_RATIO = 1.15
RECALL_FLOOR_DROP = 0.01
MIN_REGRET_GAIN_RATIO = 0.99

ABLATIONS: dict[str, dict[str, float | str]] = {
    "mse_control": {
        "loss": "mse_only",
        "pairwise_coefficient": 0.0,
        "expected_regret_coefficient": 0.0,
    },
    "scaleaware_rank": {
        "loss": "scaleaware_rank",
        "pairwise_coefficient": 0.075,
        "expected_regret_coefficient": 0.175,
    },
}

DEFAULT_DATA_ROOT = EXPERIMENT_ROOT / "data" / "training_neur2ro_joint_v9_20260830"
DEFAULT_WARM_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_shared_v9"
    / "knapsack_neur2ro_joint_shared_v9_20260830"
    / "wider48"
)
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_v9_exact_id_shared_ranking"
    / "knapsack_v9_exact_id_shared_ranking_20260831"
)
DEFAULT_PROTOCOL = EXPERIMENT_ROOT / "KNAPSACK_V15_V9_EXACT_ID_SHARED_RANKING_PROTOCOL_20260831.md"

EXPECTED_WARM_CHECKPOINT_SHA256 = (
    "8bdc0027dd8ef5766868d56a4dc30aff61c3e798aefa86df1283987867925655"
)
EXPECTED_INPUT_SCALER_SHA256 = (
    "5e9d35d666bfe41fb14449c1ff6de03b945b42d7a66071286a0557ddcf3ef35c"
)
EXPECTED_XHASH_AUDIT = {
    "exact_groups": 5000,
    "legacy_unique_groups": 4973,
    "collision_clusters": 25,
    "collided_exact_groups": 52,
    "group_reduction": 27,
}

X_FEATURE_ORDER = ["x", "f", "p_bar", "t", "p_hat", "w", "original_capacity", "gamma"]
XI_FEATURE_ORDER = [
    "uncertainty",
    "f",
    "p_bar",
    "t",
    "p_hat",
    "w",
    "original_capacity",
    "gamma",
]
REQUIRED_METADATA_COLUMNS = (
    "logical_instance",
    "seed",
    "decision_id",
    "scenario_id",
    "category",
    "n_items",
)
CATEGORY_DIRECTORIES = {
    "UN": "uncorrelated",
    "WC": "weakly_correlated",
    "ASC": "almost_strongly_correlated",
    "SC": "strongly_correlated",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def exact_int(value: Any, label: str) -> int:
    number = float(value)
    integer = int(number)
    if not math.isfinite(number) or number != integer:
        raise RuntimeError(f"{label} is not an exact integer: {value!r}")
    return integer


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def normalized_relative_path(value: Any) -> str:
    return str(value).replace("\\", "/").lstrip("./")


def metadata_preflight(data_root: Path) -> dict[str, Any]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Canonical V9 data root is missing: {data_root}")
    manifest_paths = sorted(data_root.glob("allocation_manifest_shard*.csv"))
    if len(manifest_paths) != 4:
        raise RuntimeError(f"Expected four V9 allocation manifests, found {len(manifest_paths)}")
    records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_logical: set[int] = set()
    for manifest_path in manifest_paths:
        frame = base.pd.read_csv(manifest_path)
        required = {"logical_instance", "seed", "n_items", "category", "output_path"}
        if not required.issubset(frame.columns):
            raise RuntimeError(f"Allocation manifest is missing columns: {manifest_path}")
        for row in frame.itertuples(index=False):
            logical = exact_int(row.logical_instance, "logical_instance")
            seed = exact_int(row.seed, "seed")
            size = exact_int(row.n_items, "n_items")
            category = str(row.category)
            relative = normalized_relative_path(row.output_path)
            if logical in seen_logical or relative in seen_paths:
                raise RuntimeError("Duplicate logical instance or output path in allocation manifests")
            if not (1 <= logical <= 500 and seed == logical + 6 and size in SIZES):
                raise RuntimeError(f"Invalid V9 allocation record: logical={logical} seed={seed} size={size}")
            expected_directory = CATEGORY_DIRECTORIES.get(category)
            if expected_directory is None or expected_directory not in relative.split("/"):
                raise RuntimeError(f"Category/path mismatch in V9 allocation record: {relative}")
            path = data_root.joinpath(*relative.split("/"))
            if not path.is_file():
                raise FileNotFoundError(path)
            seen_logical.add(logical)
            seen_paths.add(relative)
            records.append(
                {
                    "logical_instance": logical,
                    "seed": seed,
                    "n_items": size,
                    "category": category,
                    "relative_path": relative,
                    "path": path,
                }
            )
    records.sort(key=lambda row: int(row["logical_instance"]))
    if len(records) != 500 or seen_logical != set(range(1, 501)):
        raise RuntimeError(f"Expected logical instances 1..500 exactly, found {len(records)}")

    instance_names = [
        f"v9|logical_instance_{int(row['logical_instance']):04d}|seed_{int(row['seed'])}"
        for row in records
    ]
    sizes = [int(row["n_items"]) for row in records]
    split_train, split_validation = base.grouped_stratified_split(
        sizes, instance_names, 0.8, SPLIT_SEED
    )
    train_positions = {int(value) for value in np.asarray(split_train, dtype=np.int64)}
    validation_positions = {
        int(value) for value in np.asarray(split_validation, dtype=np.int64)
    }
    if train_positions.intersection(validation_positions):
        raise RuntimeError("Complete-instance split overlaps")
    if len(train_positions) != 399 or len(validation_positions) != 101:
        raise RuntimeError(
            f"Expected 399/101 instances, found {len(train_positions)}/{len(validation_positions)}"
        )
    train_counts = tuple(Counter(sizes[index] for index in train_positions)[size] for size in SIZES)
    validation_counts = tuple(
        Counter(sizes[index] for index in validation_positions)[size] for size in SIZES
    )
    if train_counts != TRAIN_INSTANCE_COUNTS or validation_counts != VALIDATION_INSTANCE_COUNTS:
        raise RuntimeError(
            f"Unexpected per-size split: train={train_counts} validation={validation_counts}"
        )
    for position, row in enumerate(records):
        row["instance_name"] = instance_names[position]
        row["split"] = "train" if position in train_positions else "validation"
    return {
        "records": records,
        "allocation_manifests": [
            {
                "relative_path": path.relative_to(data_root).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": sha256(path),
            }
            for path in manifest_paths
        ],
        "train_instances": sorted(instance_names[index] for index in train_positions),
        "validation_instances": sorted(instance_names[index] for index in validation_positions),
        "train_instance_counts_by_size": dict(zip(map(str, SIZES), train_counts)),
        "validation_instance_counts_by_size": dict(zip(map(str, SIZES), validation_counts)),
    }


def load_warm_contract(warm_root: Path) -> dict[str, Any]:
    summary_path = warm_root / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Warm V9 summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed" or summary.get("architecture") != "wider48":
        raise RuntimeError("Warm V9 wider48 artifact is not completed")
    checkpoint_hashes: dict[int, str] = {}
    x_hashes: dict[int, str] = {}
    xi_hashes: dict[int, str] = {}
    config_hashes: dict[int, str] = {}
    output_hashes: dict[int, str] = {}
    output_scalers: dict[int, Any] = {}
    for size in SIZES:
        directory = warm_root / f"size_{size}"
        required = [
            directory / "best_model.pth",
            directory / "config.json",
            directory / "x_set_scaler.pkl",
            directory / "xi_set_scaler.pkl",
            directory / "output_scaler.pkl",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete warm V9 size {size}: {missing}")
        checkpoint_hashes[size] = sha256(directory / "best_model.pth")
        x_hashes[size] = sha256(directory / "x_set_scaler.pkl")
        xi_hashes[size] = sha256(directory / "xi_set_scaler.pkl")
        config_hashes[size] = sha256(directory / "config.json")
        output_hashes[size] = sha256(directory / "output_scaler.pkl")
        output_scalers[size] = joblib.load(directory / "output_scaler.pkl")
    if set(checkpoint_hashes.values()) != {EXPECTED_WARM_CHECKPOINT_SHA256}:
        raise RuntimeError(f"Warm checkpoints changed: {checkpoint_hashes}")
    if set(x_hashes.values()) != {EXPECTED_INPUT_SCALER_SHA256}:
        raise RuntimeError(f"Warm x scalers changed: {x_hashes}")
    if set(xi_hashes.values()) != {EXPECTED_INPUT_SCALER_SHA256}:
        raise RuntimeError(f"Warm xi scalers changed: {xi_hashes}")
    source = warm_root / "size_80"
    model_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (
        model_config.get("aggregation") != "sum"
        or model_config.get("selected_architecture", {}).get("name") != "wider48"
        or int(model_config["nn_params"]["x_in_dim"]) != 8
        or int(model_config["nn_params"]["xi_in_dim"]) != 8
        or model_config["nn_params"].get("phi_relu_on_last", True) is not True
    ):
        raise RuntimeError("Warm V9 model is not the expected shared wider48 ReLU architecture")
    x_scaler = joblib.load(source / "x_set_scaler.pkl")
    xi_scaler = joblib.load(source / "xi_set_scaler.pkl")
    return {
        "summary": summary,
        "model_config": model_config,
        "checkpoint": source / "best_model.pth",
        "x_scaler": x_scaler,
        "xi_scaler": xi_scaler,
        "output_scalers": output_scalers,
        "manifest": {
            "root": str(warm_root),
            "summary_sha256": sha256(summary_path),
            "checkpoint_sha256_by_size": {str(k): v for k, v in checkpoint_hashes.items()},
            "config_sha256_by_size": {str(k): v for k, v in config_hashes.items()},
            "x_scaler_sha256_by_size": {str(k): v for k, v in x_hashes.items()},
            "xi_scaler_sha256_by_size": {str(k): v for k, v in xi_hashes.items()},
            "output_scaler_sha256_by_size": {str(k): v for k, v in output_hashes.items()},
        },
    }


def prepare_data(metadata: dict[str, Any], warm: dict[str, Any], data_root: Path) -> dict[str, Any]:
    base.config.setdefault("uncertainty_set_filter", {})["enabled"] = False
    base.config["target_column"] = "second_stage_obj"
    base.X_INPUT_FEATURE_ORDER = list(X_FEATURE_ORDER)
    base.XI_INPUT_FEATURE_ORDER = list(XI_FEATURE_ORDER)
    usecols = list(dict.fromkeys([*base.REQUIRED_COLUMNS, *REQUIRED_METADATA_COLUMNS]))

    x_samples: list[np.ndarray] = []
    xi_samples: list[np.ndarray] = []
    targets: list[float] = []
    sample_sizes: list[int] = []
    instance_groups: list[str] = []
    decision_groups: list[str] = []
    scenario_ids: list[int] = []
    train_indices: list[int] = []
    validation_indices: list[int] = []
    source_records: list[dict[str, Any]] = []
    row_identities: set[tuple[int, int, int, int]] = set()
    legacy_to_exact: defaultdict[str, set[str]] = defaultdict(set)

    for file_number, record in enumerate(metadata["records"], start=1):
        path = Path(record["path"])
        file_hash = sha256(path)
        frame = base.pd.read_csv(path, usecols=usecols)
        if len(frame) != 500:
            raise RuntimeError(f"V9 instance must have exactly 500 rows: {path}")
        expected_logical = int(record["logical_instance"])
        expected_seed = int(record["seed"])
        expected_size = int(record["n_items"])
        expected_category = str(record["category"])
        instance_name = str(record["instance_name"])
        group_scenarios: defaultdict[str, set[int]] = defaultdict(set)
        group_first_x: dict[str, np.ndarray] = {}
        for row_number, row in enumerate(frame.itertuples(index=False), start=1):
            x_value, xi_value, target, feature_size = base.build_features_from_row(row)
            logical = exact_int(row.logical_instance, "logical_instance")
            seed = exact_int(row.seed, "seed")
            decision = exact_int(row.decision_id, "decision_id")
            scenario = exact_int(row.scenario_id, "scenario_id")
            declared_size = exact_int(row.n_items, "n_items")
            category = str(row.category)
            if (
                logical != expected_logical
                or seed != expected_seed
                or declared_size != expected_size
                or feature_size != expected_size
                or category != expected_category
            ):
                raise RuntimeError(f"V9 row metadata differs from allocation: {path}:{row_number}")
            if not (1 <= decision <= 10 and 1 <= scenario <= 50):
                raise RuntimeError(f"Invalid decision/scenario ID: {path}:{row_number}")
            row_identity = (logical, seed, decision, scenario)
            if row_identity in row_identities:
                raise RuntimeError(f"Duplicate exact V9 row identity: {row_identity}")
            row_identities.add(row_identity)
            decision_name = f"{instance_name}|decision_{decision:02d}"
            group_scenarios[decision_name].add(scenario)
            if decision_name not in group_first_x:
                group_first_x[decision_name] = np.asarray(x_value, dtype=np.float32).copy()
            elif not np.array_equal(group_first_x[decision_name], np.asarray(x_value, dtype=np.float32)):
                raise RuntimeError(f"First-stage features vary within exact group {decision_name}")
            index = len(targets)
            x_samples.append(x_value)
            xi_samples.append(xi_value)
            targets.append(float(target))
            sample_sizes.append(expected_size)
            instance_groups.append(instance_name)
            decision_groups.append(decision_name)
            scenario_ids.append(scenario)
            (train_indices if record["split"] == "train" else validation_indices).append(index)
        if len(group_scenarios) != 10 or any(
            scenarios != set(range(1, 51)) for scenarios in group_scenarios.values()
        ):
            raise RuntimeError(f"Exact decision/scenario grid failed: {path}")
        for decision_name, x_value in group_first_x.items():
            canonical = np.round(np.asarray(x_value, dtype=np.float32), 7)
            digest = hashlib.sha1(canonical.tobytes()).hexdigest()[:16]
            legacy_to_exact[f"{instance_name}|x_{digest}"].add(decision_name)
        source_records.append(
            {
                "relative_path": str(record["relative_path"]),
                "logical_instance": expected_logical,
                "seed": expected_seed,
                "n_items": expected_size,
                "category": expected_category,
                "split": str(record["split"]),
                "bytes": int(path.stat().st_size),
                "sha256": file_hash,
            }
        )
        if file_number % 25 == 0 or file_number == 500:
            print(f"[V15 DATA] files={file_number}/500 rows={len(targets)}/250000", flush=True)

    exact_counts = Counter(decision_groups)
    train_names = {decision_groups[index] for index in train_indices}
    validation_names = {decision_groups[index] for index in validation_indices}
    if (
        len(targets) != 250_000
        or len(row_identities) != 250_000
        or len(exact_counts) != 5_000
        or set(exact_counts.values()) != {50}
        or len(train_indices) != 199_500
        or len(validation_indices) != 50_500
        or len(train_names) != 3_990
        or len(validation_names) != 1_010
        or train_names.intersection(validation_names)
    ):
        raise RuntimeError("Canonical V9 exact-ID row/group/split contract failed")
    collision_sets = [values for values in legacy_to_exact.values() if len(values) > 1]
    xhash_audit = {
        "exact_groups": len(exact_counts),
        "legacy_unique_groups": len(legacy_to_exact),
        "collision_clusters": len(collision_sets),
        "collided_exact_groups": sum(len(values) for values in collision_sets),
        "group_reduction": len(exact_counts) - len(legacy_to_exact),
        "training_identity": "logical_instance+seed+decision_id",
        "legacy_xhash_used_for_training": False,
    }
    if any(xhash_audit[key] != value for key, value in EXPECTED_XHASH_AUDIT.items()):
        raise RuntimeError(f"Legacy x-hash collision audit changed: {xhash_audit}")

    sizes_array = np.asarray(sample_sizes, dtype=np.int64)
    targets_original = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    targets_scaled = np.empty_like(targets_original)
    for size in SIZES:
        selection = np.where(sizes_array == size)[0]
        targets_scaled[selection] = warm["output_scalers"][size].transform(
            targets_original[selection]
        ).astype(np.float32)
    base.scale_samples_in_place(x_samples, warm["x_scaler"], preserve_cols=[0])
    base.scale_samples_in_place(xi_samples, warm["xi_scaler"])

    expected_train_rows = {
        str(size): int(warm["summary"]["train_by_size"][str(size)]["samples"])
        for size in SIZES
    }
    expected_validation_rows = {
        str(size): int(warm["summary"]["validation_by_size"][str(size)]["samples"])
        for size in SIZES
    }
    train_rows = {
        str(size): int(np.sum(sizes_array[np.asarray(train_indices)] == size)) for size in SIZES
    }
    validation_rows = {
        str(size): int(np.sum(sizes_array[np.asarray(validation_indices)] == size))
        for size in SIZES
    }
    if train_rows != expected_train_rows or validation_rows != expected_validation_rows:
        raise RuntimeError("V15 split membership counts do not match the warm V9 split")
    return {
        "x_samples": x_samples,
        "xi_samples": xi_samples,
        "targets_original": targets_original,
        "targets_scaled": targets_scaled,
        "sizes_array": sizes_array,
        "instance_groups": instance_groups,
        "decision_groups": decision_groups,
        "scenario_ids": np.asarray(scenario_ids, dtype=np.int64),
        "train_indices": np.asarray(train_indices, dtype=np.int64),
        "val_indices": np.asarray(validation_indices, dtype=np.int64),
        "output_scalers": warm["output_scalers"],
        "source_records": source_records,
        "xhash_audit": xhash_audit,
        "preflight": {
            "rows": 250_000,
            "exact_groups": 5_000,
            "train_instances": 399,
            "validation_instances": 101,
            "train_groups": 3_990,
            "validation_groups": 1_010,
            "train_rows": 199_500,
            "validation_rows": 50_500,
            "train_rows_by_size": train_rows,
            "validation_rows_by_size": validation_rows,
            "instance_overlap": 0,
            "group_overlap": 0,
            "row_overlap": 0,
            "xhash_audit": xhash_audit,
        },
    }


def scaleaware_group_terms(
    predictions: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)
    if predictions.numel() != SCENARIOS_PER_GROUP:
        raise RuntimeError(f"Ranking requires a complete 50-row group, got {predictions.numel()}")
    centered = predictions - torch.mean(predictions)
    standardized = centered / torch.sqrt(torch.mean(torch.square(centered)) + 1e-8)
    target_difference = targets[:, None] - targets[None, :]
    ordered = target_difference > 0
    span = torch.max(targets) - torch.min(targets) + 1e-8
    pair_count = int(ordered.sum().item())
    if pair_count:
        weights = target_difference[ordered] / span
        prediction_difference = standardized[:, None] - standardized[None, :]
        pairwise = torch.mean(weights * F.softplus(-prediction_difference[ordered]))
    else:
        pairwise = predictions.new_tensor(0.0)
    probabilities = torch.softmax(standardized, dim=0)
    normalized_regret = (torch.max(targets) - targets) / span
    expected_regret = torch.sum(probabilities * normalized_regret)
    return pairwise, expected_regret, pair_count


def compute_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    group_ids: torch.Tensor,
    sizes: torch.Tensor,
    ablation: str,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)
    group_ids = group_ids.reshape(-1)
    sizes = sizes.reshape(-1)
    if len({predictions.numel(), targets.numel(), group_ids.numel(), sizes.numel()}) != 1:
        raise RuntimeError("Loss tensors have inconsistent lengths")
    present_sizes = [size for size in SIZES if torch.any(sizes == size)]
    if not present_sizes:
        raise RuntimeError("Loss batch contains no recognized size")
    mse = torch.stack(
        [torch.mean(torch.square(predictions[sizes == size] - targets[sizes == size])) for size in present_sizes]
    ).mean()
    config = ABLATIONS[ablation]
    if config["loss"] == "mse_only":
        return mse, {
            "mse_anchor": float(mse.detach().item()),
            "pairwise_raw": 0.0,
            "expected_regret_raw": 0.0,
            "pair_count": 0,
        }
    pairwise_by_size: defaultdict[int, list[torch.Tensor]] = defaultdict(list)
    regret_by_size: defaultdict[int, list[torch.Tensor]] = defaultdict(list)
    pair_count = 0
    for group_id in torch.unique(group_ids):
        selection = torch.where(group_ids == group_id)[0]
        if selection.numel() != 50:
            raise RuntimeError(f"Ranking received incomplete group {group_id.item()}")
        group_sizes = torch.unique(sizes[selection])
        if group_sizes.numel() != 1:
            raise RuntimeError("Exact ranking group mixes sizes")
        size = int(group_sizes.item())
        pairwise, regret, count = scaleaware_group_terms(
            predictions[selection], targets[selection]
        )
        pairwise_by_size[size].append(pairwise)
        regret_by_size[size].append(regret)
        pair_count += count
    pairwise = torch.stack(
        [torch.stack(pairwise_by_size[size]).mean() for size in present_sizes]
    ).mean()
    regret = torch.stack(
        [torch.stack(regret_by_size[size]).mean() for size in present_sizes]
    ).mean()
    balanced_pairwise = pairwise * mse.detach() / (pairwise.detach() + 1e-12)
    balanced_regret = regret * mse.detach() / (regret.detach() + 1e-12)
    total = (
        mse
        + float(config["pairwise_coefficient"]) * balanced_pairwise
        + float(config["expected_regret_coefficient"]) * balanced_regret
    )
    return total, {
        "mse_anchor": float(mse.detach().item()),
        "pairwise_raw": float(pairwise.detach().item()),
        "expected_regret_raw": float(regret.detach().item()),
        "pair_count": pair_count,
    }


def evaluate_model(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    output_scalers: Mapping[int, Any],
) -> dict[str, Any]:
    model.eval()
    prediction_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    size_parts: list[np.ndarray] = []
    with torch.no_grad():
        for (x_vars, xi_vars, x_mask, xi_mask), targets, groups, sizes in loader:
            predictions = model(
                x_vars.to(device), xi_vars.to(device), x_mask.to(device), xi_mask.to(device)
            )
            prediction_parts.append(predictions.detach().cpu().numpy().reshape(-1))
            target_parts.append(targets.numpy().reshape(-1))
            group_parts.append(groups.numpy().reshape(-1))
            size_parts.append(sizes.numpy().reshape(-1))
    predictions_scaled = np.concatenate(prediction_parts)
    targets_scaled = np.concatenate(target_parts)
    groups = np.concatenate(group_parts)
    sizes = np.concatenate(size_parts)
    predictions_original = np.empty_like(predictions_scaled, dtype=np.float64)
    targets_original = np.empty_like(targets_scaled, dtype=np.float64)
    for size in SIZES:
        selection = sizes == size
        predictions_original[selection] = output_scalers[size].inverse_transform(
            predictions_scaled[selection].reshape(-1, 1)
        ).reshape(-1)
        targets_original[selection] = output_scalers[size].inverse_transform(
            targets_scaled[selection].reshape(-1, 1)
        ).reshape(-1)

    group_rows: list[dict[str, float | int]] = []
    for group_id in np.unique(groups):
        selection = groups == group_id
        exact = targets_original[selection]
        predicted = predictions_original[selection]
        group_sizes = np.unique(sizes[selection])
        if len(exact) != 50 or len(group_sizes) != 1:
            raise RuntimeError("Evaluation assembled an invalid exact group")
        exact_best = int(np.argmax(exact))
        predicted_best = int(np.argmax(predicted))
        span = max(float(np.max(exact) - np.min(exact)), 1e-8)
        exact_ranks = runner.rankdata(exact)
        predicted_ranks = runner.rankdata(predicted)
        correlation = (
            float(np.corrcoef(exact_ranks, predicted_ranks)[0, 1])
            if np.std(exact_ranks) > 0 and np.std(predicted_ranks) > 0
            else 0.0
        )
        group_rows.append(
            {
                "size": int(group_sizes[0]),
                "normalized_regret": float((exact[exact_best] - exact[predicted_best]) / span),
                "recall_at_5": float(exact_best in np.argsort(predicted)[-5:]),
                "spearman": correlation,
            }
        )

    def metric_block(selection: np.ndarray, selected_groups: list[dict[str, float | int]]) -> dict[str, Any]:
        scaled_error = predictions_scaled[selection] - targets_scaled[selection]
        original_error = predictions_original[selection] - targets_original[selection]
        return {
            "scaled_mse": float(np.mean(np.square(scaled_error))),
            "scaled_mae": float(np.mean(np.abs(scaled_error))),
            "original_mse": float(np.mean(np.square(original_error))),
            "original_mae": float(np.mean(np.abs(original_error))),
            "normalized_top1_adversarial_regret": float(
                np.mean([row["normalized_regret"] for row in selected_groups])
            ),
            "recall_at_5": float(np.mean([row["recall_at_5"] for row in selected_groups])),
            "spearman": float(np.mean([row["spearman"] for row in selected_groups])),
            "sample_count": int(np.sum(selection)),
            "decision_group_count": len(selected_groups),
        }

    overall = metric_block(np.ones(len(sizes), dtype=bool), group_rows)
    overall["by_size"] = {
        str(size): metric_block(
            sizes == size, [row for row in group_rows if int(row["size"]) == size]
        )
        for size in SIZES
    }
    return overall


def mse_cap_report(metrics: Mapping[str, Any], warm: Mapping[str, Any]) -> dict[str, Any]:
    ratios: dict[str, float] = {
        "aggregate_scaled_mse": float(metrics["scaled_mse"]) / float(warm["scaled_mse"]),
        "aggregate_original_mse": float(metrics["original_mse"]) / float(warm["original_mse"]),
    }
    for size in SIZES:
        label = str(size)
        ratios[f"size_{size}_scaled_mse"] = (
            float(metrics["by_size"][label]["scaled_mse"])
            / float(warm["by_size"][label]["scaled_mse"])
        )
        ratios[f"size_{size}_original_mse"] = (
            float(metrics["by_size"][label]["original_mse"])
            / float(warm["by_size"][label]["original_mse"])
        )
    return {
        "cap_ratio": MSE_CAP_RATIO,
        "pass": all(value <= MSE_CAP_RATIO + 1e-12 for value in ratios.values()),
        "maximum_ratio": max(ratios.values()),
        "ratios": ratios,
    }


def selection_key(ablation: str, metrics: Mapping[str, Any]) -> tuple[float, ...]:
    if ablation == "mse_control":
        return (
            float(metrics["scaled_mse"]),
            float(metrics["original_mse"]),
            float(metrics["normalized_top1_adversarial_regret"]),
        )
    return (
        float(metrics["normalized_top1_adversarial_regret"]),
        -float(metrics["recall_at_5"]),
        float(metrics["scaled_mse"]),
        float(metrics["original_mse"]),
    )


def completed_record(output_root: Path, ablation: str, contract_hash: str) -> dict[str, Any] | None:
    directory = output_root / "shared" / ablation
    status_path = directory / "status.json"
    if not status_path.is_file():
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        return None
    if status.get("contract_hash") != contract_hash:
        raise RuntimeError(f"Completed {ablation} has a stale contract")
    required = [directory / "best_model.pth", directory / "metrics.json", directory / "config.json"]
    if any(not path.is_file() for path in required):
        return None
    if status.get("best_model_sha256") != sha256(directory / "best_model.pth"):
        raise RuntimeError(f"Completed {ablation} checkpoint hash changed")
    return status


def train_ablation(
    args: argparse.Namespace,
    data: dict[str, Any],
    train_loader: Any,
    train_sampler: Any,
    val_loader: Any,
    warm: dict[str, Any],
    warm_metrics: dict[str, Any],
    device: torch.device,
    ablation: str,
    contract_hash: str,
) -> dict[str, Any]:
    existing = completed_record(args.output_root, ablation, contract_hash) if args.resume else None
    if existing is not None:
        print(f"[V15 SKIP] completed ablation={ablation}", flush=True)
        return existing
    directory = args.output_root / "shared" / ablation
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = directory / "checkpoint.pt"
    status_path = directory / "status.json"
    log_path = directory / "training.log"

    set_determinism(SPLIT_SEED)
    model = runner.build_model(warm["model_config"], warm["checkpoint"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_lr=MIN_LR,
    )
    best_state = v12.cpu_state_dict(model)
    best_metrics = copy.deepcopy(warm_metrics)
    best_epoch = 0
    best_key = selection_key(ablation, best_metrics)
    histories: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "selected": True,
            "eligible": True,
            "mse_cap": mse_cap_report(warm_metrics, warm_metrics),
            "metrics": warm_metrics,
        }
    ]
    train_losses: list[float] = []
    stale_epochs = 0
    start_epoch = 1
    training_finished = False

    if args.resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("contract_hash") != contract_hash or checkpoint.get("ablation") != ablation:
            raise RuntimeError(f"Resume contract mismatch for {ablation}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_state = {name: value.cpu().clone() for name, value in checkpoint["best_state"].items()}
        best_metrics = checkpoint["best_metrics"]
        best_epoch = int(checkpoint["best_epoch"])
        best_key = tuple(float(value) for value in checkpoint["best_key"])
        histories = checkpoint["histories"]
        train_losses = [float(value) for value in checkpoint["train_losses"]]
        stale_epochs = int(checkpoint["stale_epochs"])
        start_epoch = int(checkpoint["epoch"]) + 1
        training_finished = bool(checkpoint["training_finished"])
        restore_rng_state(checkpoint["rng_state"])
        print(f"[V15 RESUME] ablation={ablation} next_epoch={start_epoch}", flush=True)

    write_json(
        status_path,
        {
            "status": "running",
            "updated_utc": utc_now(),
            "ablation": ablation,
            "contract_hash": contract_hash,
            "next_epoch": start_epoch,
            "best_epoch": best_epoch,
        },
    )
    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        if not training_finished:
            for epoch in range(start_epoch, MAX_EPOCHS + 1):
                train_sampler.set_epoch(epoch)
                model.train()
                loss_sum = 0.0
                row_count = 0
                for (x_vars, xi_vars, x_mask, xi_mask), targets, groups, sizes in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    predictions = model(
                        x_vars.to(device),
                        xi_vars.to(device),
                        x_mask.to(device),
                        xi_mask.to(device),
                    )
                    loss, _ = compute_loss(
                        predictions,
                        targets.to(device),
                        groups.to(device),
                        sizes.to(device),
                        ablation,
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite training loss for {ablation}")
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), GRAD_CLIP_NORM
                    )
                    if not torch.isfinite(gradient_norm):
                        raise RuntimeError(f"Nonfinite gradient for {ablation}")
                    optimizer.step()
                    count = int(targets.numel())
                    loss_sum += float(loss.detach().item()) * count
                    row_count += count
                train_loss = loss_sum / max(row_count, 1)
                metrics = evaluate_model(model, val_loader, device, data["output_scalers"])
                cap = mse_cap_report(metrics, warm_metrics)
                recall_eligible = (
                    ablation == "mse_control"
                    or float(metrics["recall_at_5"])
                    >= float(warm_metrics["recall_at_5"]) - RECALL_FLOOR_DROP
                )
                eligible = bool(cap["pass"] and recall_eligible)
                key = selection_key(ablation, metrics)
                selected = bool(eligible and key < best_key)
                if selected:
                    best_state = v12.cpu_state_dict(model)
                    best_metrics = copy.deepcopy(metrics)
                    best_epoch = epoch
                    best_key = key
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                scheduler_score = (
                    float(metrics["scaled_mse"])
                    if ablation == "mse_control"
                    else float(metrics["normalized_top1_adversarial_regret"])
                )
                if not eligible:
                    scheduler_score += 1.0 + max(0.0, float(cap["maximum_ratio"]) - 1.0)
                scheduler.step(scheduler_score)
                histories.append(
                    {
                        "epoch": epoch,
                        "selected": selected,
                        "eligible": eligible,
                        "recall_floor_eligible": recall_eligible,
                        "mse_cap": cap,
                        "metrics": metrics,
                    }
                )
                train_losses.append(train_loss)
                stop_reason = (
                    "early_stop"
                    if stale_epochs >= EARLY_STOP_PATIENCE
                    else ("max_epochs" if epoch == MAX_EPOCHS else None)
                )
                message = (
                    f"epoch={epoch}/{MAX_EPOCHS} loss={train_loss:.8f} "
                    f"regret={metrics['normalized_top1_adversarial_regret']:.8f} "
                    f"recall5={metrics['recall_at_5']:.6f} "
                    f"mse_ratio_max={cap['maximum_ratio']:.6f} eligible={eligible} "
                    f"selected={selected} best_epoch={best_epoch} stale={stale_epochs} "
                    f"lr={optimizer.param_groups[0]['lr']:.3e}"
                )
                print(f"[V15 {ablation}] {message}", flush=True)
                log.write(f"[{utc_now()}] {message}\n")
                atomic_torch_save(
                    {
                        "schema_version": 1,
                        "contract_hash": contract_hash,
                        "ablation": ablation,
                        "epoch": epoch,
                        "model_state": v12.cpu_state_dict(model),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "best_state": best_state,
                        "best_metrics": best_metrics,
                        "best_epoch": best_epoch,
                        "best_key": list(best_key),
                        "histories": histories,
                        "train_losses": train_losses,
                        "stale_epochs": stale_epochs,
                        "training_finished": stop_reason is not None,
                        "stop_reason": stop_reason,
                        "rng_state": capture_rng_state(),
                    },
                    checkpoint_path,
                )
                write_json(
                    status_path,
                    {
                        "status": "running",
                        "updated_utc": utc_now(),
                        "ablation": ablation,
                        "contract_hash": contract_hash,
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "stale_epochs": stale_epochs,
                    },
                )
                if stop_reason is not None:
                    break

    best_path = directory / "best_model.pth"
    atomic_torch_save(best_state, best_path)
    metrics_payload = {
        "schema_version": 1,
        "ablation": ablation,
        "loss_configuration": ABLATIONS[ablation],
        "warm_validation": warm_metrics,
        "selected_validation": best_metrics,
        "selected_mse_cap": mse_cap_report(best_metrics, warm_metrics),
        "selected_epoch": best_epoch,
        "epochs_completed": len(train_losses),
        "train_losses": train_losses,
        "validation_history": histories,
    }
    write_json(directory / "metrics.json", metrics_payload)
    config_payload = copy.deepcopy(warm["model_config"])
    config_payload["device"] = str(device)
    config_payload["data_root"] = str(args.data_root)
    config_payload["artifact_dir"] = str(directory)
    config_payload["experiment_group"] = "deepset_v9_exact_id_shared_ranking"
    config_payload["v15_exact_id_training"] = {
        "contract_hash": contract_hash,
        "protocol": str(args.protocol),
        "ablation": ablation,
        "one_shared_model_all_sizes": True,
        "training_identity": "logical_instance+seed+decision_id",
        "legacy_xhash_used": False,
        "split_seed": SPLIT_SEED,
        "train_instances": 399,
        "validation_instances": 101,
        "exact_group_rows": 50,
        "solver_or_external_evaluation_launched": False,
    }
    write_json(directory / "config.json", config_payload)
    shutil.copy2(args.warm_root / "size_80" / "x_set_scaler.pkl", directory / "x_set_scaler.pkl")
    shutil.copy2(args.warm_root / "size_80" / "xi_set_scaler.pkl", directory / "xi_set_scaler.pkl")
    for size in SIZES:
        shutil.copy2(
            args.warm_root / f"size_{size}" / "output_scaler.pkl",
            directory / f"output_scaler_size_{size}.pkl",
        )
    status = {
        "status": "completed",
        "finished_utc": utc_now(),
        "ablation": ablation,
        "contract_hash": contract_hash,
        "best_epoch": best_epoch,
        "epochs_completed": len(train_losses),
        "runtime_sec_this_invocation": time.perf_counter() - started,
        "best_model_path": str(best_path),
        "best_model_sha256": sha256(best_path),
        "warm_validation": warm_metrics,
        "selected_validation": best_metrics,
        "selected_mse_cap": mse_cap_report(best_metrics, warm_metrics),
        "external_evaluation_or_solver_launched": False,
    }
    write_json(status_path, status)
    return status


def promotion_gate(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    control = records["mse_control"]
    candidate = records["scaleaware_rank"]
    warm = candidate["warm_validation"]
    selected = candidate["selected_validation"]
    control_selected = control["selected_validation"]
    checks = {
        "selected_after_epoch_zero": int(candidate["best_epoch"]) > 0,
        "all_mse_caps_pass": bool(candidate["selected_mse_cap"]["pass"]),
        "at_least_one_percent_regret_gain_vs_warm": float(
            selected["normalized_top1_adversarial_regret"]
        )
        <= MIN_REGRET_GAIN_RATIO * float(warm["normalized_top1_adversarial_regret"]),
        "regret_no_worse_than_mse_control": float(
            selected["normalized_top1_adversarial_regret"]
        )
        <= float(control_selected["normalized_top1_adversarial_regret"]) + 1e-12,
        "recall_drop_vs_warm_at_most_0p01": float(selected["recall_at_5"])
        >= float(warm["recall_at_5"]) - RECALL_FLOOR_DROP,
        "recall_drop_vs_control_at_most_0p01": float(selected["recall_at_5"])
        >= float(control_selected["recall_at_5"]) - RECALL_FLOOR_DROP,
    }
    passed = all(checks.values())
    return {
        "status": "pass" if passed else "fail",
        "checks": checks,
        "promoted_candidate": "scaleaware_rank" if passed else None,
        "fallback": "frozen_warm_v9_wider48" if not passed else None,
        "external_evaluation_authorized": False,
        "solver_or_504_authorized": False,
    }


def self_test() -> None:
    predictions = torch.linspace(-1.0, 1.0, 100, requires_grad=True)
    targets = torch.cat([torch.linspace(0.0, 1.0, 50), torch.linspace(1.0, 0.0, 50)])
    groups = torch.cat([torch.zeros(50, dtype=torch.long), torch.ones(50, dtype=torch.long)])
    sizes = torch.cat(
        [torch.full((50,), 20, dtype=torch.long), torch.full((50,), 30, dtype=torch.long)]
    )
    for ablation in ABLATIONS:
        loss, details = compute_loss(predictions, targets, groups, sizes, ablation)
        if not torch.isfinite(loss) or int(details["pair_count"]) < 0:
            raise RuntimeError(f"Synthetic loss self-test failed: {ablation}")
        loss.backward(retain_graph=True)
    x_samples: list[np.ndarray] = []
    xi_samples: list[np.ndarray] = []
    target_values: list[list[float]] = []
    sample_sizes: list[int] = []
    decision_groups: list[str] = []
    for size in SIZES:
        for scenario in range(50):
            x_samples.append(np.zeros((size, 8), dtype=np.float32))
            xi_samples.append(np.zeros((size, 8), dtype=np.float32))
            target_values.append([float(scenario)])
            sample_sizes.append(size)
            decision_groups.append(f"synthetic|size_{size}|decision_01")
    indices = np.arange(len(target_values), dtype=np.int64)
    dataset = v12.GroupedSizeDataset(
        x_samples,
        xi_samples,
        np.asarray(target_values, dtype=np.float32),
        np.asarray(sample_sizes, dtype=np.int64),
        indices,
        decision_groups,
    )
    sampler = v12.SizeBalancedGroupBatchSampler(
        dataset, groups_per_batch=7, seed=SPLIT_SEED, shuffle=True
    )
    emitted = [index for batch in sampler for index in batch]
    if len(emitted) != 350 or len(set(emitted)) != 350:
        raise RuntimeError("Exact 50-row sampler self-test failed")
    print("[V15 SELF-TEST OK] exact loss and sampler", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V15 V9-only exact-ID shared ranking trainer")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--warm-root", type=Path, default=DEFAULT_WARM_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--metadata-preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    args.data_root = args.data_root.resolve()
    args.warm_root = args.warm_root.resolve()
    args.output_root = args.output_root.resolve()
    args.protocol = args.protocol.resolve()
    if not args.protocol.is_file():
        raise FileNotFoundError(f"Frozen V15 protocol is missing: {args.protocol}")
    metadata = metadata_preflight(args.data_root)
    warm = load_warm_contract(args.warm_root)
    if args.metadata_preflight_only:
        print(
            "[V15 METADATA PREFLIGHT OK] files=500 train_instances=399 "
            "validation_instances=101 warm_checkpoint_and_scalers=pass",
            flush=True,
        )
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("V15 requires CUDA for the canonical launch, but CUDA is unavailable")
    device = torch.device(args.device)
    print(f"[V15] device={device} data={args.data_root}", flush=True)
    data = prepare_data(metadata, warm, args.data_root)

    contract_payload = {
        "schema_version": 1,
        "experiment": "knapsack_v15_v9_exact_id_shared_ranking",
        "trainer_sha256": sha256(SCRIPT_PATH),
        "protocol_sha256": sha256(args.protocol),
        "data_root": str(args.data_root),
        "allocation_manifests": metadata["allocation_manifests"],
        "source_files": data["source_records"],
        "train_instance_membership_sha256": json_hash(metadata["train_instances"]),
        "validation_instance_membership_sha256": json_hash(metadata["validation_instances"]),
        "warm": warm["manifest"],
        "split_seed": SPLIT_SEED,
        "training_identity": "logical_instance+seed+decision_id",
        "scenario_identity": "logical_instance+seed+decision_id+scenario_id",
        "legacy_xhash_used": False,
        "xhash_audit": data["xhash_audit"],
        "feature_order": {"x": X_FEATURE_ORDER, "xi": XI_FEATURE_ORDER},
        "ablations": ABLATIONS,
        "optimization": {
            "max_epochs": MAX_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "batch_size": BATCH_SIZE,
            "groups_per_batch": BATCH_SIZE // 50,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "mse_cap_ratio": MSE_CAP_RATIO,
            "recall_floor_drop": RECALL_FLOOR_DROP,
            "minimum_regret_gain_ratio": MIN_REGRET_GAIN_RATIO,
        },
        "output_root": str(args.output_root),
        "no_external_evaluation_or_solver": True,
    }
    contract_hash = json_hash(contract_payload)
    manifest = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "status": "training_contract_frozen",
        "contract_hash": contract_hash,
        "contract": contract_payload,
        "preflight": data["preflight"],
        "internal_development_only": True,
        "external_evaluation_or_solver_launched": False,
    }
    manifest_path = args.output_root / "run_manifest.json"
    if args.output_root.exists() and not args.resume:
        raise FileExistsError(f"V15 output root exists; use --resume: {args.output_root}")
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("contract_hash") != contract_hash:
            raise RuntimeError("Existing V15 output has a different immutable contract")
    else:
        if args.output_root.exists() and any(args.output_root.iterdir()):
            raise RuntimeError("Existing V15 output root is nonempty but lacks run_manifest.json")
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, manifest)
    write_json(
        args.output_root / "preflight.json",
        {
            "status": "pass",
            "created_utc": utc_now(),
            "contract_hash": contract_hash,
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            **data["preflight"],
        },
    )

    train_loader, train_sampler, val_loader = v12.build_loaders(data, BATCH_SIZE, SPLIT_SEED)
    warm_model = runner.build_model(warm["model_config"], warm["checkpoint"]).to(device)
    warm_metrics = evaluate_model(warm_model, val_loader, device, data["output_scalers"])
    del warm_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    records: dict[str, dict[str, Any]] = {}
    for ablation in ABLATIONS:
        records[ablation] = train_ablation(
            args,
            data,
            train_loader,
            train_sampler,
            val_loader,
            warm,
            warm_metrics,
            device,
            ablation,
            contract_hash,
        )
        write_json(
            args.output_root / "summary.json",
            {
                "status": "running",
                "updated_utc": utc_now(),
                "contract_hash": contract_hash,
                "completed_ablations": list(records),
                "records": records,
                "external_evaluation_or_solver_launched": False,
            },
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    gate = promotion_gate(records)
    write_json(args.output_root / "internal_promotion_gate.json", gate)
    summary = {
        "status": "completed_internal_v9_training_no_external_evaluation_no_solver",
        "finished_utc": utc_now(),
        "contract_hash": contract_hash,
        "records": records,
        "internal_promotion_gate": gate,
        "external_evaluation_or_solver_launched": False,
        "external_evaluation_authorized": False,
        "solver_or_504_authorized": False,
    }
    write_json(args.output_root / "summary.json", summary)
    print(
        f"[V15 COMPLETE] internal_gate={gate['status']} "
        f"promoted={gate['promoted_candidate']} no_external_eval=true no_solver=true",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
