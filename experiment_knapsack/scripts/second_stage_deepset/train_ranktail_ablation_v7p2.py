from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parents[1]
BASE_TRAINER_PATH = SCRIPT_DIR / "py_training_deepset_all_sizes.py"
BASE_ARTIFACT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_all_sizes_consistent"
    / "exp_date_2026-07-01_time_23-00-42_tag_deepset_secondstage_milpsafe_wider48_mse"
)
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_ranktail_ablation_v7p2"
    / "knapsack_ranktail_v7p2_pilot_20260830"
)


def load_base_module() -> Any:
    spec = importlib.util.spec_from_file_location("knapsack_v7p2_base_trainer", BASE_TRAINER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import base trainer: {BASE_TRAINER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The frozen scalers were serialized when OnlineMinMaxScaler lived in __main__.
    setattr(sys.modules["__main__"], "OnlineMinMaxScaler", module.OnlineMinMaxScaler)
    return module


base = load_base_module()


ABLATIONS = {
    "rank": {
        "regression": "mse",
        "rank_coefficient": 0.25,
        "tail_weight": 1.0,
        "underprediction_coefficient": 0.0,
    },
    "ranktail": {
        "regression": "mse",
        "rank_coefficient": 0.25,
        "tail_weight": 4.0,
        "underprediction_coefficient": 1.0,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decision_group_id(instance_group: str, x_sample: np.ndarray) -> str:
    canonical = np.round(np.asarray(x_sample, dtype=np.float32), 7)
    digest = hashlib.sha1(canonical.tobytes()).hexdigest()[:16]
    return f"{instance_group}|x_{digest}"


class GroupedDataset(Dataset):
    def __init__(
        self,
        x_samples: list[np.ndarray],
        xi_samples: list[np.ndarray],
        targets: np.ndarray,
        indices: list[int],
        decision_groups: list[str],
    ) -> None:
        self.x_samples = x_samples
        self.xi_samples = xi_samples
        self.targets = np.asarray(targets, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int64)
        local_names = [decision_groups[int(index)] for index in self.indices]
        names = {name: idx for idx, name in enumerate(sorted(set(local_names)))}
        self.group_ids = np.asarray([names[name] for name in local_names], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        sample_index = int(self.indices[local_index])
        return (
            self.x_samples[sample_index],
            self.xi_samples[sample_index],
            self.targets[sample_index],
            int(self.group_ids[local_index]),
        )


def collate_grouped_batch(batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]):
    x_list, xi_list, targets, groups = zip(*batch)
    features, target_tensor = base.collate_deepset_batch(
        [(x_value, xi_value, target) for x_value, xi_value, target in zip(x_list, xi_list, targets)]
    )
    return features, target_tensor, torch.tensor(groups, dtype=torch.long)


class DecisionGroupBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: GroupedDataset,
        groups_per_batch: int,
        samples_per_group: int,
        seed: int,
    ) -> None:
        self.groups_per_batch = int(groups_per_batch)
        self.samples_per_group = int(samples_per_group)
        self.seed = int(seed)
        self.epoch = 0
        grouped: dict[int, list[int]] = defaultdict(list)
        for local_index, group_id in enumerate(dataset.group_ids.tolist()):
            grouped[int(group_id)].append(local_index)
        self.grouped = dict(grouped)
        self.group_keys = sorted(self.grouped)
        if not self.group_keys:
            raise ValueError("No decision groups were constructed")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.group_keys) / self.groups_per_batch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        group_keys = np.asarray(self.group_keys, dtype=np.int64)
        rng.shuffle(group_keys)
        for start in range(0, len(group_keys), self.groups_per_batch):
            batch: list[int] = []
            for group_key in group_keys[start : start + self.groups_per_batch]:
                members = np.asarray(self.grouped[int(group_key)], dtype=np.int64)
                if len(members) <= self.samples_per_group:
                    chosen = members.copy()
                    rng.shuffle(chosen)
                else:
                    chosen = rng.choice(members, size=self.samples_per_group, replace=False)
                batch.extend(int(value) for value in chosen)
            if batch:
                rng.shuffle(batch)
                yield batch


def compute_group_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    group_ids: torch.Tensor,
    loss_cfg: dict[str, float],
    tail_quantile: float,
    rank_temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)
    errors = predictions - targets
    weights = torch.ones_like(targets)
    rank_terms: list[torch.Tensor] = []
    under_terms: list[torch.Tensor] = []
    pair_count = 0

    for group_id in torch.unique(group_ids):
        group_index = torch.where(group_ids == group_id)[0]
        if group_index.numel() == 0:
            continue
        group_targets = targets[group_index]
        threshold = torch.quantile(group_targets.detach(), tail_quantile)
        tail_index = group_index[group_targets >= threshold]
        if loss_cfg["tail_weight"] > 1.0 and tail_index.numel() > 0:
            weights[tail_index] = float(loss_cfg["tail_weight"])
        if tail_index.numel() > 0:
            under_terms.append(torch.relu(targets[tail_index] - predictions[tail_index]).pow(2).mean())

        if group_index.numel() < 2 or loss_cfg["rank_coefficient"] <= 0:
            continue
        local_pairs = torch.triu_indices(
            group_index.numel(), group_index.numel(), offset=1, device=group_index.device
        )
        left = group_index[local_pairs[0]]
        right = group_index[local_pairs[1]]
        target_difference = targets[left] - targets[right]
        usable = torch.abs(target_difference) > 1e-6
        if not torch.any(usable):
            continue
        direction = torch.sign(target_difference[usable]).detach()
        predicted_difference = predictions[left[usable]] - predictions[right[usable]]
        rank_terms.append(F.softplus(-direction * predicted_difference / rank_temperature).mean())
        pair_count += int(usable.sum().item())

    regression_loss = (weights * errors.pow(2)).mean()
    ranking_loss = torch.stack(rank_terms).mean() if rank_terms else predictions.new_tensor(0.0)
    under_loss = torch.stack(under_terms).mean() if under_terms else predictions.new_tensor(0.0)
    total = (
        regression_loss
        + float(loss_cfg["rank_coefficient"]) * ranking_loss
        + float(loss_cfg["underprediction_coefficient"]) * under_loss
    )
    return total, {
        "regression": float(regression_loss.detach().item()),
        "ranking": float(ranking_loss.detach().item()),
        "underprediction": float(under_loss.detach().item()),
        "pairs": pair_count,
    }


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_scaler: Any,
    loss_cfg: dict[str, float],
    tail_quantile: float,
    rank_temperature: float,
) -> dict[str, float]:
    model.eval()
    predictions_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for (x_vars, xi_vars, x_mask, xi_mask), targets, group_ids in loader:
            predictions = model(
                x_vars.to(device), xi_vars.to(device), x_mask.to(device), xi_mask.to(device)
            )
            targets_device = targets.to(device)
            group_device = group_ids.to(device)
            loss, _ = compute_group_loss(
                predictions,
                targets_device,
                group_device,
                loss_cfg,
                tail_quantile,
                rank_temperature,
            )
            count = int(targets.shape[0])
            loss_sum += float(loss.item()) * count
            sample_count += count
            predictions_parts.append(predictions.detach().cpu().numpy().reshape(-1))
            target_parts.append(targets.detach().cpu().numpy().reshape(-1))
            group_parts.append(group_ids.detach().cpu().numpy().reshape(-1))

    predictions_scaled = np.concatenate(predictions_parts)
    targets_scaled = np.concatenate(target_parts)
    groups = np.concatenate(group_parts)
    predictions_original = output_scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).reshape(-1)
    targets_original = output_scaler.inverse_transform(targets_scaled.reshape(-1, 1)).reshape(-1)
    difference_scaled = predictions_scaled - targets_scaled
    difference_original = predictions_original - targets_original

    regrets: list[float] = []
    recall_at_5: list[float] = []
    correlations: list[float] = []
    tail_abs_errors: list[float] = []
    tail_under: list[float] = []
    for group_id in np.unique(groups):
        index = np.where(groups == group_id)[0]
        if len(index) < 2:
            continue
        exact = targets_original[index]
        predicted = predictions_original[index]
        exact_best = int(np.argmax(exact))
        predicted_best = int(np.argmax(predicted))
        span = max(float(np.max(exact) - np.min(exact)), 1e-8)
        regrets.append(float((exact[exact_best] - exact[predicted_best]) / span))
        predicted_top = np.argsort(predicted)[-min(5, len(index)) :]
        recall_at_5.append(float(exact_best in predicted_top))
        exact_ranks = rankdata(exact)
        predicted_ranks = rankdata(predicted)
        if np.std(exact_ranks) > 0 and np.std(predicted_ranks) > 0:
            correlations.append(float(np.corrcoef(exact_ranks, predicted_ranks)[0, 1]))
        threshold = float(np.quantile(exact, tail_quantile))
        tail = exact >= threshold
        tail_abs_errors.extend(np.abs(predicted[tail] - exact[tail]).tolist())
        tail_under.extend((predicted[tail] < exact[tail]).astype(float).tolist())

    return {
        "composite_loss": loss_sum / max(sample_count, 1),
        "scaled_mse": float(np.mean(np.square(difference_scaled))),
        "scaled_mae": float(np.mean(np.abs(difference_scaled))),
        "original_mse": float(np.mean(np.square(difference_original))),
        "original_mae": float(np.mean(np.abs(difference_original))),
        "normalized_top1_adversarial_regret": float(np.mean(regrets)) if regrets else float("nan"),
        "recall_at_5": float(np.mean(recall_at_5)) if recall_at_5 else float("nan"),
        "spearman": float(np.mean(correlations)) if correlations else float("nan"),
        "top_tail_mae": float(np.mean(tail_abs_errors)) if tail_abs_errors else float("nan"),
        "top_tail_underprediction_rate": float(np.mean(tail_under)) if tail_under else float("nan"),
        "decision_group_count": int(len(regrets)),
        "sample_count": int(sample_count),
    }


def model_selection_key(metrics: dict[str, float]) -> tuple[float, float, float]:
    regret = metrics["normalized_top1_adversarial_regret"]
    recall = metrics["recall_at_5"]
    mse = metrics["scaled_mse"]
    return (
        float(regret) if math.isfinite(float(regret)) else float("inf"),
        -float(recall) if math.isfinite(float(recall)) else float("inf"),
        float(mse),
    )


def train_ablation(
    model: torch.nn.Module,
    train_loader: DataLoader,
    train_sampler: DecisionGroupBatchSampler,
    val_loader: DataLoader,
    output_scaler: Any,
    device: torch.device,
    loss_cfg: dict[str, float],
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    tail_quantile: float,
    rank_temperature: float,
    log_path: Path,
) -> tuple[torch.nn.Module, torch.nn.Module, list[float], list[float], dict[str, float]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(3, patience // 4), min_lr=1e-6
    )
    best_model = copy.deepcopy(model).cpu()
    best_metrics: dict[str, float] | None = None
    best_key = (float("inf"), float("inf"), float("inf"))
    train_losses: list[float] = []
    val_losses: list[float] = []
    stale_epochs = 0

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, epochs + 1):
            train_sampler.set_epoch(epoch)
            model.train()
            running_loss = 0.0
            running_samples = 0
            for (x_vars, xi_vars, x_mask, xi_mask), targets, group_ids in train_loader:
                optimizer.zero_grad(set_to_none=True)
                predictions = model(
                    x_vars.to(device), xi_vars.to(device), x_mask.to(device), xi_mask.to(device)
                )
                targets_device = targets.to(device)
                group_device = group_ids.to(device)
                loss, _ = compute_group_loss(
                    predictions,
                    targets_device,
                    group_device,
                    loss_cfg,
                    tail_quantile,
                    rank_temperature,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                count = int(targets.shape[0])
                running_loss += float(loss.item()) * count
                running_samples += count
            train_loss = running_loss / max(running_samples, 1)
            metrics = evaluate_model(
                model,
                val_loader,
                device,
                output_scaler,
                loss_cfg,
                tail_quantile,
                rank_temperature,
            )
            train_losses.append(train_loss)
            val_losses.append(float(metrics["composite_loss"]))
            scheduler.step(float(metrics["normalized_top1_adversarial_regret"]))
            key = model_selection_key(metrics)
            if key < best_key:
                best_key = key
                best_metrics = metrics
                best_model = copy.deepcopy(model).cpu()
                stale_epochs = 0
            else:
                stale_epochs += 1
            message = (
                f"epoch={epoch}/{epochs} train={train_loss:.8f} val={metrics['composite_loss']:.8f} "
                f"top1_regret={metrics['normalized_top1_adversarial_regret']:.6f} "
                f"recall5={metrics['recall_at_5']:.6f} spearman={metrics['spearman']:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e} stale={stale_epochs}"
            )
            print(message, flush=True)
            log.write(f"[{utc_now()}] {message}\n")
            if stale_epochs >= patience:
                log.write(f"[{utc_now()}] early_stop patience={patience}\n")
                break
    if best_metrics is None:
        raise RuntimeError("Training did not produce validation metrics")
    return model.cpu(), best_model, train_losses, val_losses, best_metrics


def load_size_data(
    size: int,
    base_size_dir: Path,
    max_groups_per_split: int | None,
    samples_per_group: int,
) -> dict[str, Any]:
    config = json.loads((base_size_dir / "config.json").read_text(encoding="utf-8"))
    data_root = Path(config["data_root"])
    if not data_root.is_absolute():
        data_root = EXPERIMENT_ROOT / data_root
    config["data_root"] = str(data_root.resolve())
    base.config.clear()
    base.config.update(copy.deepcopy(config))
    categories = base.resolve_categories(config["data_root"], config["categories"])
    (
        x_samples,
        xi_samples,
        targets,
        sample_sizes,
        instance_groups,
        dropped_rows,
        total_rows,
        rows_per_size,
        cache_stats,
    ) = base.load_instance_size_samples_with_cache(
        data_root=config["data_root"],
        categories=categories,
        instance_size=size,
        max_samples_per_size=config.get("max_samples_per_size"),
        seed=int(config["seed"]),
        logger=None,
        log_every_n_files=int(config.get("log_every_n_files", 25)),
        csv_chunk_rows=config.get("csv_chunk_rows"),
        rebuild_cache=False,
        validate_cache=False,
    )
    if len(x_samples) == 0:
        raise RuntimeError(f"No training samples loaded for size {size}")
    train_fraction = base.get_train_fraction(config["split_ratio"])
    train_indices, val_indices = base.split_train_val_indices(
        sample_sizes,
        instance_groups,
        train_fraction,
        int(config["seed"]),
        config.get("split_strategy", "group"),
    )
    decision_groups = [
        decision_group_id(instance_group, x_sample)
        for instance_group, x_sample in zip(instance_groups, x_samples)
    ]

    def limit_groups(indices: list[int], seed_offset: int) -> list[int]:
        if max_groups_per_split is None:
            return list(indices)
        grouped: dict[str, list[int]] = defaultdict(list)
        for index in indices:
            grouped[decision_groups[index]].append(index)
        names = sorted(grouped)
        rng = np.random.default_rng(int(config["seed"]) + seed_offset)
        rng.shuffle(names)
        selected = set(names[:max_groups_per_split])
        return [index for index in indices if decision_groups[index] in selected]

    train_indices = limit_groups(train_indices, 101)
    val_indices = limit_groups(val_indices, 202)
    train_group_sizes: dict[str, int] = defaultdict(int)
    val_group_sizes: dict[str, int] = defaultdict(int)
    for index in train_indices:
        train_group_sizes[decision_groups[index]] += 1
    for index in val_indices:
        val_group_sizes[decision_groups[index]] += 1
    if not train_group_sizes or not val_group_sizes:
        raise RuntimeError("Decision-group split is empty")
    if max(train_group_sizes.values()) < 2 or max(val_group_sizes.values()) < 2:
        raise RuntimeError("Existing data do not contain repeated uncertainties per decision")

    x_scaler = joblib.load(base_size_dir / "x_set_scaler.pkl")
    xi_scaler = joblib.load(base_size_dir / "xi_set_scaler.pkl")
    output_scaler = joblib.load(base_size_dir / "output_scaler.pkl")
    binary_columns = [
        index
        for index, feature in enumerate(base.X_INPUT_FEATURE_ORDER)
        if feature in base.BINARY_X_FEATURES
    ]
    base.scale_samples_in_place(x_samples, x_scaler, preserve_cols=binary_columns)
    base.scale_samples_in_place(xi_samples, xi_scaler)
    targets_scaled = output_scaler.transform(targets)

    return {
        "config": config,
        "x_samples": x_samples,
        "xi_samples": xi_samples,
        "targets_scaled": targets_scaled,
        "decision_groups": decision_groups,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "x_scaler": x_scaler,
        "xi_scaler": xi_scaler,
        "output_scaler": output_scaler,
        "preflight": {
            "size": size,
            "rows_seen": int(total_rows),
            "loaded_samples": len(x_samples),
            "dropped_rows": int(dropped_rows),
            "rows_per_size": rows_per_size,
            "cache_stats": cache_stats,
            "train_samples": len(train_indices),
            "validation_samples": len(val_indices),
            "train_instance_groups": len({instance_groups[index] for index in train_indices}),
            "validation_instance_groups": len({instance_groups[index] for index in val_indices}),
            "train_decision_groups": len(train_group_sizes),
            "validation_decision_groups": len(val_group_sizes),
            "train_group_size_min": min(train_group_sizes.values()),
            "train_group_size_median": float(np.median(list(train_group_sizes.values()))),
            "train_group_size_max": max(train_group_sizes.values()),
            "validation_group_size_min": min(val_group_sizes.values()),
            "validation_group_size_median": float(np.median(list(val_group_sizes.values()))),
            "validation_group_size_max": max(val_group_sizes.values()),
            "samples_per_group_per_batch": samples_per_group,
        },
    }


def build_loaders(
    data: dict[str, Any],
    batch_size: int,
    samples_per_group: int,
    seed: int,
) -> tuple[DataLoader, DecisionGroupBatchSampler, DataLoader, GroupedDataset, GroupedDataset]:
    train_dataset = GroupedDataset(
        data["x_samples"],
        data["xi_samples"],
        data["targets_scaled"],
        data["train_indices"],
        data["decision_groups"],
    )
    val_dataset = GroupedDataset(
        data["x_samples"],
        data["xi_samples"],
        data["targets_scaled"],
        data["val_indices"],
        data["decision_groups"],
    )
    groups_per_batch = max(1, batch_size // samples_per_group)
    sampler = DecisionGroupBatchSampler(
        train_dataset,
        groups_per_batch=groups_per_batch,
        samples_per_group=samples_per_group,
        seed=seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        collate_fn=collate_grouped_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_grouped_batch,
        num_workers=0,
    )
    return train_loader, sampler, val_loader, train_dataset, val_dataset


def build_model(config: dict[str, Any], state_path: Path) -> torch.nn.Module:
    model = base.build_deepset_model(
        x_in_dim=int(config["nn_params"]["x_in_dim"]),
        xi_in_dim=int(config["nn_params"]["xi_in_dim"]),
        nn_params=config["nn_params"],
        aggregation=config["aggregation"],
    )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    compatible, reason = base.state_dict_is_compatible(model, state)
    if not compatible:
        raise RuntimeError(f"Frozen checkpoint is incompatible: {reason}")
    model.load_state_dict(state)
    return model


def copy_scalers(source_dir: Path, output_dir: Path) -> None:
    for name in ("x_set_scaler.pkl", "xi_set_scaler.pkl", "output_scaler.pkl"):
        shutil.copy2(source_dir / name, output_dir / name)


def collect_summary(output_root: Path, sizes: list[int], ablations: list[str]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for size in sizes:
        baseline_path = output_root / f"size_{size}" / "baseline_mse_metrics.json"
        if baseline_path.is_file():
            payload = json.loads(baseline_path.read_text(encoding="utf-8"))
            records.append({"size": size, "ablation": "baseline_mse", **payload})
        for ablation in ablations:
            status_path = output_root / f"size_{size}" / ablation / "status.json"
            metrics_path = output_root / f"size_{size}" / ablation / "metrics.json"
            if status_path.is_file() and metrics_path.is_file():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if status.get("status") == "completed":
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    records.append({"size": size, "ablation": ablation, **metrics})
    return {
        "schema_version": 1,
        "updated_utc": utc_now(),
        "records": records,
        "expected_record_count": len(sizes) * (1 + len(ablations)),
        "completed_record_count": len(records),
    }


def main() -> int:
    global BASE_ARTIFACT_ROOT
    parser = argparse.ArgumentParser(description="V7.2 group-aware rank/tail DeepSet ablation")
    parser.add_argument("--sizes", default="20,40,80")
    parser.add_argument("--ablations", default="rank,ranktail")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--base-artifact-root",
        type=Path,
        default=BASE_ARTIFACT_ROOT,
        help="Frozen MSE artifact root whose data/scalers/checkpoints are fine-tuned.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--samples-per-group", type=int, default=12)
    parser.add_argument("--tail-quantile", type=float, default=0.8)
    parser.add_argument("--rank-temperature", type=float, default=0.05)
    parser.add_argument("--max-groups-per-split", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    BASE_ARTIFACT_ROOT = args.base_artifact_root.resolve()

    sizes = [int(value.strip()) for value in args.sizes.split(",") if value.strip()]
    ablations = [value.strip() for value in args.ablations.split(",") if value.strip()]
    unknown = sorted(set(ablations) - set(ABLATIONS))
    if unknown:
        raise ValueError(f"Unknown ablations: {unknown}")
    if not sizes or not ablations:
        raise ValueError("At least one size and ablation are required")
    if not 0.5 < args.tail_quantile < 1.0:
        raise ValueError("--tail-quantile must be between 0.5 and 1")
    if args.samples_per_group < 2:
        raise ValueError("--samples-per-group must be at least 2")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "experiment": "knapsack_ranktail_v7p2_pilot",
        "purpose": "Same-architecture AP ranking/tail loss ablation against frozen MSE and Neur2RO baselines",
        "sizes": sizes,
        "ablations": {name: ABLATIONS[name] for name in ablations},
        "configuration": {
            "epochs": args.epochs,
            "patience": args.patience,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "samples_per_group": args.samples_per_group,
            "tail_quantile": args.tail_quantile,
            "rank_temperature": args.rank_temperature,
            "max_groups_per_split": args.max_groups_per_split,
            "warm_start_each_ablation_from_frozen_mse": True,
            "architecture_changed": False,
            "hard_negative_round": "not_in_base_ablation; gated follow-up",
        },
        "base_artifact_root": str(BASE_ARTIFACT_ROOT),
        "base_artifact_configs": {
            str(size): {
                "config_sha256": sha256(BASE_ARTIFACT_ROOT / f"size_{size}" / "config.json"),
                "checkpoint_sha256": sha256(BASE_ARTIFACT_ROOT / f"size_{size}" / "best_model.pth"),
            }
            for size in sizes
        },
        "neur2ro_policy": "Frozen official outputs; never used for training or model selection",
        "model_selection": [
            "lowest validation normalized top-1 adversarial regret",
            "highest Recall@5",
            "lowest validation scaled MSE",
        ],
    }
    manifest_path = output_root / "run_manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(f"Output already exists; use --resume: {output_root}")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable = {key: manifest[key] for key in ("sizes", "ablations", "configuration")}
        existing_comparable = {key: existing[key] for key in comparable}
        if existing_comparable != comparable:
            raise ValueError("Existing manifest does not match requested experiment")
        manifest = existing
    else:
        write_json(manifest_path, manifest)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preflight_records: list[dict[str, Any]] = []
    loaded_by_size: dict[int, dict[str, Any]] = {}
    for size in sizes:
        print(f"[DATA] size={size}", flush=True)
        data = load_size_data(
            size,
            BASE_ARTIFACT_ROOT / f"size_{size}",
            args.max_groups_per_split,
            args.samples_per_group,
        )
        loaded_by_size[size] = data
        preflight_records.append(data["preflight"])
    write_json(
        output_root / "preflight.json",
        {
            "created_utc": utc_now(),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "records": preflight_records,
        },
    )
    if args.dry_run:
        write_json(output_root / "summary.json", collect_summary(output_root, sizes, ablations))
        print(json.dumps(preflight_records, indent=2), flush=True)
        return 0

    for size in sizes:
        data = loaded_by_size[size]
        config = data["config"]
        seed = int(config["seed"]) + size
        set_seed(seed)
        train_loader, train_sampler, val_loader, _, _ = build_loaders(
            data, args.batch_size, args.samples_per_group, seed
        )
        frozen_model = build_model(config, BASE_ARTIFACT_ROOT / f"size_{size}" / "best_model.pth")
        baseline_metrics_path = output_root / f"size_{size}" / "baseline_mse_metrics.json"
        if not baseline_metrics_path.exists():
            baseline_metrics = evaluate_model(
                frozen_model.to(device),
                val_loader,
                device,
                data["output_scaler"],
                {
                    "rank_coefficient": 0.0,
                    "tail_weight": 1.0,
                    "underprediction_coefficient": 0.0,
                },
                args.tail_quantile,
                args.rank_temperature,
            )
            write_json(baseline_metrics_path, baseline_metrics)
        del frozen_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for ablation in ablations:
            ablation_dir = output_root / f"size_{size}" / ablation
            status_path = ablation_dir / "status.json"
            if status_path.exists() and args.resume:
                existing_status = json.loads(status_path.read_text(encoding="utf-8"))
                if existing_status.get("status") == "completed":
                    print(f"[SKIP] size={size} ablation={ablation}", flush=True)
                    continue
            ablation_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            print(f"[TRAIN] size={size} ablation={ablation}", flush=True)
            model = build_model(config, BASE_ARTIFACT_ROOT / f"size_{size}" / "best_model.pth")
            trained, best_model, train_losses, val_losses, best_val_metrics = train_ablation(
                model,
                train_loader,
                train_sampler,
                val_loader,
                data["output_scaler"],
                device,
                ABLATIONS[ablation],
                args.epochs,
                args.patience,
                args.learning_rate,
                float(config["training_params"].get("weight_decay", 5e-5)),
                args.tail_quantile,
                args.rank_temperature,
                ablation_dir / "training.log",
            )
            final_val_metrics = evaluate_model(
                best_model.to(device),
                val_loader,
                device,
                data["output_scaler"],
                ABLATIONS[ablation],
                args.tail_quantile,
                args.rank_temperature,
            )
            baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
            metrics = {
                "schema_version": 1,
                "instance_size": size,
                "ablation": ablation,
                "loss_configuration": ABLATIONS[ablation],
                "validation": final_val_metrics,
                "best_validation_during_training": best_val_metrics,
                "baseline_validation": baseline_metrics,
                "delta_vs_baseline": {
                    "normalized_top1_adversarial_regret": final_val_metrics[
                        "normalized_top1_adversarial_regret"
                    ]
                    - baseline_metrics["normalized_top1_adversarial_regret"],
                    "recall_at_5": final_val_metrics["recall_at_5"]
                    - baseline_metrics["recall_at_5"],
                    "spearman": final_val_metrics["spearman"] - baseline_metrics["spearman"],
                    "original_mse": final_val_metrics["original_mse"]
                    - baseline_metrics["original_mse"],
                },
                "epochs_completed": len(train_losses),
                "runtime_sec": time.perf_counter() - started,
                "hard_negative_data_used": False,
            }
            run_config = copy.deepcopy(config)
            run_config["device"] = device
            run_config["artifact_dir"] = str(ablation_dir)
            run_config["experiment_group"] = "deepset_ranktail_ablation_v7p2"
            run_config["run_tag"] = output_root.name
            run_config["ranktail_ablation"] = {
                "name": ablation,
                "loss_configuration": ABLATIONS[ablation],
                "tail_quantile": args.tail_quantile,
                "rank_temperature": args.rank_temperature,
                "decision_group_definition": "instance fingerprint + exact first-stage feature hash",
                "warm_start_checkpoint": str(
                    BASE_ARTIFACT_ROOT / f"size_{size}" / "best_model.pth"
                ),
            }
            copy_scalers(BASE_ARTIFACT_ROOT / f"size_{size}", ablation_dir)
            base.save_artifacts(
                model=trained,
                best_model=best_model,
                train_losses=train_losses,
                val_losses=val_losses,
                metrics_dict=metrics,
                config_dict=run_config,
                exp_dir=str(ablation_dir),
                max_items=size,
                logger=None,
            )
            write_json(
                ablation_dir / "architecture_selection_summary.json",
                {
                    "selected_architecture": "frozen_wider48",
                    "requires_new_milp_hardcode": False,
                    "architecture_changed": False,
                    "base_checkpoint_sha256": sha256(
                        BASE_ARTIFACT_ROOT / f"size_{size}" / "best_model.pth"
                    ),
                },
            )
            write_json(
                status_path,
                {
                    "status": "completed",
                    "finished_utc": utc_now(),
                    "runtime_sec": metrics["runtime_sec"],
                    "epochs_completed": len(train_losses),
                },
            )
            write_json(output_root / "summary.json", collect_summary(output_root, sizes, ablations))
            print(
                f"[OK] size={size} ablation={ablation} "
                f"regret={final_val_metrics['normalized_top1_adversarial_regret']:.6f} "
                f"recall5={final_val_metrics['recall_at_5']:.6f}",
                flush=True,
            )
            del model, trained, best_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_json(output_root / "summary.json", collect_summary(output_root, sizes, ablations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
