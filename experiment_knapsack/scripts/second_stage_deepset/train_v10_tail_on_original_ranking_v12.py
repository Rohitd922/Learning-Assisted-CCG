from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

import train_joint_hybrid_ranking_v10 as v10
import train_original_signed_ranking_v11 as v11


runner = v10.runner
base = runner.base
# joblib artifacts created by the original trainer refer to this class through
# __main__.  Restore the compatible class after importing all dynamic modules.
setattr(sys.modules["__main__"], "OnlineMinMaxScaler", base.OnlineMinMaxScaler)

SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_DATA_ROOT = EXPERIMENT_ROOT / "data" / "neur2ro_original_paper" / "safe_numeric_v1"
DEFAULT_WARM_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_hybrid_v10"
    / "knapsack_joint_hybrid_recallaware_v10_20260830"
)
DEFAULT_OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_v10tail_original_v12"
    / "knapsack_v10tail_original_v12_20260831"
)
DEFAULT_PROTOCOL = EXPERIMENT_ROOT / "KNAPSACK_V12_EXACT_DATA_FINETUNE_PROTOCOL_20260831.md"
SIZES = [20, 30, 40, 50, 60, 70, 80]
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
# V11 safe loader order is [decision/uncertainty,w,p_bar,p_hat,f,t,C].
OFFICIAL_TO_INCUMBENT = [0, 4, 2, 5, 3, 1, 6]
ABLATIONS: dict[str, dict[str, float | str]] = {
    "exact_mse_conservative": {
        "pairwise_coefficient": 0.0,
        "expected_regret_coefficient": 0.0,
        "role": "exact-corpus MSE-only conservative control",
    },
    "exact_gap_expected_half": {
        "pairwise_coefficient": 0.075,
        "expected_regret_coefficient": 0.175,
        "role": "half-strength gap-weighted ranking and expected-regret fine-tune",
    },
    "exact_gap_expected": {
        "pairwise_coefficient": 0.15,
        "expected_regret_coefficient": 0.35,
        "role": "frozen full-strength gap-weighted ranking and expected-regret fine-tune",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def reconstruct_draw_groups(decision_groups: list[str]) -> tuple[list[str], dict[str, Any]]:
    occurrences: defaultdict[str, int] = defaultdict(int)
    draw_groups: list[str] = []
    for name in decision_groups:
        occurrence = occurrences[name]
        draw_groups.append(f"{name}|draw_{occurrence // 50:02d}")
        occurrences[name] += 1
    merged_counts = Counter(decision_groups)
    draw_counts = Counter(draw_groups)
    if any(count % 50 for count in merged_counts.values()):
        raise RuntimeError("Official decision groups are not multiples of 50 scenarios")
    if len(draw_counts) != 5_000 or set(draw_counts.values()) != {50}:
        raise RuntimeError(
            f"Expected 5,000 exact 50-scenario draws, found {len(draw_counts)} / "
            f"{Counter(draw_counts.values())}"
        )
    return draw_groups, {
        "merged_unique_decisions": len(merged_counts),
        "recovered_original_draws": len(draw_counts),
        "merged_group_size_distribution": dict(sorted(Counter(merged_counts.values()).items())),
        "recovered_group_size_distribution": {"50": len(draw_counts)},
        "policy": "stable occurrence chunks of 50 in safe-conversion source row order",
    }


def project_official_features(data: dict[str, Any], data_root: Path) -> dict[str, Any]:
    with np.load(data_root / "instances.npz", allow_pickle=False) as catalog:
        gammas = np.asarray(catalog["gamma"], dtype=np.float32)
        catalog_sizes = np.asarray(catalog["n_items"], dtype=np.int64)
    for index in range(len(data["x_samples"])):
        instance_name = data["instance_groups"][index]
        instance_index = int(instance_name.rsplit("_", 1)[1])
        size = int(data["sample_sizes"][index])
        if size != int(catalog_sizes[instance_index]):
            raise RuntimeError("Official catalog size mismatch while adding Gamma")
        gamma = float(gammas[instance_index])
        old_x = data["x_samples"][index]
        old_xi = data["xi_samples"][index]
        new_x = np.empty((size, 8), dtype=np.float32)
        new_xi = np.empty((size, 8), dtype=np.float32)
        new_x[:, :7] = old_x[:, OFFICIAL_TO_INCUMBENT]
        new_xi[:, :7] = old_xi[:, OFFICIAL_TO_INCUMBENT]
        new_x[:, 7] = gamma
        new_xi[:, 7] = gamma
        data["x_samples"][index] = new_x
        data["xi_samples"][index] = new_xi
        if (index + 1) % 50_000 == 0:
            print(f"[V12 PROJECT] rows={index + 1}/250000", flush=True)
    return data


def load_frozen_scalers(warm_root: Path) -> tuple[Any, Any, dict[int, Any], dict[str, Any]]:
    x_hashes: dict[int, str] = {}
    xi_hashes: dict[int, str] = {}
    checkpoint_hashes: dict[int, str] = {}
    config_hashes: dict[int, str] = {}
    output_scalers: dict[int, Any] = {}
    output_hashes: dict[int, str] = {}
    for size in SIZES:
        source = warm_root / f"size_{size}" / "recall_listwise_tail"
        required = [
            source / "config.json",
            source / "best_model.pth",
            source / "x_set_scaler.pkl",
            source / "xi_set_scaler.pkl",
            source / "output_scaler.pkl",
            source / "onnx_io_spec.json",
            source / "status.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete V10 tail artifact for size {size}: {missing}")
        status = json.loads((source / "status.json").read_text(encoding="utf-8"))
        if status.get("status") != "completed":
            raise RuntimeError(f"V10 tail size {size} is not completed")
        io_spec = json.loads((source / "onnx_io_spec.json").read_text(encoding="utf-8"))
        feature_order = io_spec.get("feature_order", {})
        if feature_order.get("x_vars") != X_FEATURE_ORDER:
            raise RuntimeError(f"V10 x feature order mismatch for size {size}")
        if feature_order.get("xi_vars") != XI_FEATURE_ORDER:
            raise RuntimeError(f"V10 xi feature order mismatch for size {size}")
        x_hashes[size] = sha256(source / "x_set_scaler.pkl")
        xi_hashes[size] = sha256(source / "xi_set_scaler.pkl")
        checkpoint_hashes[size] = sha256(source / "best_model.pth")
        config_hashes[size] = sha256(source / "config.json")
        output_hashes[size] = sha256(source / "output_scaler.pkl")
        output_scalers[size] = joblib.load(source / "output_scaler.pkl")
    if len(set(x_hashes.values())) != 1 or len(set(xi_hashes.values())) != 1:
        raise RuntimeError("V10 shared model does not have identical input scalers across sizes")
    if len(set(checkpoint_hashes.values())) != 1:
        raise RuntimeError("V10 shared model checkpoint hashes differ across sizes")
    source80 = warm_root / "size_80" / "recall_listwise_tail"
    x_scaler = joblib.load(source80 / "x_set_scaler.pkl")
    xi_scaler = joblib.load(source80 / "xi_set_scaler.pkl")
    if len(np.asarray(x_scaler.min_)) != 8 or len(np.asarray(xi_scaler.min_)) != 8:
        raise RuntimeError("V10 input scalers are not eight-dimensional")
    return x_scaler, xi_scaler, output_scalers, {
        "x_scaler_sha256": next(iter(x_hashes.values())),
        "xi_scaler_sha256": next(iter(xi_hashes.values())),
        "shared_checkpoint_sha256": next(iter(checkpoint_hashes.values())),
        "config_sha256_by_size": {str(k): v for k, v in config_hashes.items()},
        "output_scaler_sha256_by_size": {str(k): v for k, v in output_hashes.items()},
    }


def prepare_data(data_root: Path, warm_root: Path, seed: int) -> dict[str, Any]:
    raw = v11.load_safe_numeric(data_root)
    draw_groups, draw_audit = reconstruct_draw_groups(raw["decision_groups"])
    raw["decision_groups"] = draw_groups
    raw = project_official_features(raw, data_root)

    train_indices, val_indices = base.grouped_stratified_split(
        raw["sample_sizes"], raw["instance_groups"], 0.8, seed
    )
    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)
    train_instances = {raw["instance_groups"][int(i)] for i in train_indices}
    val_instances = {raw["instance_groups"][int(i)] for i in val_indices}
    if train_instances.intersection(val_instances):
        raise RuntimeError("V12 complete-instance split leaked instances")
    if (len(train_instances), len(val_instances)) != (399, 101):
        raise RuntimeError(
            f"Expected 399/101 complete instances, found {len(train_instances)}/{len(val_instances)}"
        )

    train_group_counts = Counter(raw["decision_groups"][int(i)] for i in train_indices)
    val_group_counts = Counter(raw["decision_groups"][int(i)] for i in val_indices)
    if set(train_group_counts.values()) != {50} or set(val_group_counts.values()) != {50}:
        raise RuntimeError("V12 split did not preserve exact 50-scenario draws")
    if (len(train_group_counts), len(val_group_counts)) != (3_990, 1_010):
        raise RuntimeError("V12 split did not recover the expected 3,990/1,010 draw groups")
    if set(train_group_counts).intersection(val_group_counts):
        raise RuntimeError("V12 complete-instance split leaked decision draws")

    x_scaler, xi_scaler, output_scalers, scaler_manifest = load_frozen_scalers(warm_root)
    base.scale_samples_in_place(raw["x_samples"], x_scaler, preserve_cols=[0])
    base.scale_samples_in_place(raw["xi_samples"], xi_scaler)
    sizes_array = np.asarray(raw["sample_sizes"], dtype=np.int64)
    targets_scaled = np.empty_like(np.asarray(raw["targets"], dtype=np.float32))
    for size in SIZES:
        selection = np.where(sizes_array == size)[0]
        targets_scaled[selection] = output_scalers[size].transform(raw["targets"][selection]).astype(
            np.float32
        )

    group_members: defaultdict[str, list[int]] = defaultdict(list)
    for sample_index, name in enumerate(raw["decision_groups"]):
        group_members[name].append(sample_index)
    for name, members in group_members.items():
        if len(members) != 50:
            raise RuntimeError(f"Recovered group {name} does not have 50 scenarios")
        first = members[0]
        if len({int(sizes_array[index]) for index in members}) != 1:
            raise RuntimeError(f"Recovered group {name} mixes item sizes")
        if any(not np.array_equal(raw["x_samples"][first], raw["x_samples"][index]) for index in members[1:]):
            raise RuntimeError(f"Recovered group {name} mixes first-stage decisions")

    def split_size_counts(indices: np.ndarray) -> dict[str, int]:
        return {
            str(size): len({raw["decision_groups"][int(i)] for i in indices if sizes_array[int(i)] == size})
            for size in SIZES
        }

    return {
        **raw,
        "targets_scaled": targets_scaled,
        "sizes_array": sizes_array,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "output_scalers": output_scalers,
        "scaler_manifest": scaler_manifest,
        "preflight": {
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(val_indices)),
            "train_instances": len(train_instances),
            "validation_instances": len(val_instances),
            "instance_overlap": 0,
            "train_draw_groups": len(train_group_counts),
            "validation_draw_groups": len(val_group_counts),
            "draw_group_overlap": 0,
            "train_draw_groups_by_size": split_size_counts(train_indices),
            "validation_draw_groups_by_size": split_size_counts(val_indices),
            "draw_reconstruction": draw_audit,
            "feature_order": {"x": X_FEATURE_ORDER, "xi": XI_FEATURE_ORDER},
            "scalers": scaler_manifest,
            "split_policy": "deterministic 80/20 complete-instance split; seed 20260901 by default",
        },
    }


class GroupedSizeDataset(Dataset):
    def __init__(
        self,
        x_samples: list[np.ndarray],
        xi_samples: list[np.ndarray],
        targets: np.ndarray,
        sizes: np.ndarray,
        indices: np.ndarray,
        decision_groups: list[str],
    ) -> None:
        self.x_samples = x_samples
        self.xi_samples = xi_samples
        self.targets = np.asarray(targets, dtype=np.float32)
        self.sizes_all = np.asarray(sizes, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        local_names = [decision_groups[int(index)] for index in self.indices]
        name_to_id = {name: group_id for group_id, name in enumerate(sorted(set(local_names)))}
        self.group_ids = np.asarray([name_to_id[name] for name in local_names], dtype=np.int64)
        self.sizes = self.sizes_all[self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        sample_index = int(self.indices[local_index])
        return (
            self.x_samples[sample_index],
            self.xi_samples[sample_index],
            self.targets[sample_index],
            int(self.group_ids[local_index]),
            int(self.sizes[local_index]),
        )


def collate_grouped_size_batch(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]],
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
    x_list, xi_list, targets, groups, sizes = zip(*batch)
    features, target_tensor = base.collate_deepset_batch(
        [
            (x_value, xi_value, target)
            for x_value, xi_value, target in zip(x_list, xi_list, targets)
        ]
    )
    return (
        features,
        target_tensor,
        torch.tensor(groups, dtype=torch.long),
        torch.tensor(sizes, dtype=torch.long),
    )


class SizeBalancedGroupBatchSampler(Sampler[list[int]]):
    """Emit each exact 50-scenario draw once, balanced across item sizes."""

    def __init__(
        self,
        dataset: GroupedSizeDataset,
        groups_per_batch: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.groups_per_batch = int(groups_per_batch)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        grouped: defaultdict[int, list[int]] = defaultdict(list)
        for local_index, group_id in enumerate(dataset.group_ids.tolist()):
            grouped[int(group_id)].append(local_index)
        if not grouped:
            raise ValueError("No decision groups were constructed")
        self.grouped = dict(grouped)
        self.group_size: dict[int, int] = {}
        self.by_size: defaultdict[int, list[int]] = defaultdict(list)
        for group_id, members in self.grouped.items():
            if len(members) != 50:
                raise RuntimeError(f"Group {group_id} has {len(members)} rather than 50 rows")
            sizes = {int(dataset.sizes[index]) for index in members}
            if len(sizes) != 1:
                raise RuntimeError(f"Group {group_id} mixes sizes: {sizes}")
            size = next(iter(sizes))
            self.group_size[group_id] = size
            self.by_size[size].append(group_id)
        if sorted(self.by_size) != SIZES:
            raise RuntimeError(f"Sampler lacks one or more sizes: {sorted(self.by_size)}")
        if self.groups_per_batch < 1:
            raise ValueError("groups_per_batch must be positive")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.grouped) / self.groups_per_batch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        queues: dict[int, list[int]] = {}
        for size in SIZES:
            values = list(self.by_size[size])
            if self.shuffle:
                rng.shuffle(values)
            queues[size] = values
        positions = {size: 0 for size in SIZES}
        remaining = len(self.grouped)
        batch_index = 0
        extra_cursor = self.epoch % len(SIZES)

        def take(size: int) -> int | None:
            position = positions[size]
            if position >= len(queues[size]):
                return None
            positions[size] = position + 1
            return queues[size][position]

        while remaining:
            chosen: list[int] = []
            rotated = SIZES[batch_index % len(SIZES) :] + SIZES[: batch_index % len(SIZES)]
            for size in rotated:
                if len(chosen) >= self.groups_per_batch:
                    break
                group_id = take(size)
                if group_id is not None:
                    chosen.append(group_id)
            while len(chosen) < self.groups_per_batch and len(chosen) < remaining:
                progress = False
                for offset in range(len(SIZES)):
                    size = SIZES[(extra_cursor + offset) % len(SIZES)]
                    group_id = take(size)
                    if group_id is not None:
                        chosen.append(group_id)
                        extra_cursor = (extra_cursor + offset + 1) % len(SIZES)
                        progress = True
                        break
                if not progress:
                    break
            if not chosen:
                raise RuntimeError("Size-balanced sampler stalled before consuming all groups")
            members: list[int] = []
            for group_id in chosen:
                members.extend(self.grouped[group_id])
            if self.shuffle:
                rng.shuffle(members)
            remaining -= len(chosen)
            batch_index += 1
            yield members


def build_loaders(
    data: dict[str, Any], batch_size: int, seed: int
) -> tuple[DataLoader, SizeBalancedGroupBatchSampler, DataLoader]:
    if batch_size % 50:
        raise ValueError("V12 batch size must be divisible by 50")
    groups_per_batch = batch_size // 50
    train_dataset = GroupedSizeDataset(
        data["x_samples"],
        data["xi_samples"],
        data["targets_scaled"],
        data["sizes_array"],
        data["train_indices"],
        data["decision_groups"],
    )
    val_dataset = GroupedSizeDataset(
        data["x_samples"],
        data["xi_samples"],
        data["targets_scaled"],
        data["sizes_array"],
        data["val_indices"],
        data["decision_groups"],
    )
    train_sampler = SizeBalancedGroupBatchSampler(
        train_dataset, groups_per_batch=groups_per_batch, seed=seed, shuffle=True
    )
    val_sampler = SizeBalancedGroupBatchSampler(
        val_dataset, groups_per_batch=groups_per_batch, seed=seed + 991, shuffle=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_grouped_size_batch,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collate_grouped_size_batch,
        num_workers=0,
    )
    return train_loader, train_sampler, val_loader


def compute_exact_group_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    group_ids: torch.Tensor,
    loss_cfg: dict[str, float | str],
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)
    mse = torch.mean(torch.square(predictions - targets))
    pairwise_terms: list[torch.Tensor] = []
    expected_terms: list[torch.Tensor] = []
    pair_count = 0
    use_pairwise = float(loss_cfg["pairwise_coefficient"]) > 0.0
    use_expected = float(loss_cfg["expected_regret_coefficient"]) > 0.0
    if use_pairwise or use_expected:
        for group_id in torch.unique(group_ids):
            index = torch.where(group_ids == group_id)[0]
            if index.numel() != 50:
                raise RuntimeError(f"Ranking loss received incomplete group of {index.numel()} rows")
            group_targets = targets[index]
            group_predictions = predictions[index]
            span = (torch.max(group_targets) - torch.min(group_targets)).detach().clamp_min(1e-8)
            if use_pairwise:
                pairs = torch.triu_indices(50, 50, offset=1, device=index.device)
                target_difference = group_targets[pairs[0]] - group_targets[pairs[1]]
                usable = torch.abs(target_difference) > 1e-7
                if torch.any(usable):
                    direction = torch.sign(target_difference[usable]).detach()
                    gap_weight = (torch.abs(target_difference[usable]).detach() / span).clamp_min(1e-8)
                    predicted_difference = (
                        group_predictions[pairs[0][usable]] - group_predictions[pairs[1][usable]]
                    )
                    penalties = F.softplus(-direction * predicted_difference / temperature)
                    pairwise_terms.append(torch.sum(gap_weight * penalties) / torch.sum(gap_weight))
                    pair_count += int(usable.sum().item())
            if use_expected:
                probabilities = torch.softmax(group_predictions / temperature, dim=0)
                normalized_regret = (torch.max(group_targets).detach() - group_targets) / span
                expected_terms.append(torch.sum(probabilities * normalized_regret))

    pairwise = torch.stack(pairwise_terms).mean() if pairwise_terms else predictions.new_tensor(0.0)
    expected = torch.stack(expected_terms).mean() if expected_terms else predictions.new_tensor(0.0)
    total = (
        mse
        + float(loss_cfg["pairwise_coefficient"]) * pairwise
        + float(loss_cfg["expected_regret_coefficient"]) * expected
    )
    return total, {
        "mse": float(mse.detach().item()),
        "pairwise_raw": float(pairwise.detach().item()),
        "expected_regret_raw": float(expected.detach().item()),
        "pair_count": pair_count,
    }


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_scalers: dict[int, Any],
    loss_cfg: dict[str, float | str],
    temperature: float,
    tail_quantile: float,
) -> dict[str, float | int]:
    model.eval()
    prediction_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    size_parts: list[np.ndarray] = []
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for (x_vars, xi_vars, x_mask, xi_mask), targets, group_ids, sizes in loader:
            predictions = model(
                x_vars.to(device), xi_vars.to(device), x_mask.to(device), xi_mask.to(device)
            )
            targets_device = targets.to(device)
            groups_device = group_ids.to(device)
            loss, _ = compute_exact_group_loss(
                predictions, targets_device, groups_device, loss_cfg, temperature
            )
            count = int(targets.shape[0])
            loss_sum += float(loss.item()) * count
            sample_count += count
            prediction_parts.append(predictions.detach().cpu().numpy().reshape(-1))
            target_parts.append(targets.detach().cpu().numpy().reshape(-1))
            group_parts.append(group_ids.numpy().reshape(-1))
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

    regrets: list[float] = []
    recalls: list[float] = []
    correlations: list[float] = []
    tail_errors: list[float] = []
    tail_under: list[float] = []
    for group_id in np.unique(groups):
        selection = groups == group_id
        exact = targets_original[selection]
        predicted = predictions_original[selection]
        if len(exact) != 50:
            raise RuntimeError(f"Evaluation assembled an incomplete group of {len(exact)} rows")
        exact_best = int(np.argmax(exact))
        predicted_best = int(np.argmax(predicted))
        span = max(float(np.max(exact) - np.min(exact)), 1e-8)
        regrets.append(float((exact[exact_best] - exact[predicted_best]) / span))
        recalls.append(float(exact_best in np.argsort(predicted)[-5:]))
        exact_ranks = runner.rankdata(exact)
        predicted_ranks = runner.rankdata(predicted)
        if np.std(exact_ranks) > 0 and np.std(predicted_ranks) > 0:
            correlations.append(float(np.corrcoef(exact_ranks, predicted_ranks)[0, 1]))
        threshold = float(np.quantile(exact, tail_quantile))
        tail = exact >= threshold
        tail_errors.extend(np.abs(predicted[tail] - exact[tail]).tolist())
        tail_under.extend((predicted[tail] < exact[tail]).astype(float).tolist())

    scaled_difference = predictions_scaled - targets_scaled
    original_difference = predictions_original - targets_original
    return {
        "composite_loss": loss_sum / max(sample_count, 1),
        "scaled_mse": float(np.mean(np.square(scaled_difference))),
        "scaled_mae": float(np.mean(np.abs(scaled_difference))),
        "original_mse": float(np.mean(np.square(original_difference))),
        "original_mae": float(np.mean(np.abs(original_difference))),
        "normalized_top1_adversarial_regret": float(np.mean(regrets)),
        "recall_at_5": float(np.mean(recalls)),
        "spearman": float(np.mean(correlations)),
        "top_tail_mae": float(np.mean(tail_errors)),
        "top_tail_underprediction_rate": float(np.mean(tail_under)),
        "decision_group_count": len(regrets),
        "sample_count": sample_count,
    }


def model_selection_key(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(metrics["normalized_top1_adversarial_regret"]),
        -float(metrics["recall_at_5"]),
        float(metrics["scaled_mse"]),
    )


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def validated_completed_status(
    args: argparse.Namespace, ablation: str, contract_hash: str
) -> dict[str, Any] | None:
    shared_status_path = args.output_root / "shared" / ablation / "status.json"
    if not shared_status_path.is_file():
        return None
    shared_status = json.loads(shared_status_path.read_text(encoding="utf-8"))
    if shared_status.get("status") != "completed":
        return None
    if shared_status.get("contract_hash") != contract_hash:
        raise RuntimeError(f"Completed shared status has a stale contract for {ablation}")
    checkpoint_hashes: list[str] = []
    for size in SIZES:
        artifact_dir = args.output_root / f"size_{size}" / ablation
        required = [
            artifact_dir / "status.json",
            artifact_dir / "architecture_selection_summary.json",
            artifact_dir / "best_model.pth",
            artifact_dir / "model.onnx",
            artifact_dir / "onnx_io_spec.json",
            artifact_dir / "config.json",
            artifact_dir / "metrics.json",
            artifact_dir / "x_set_scaler.pkl",
            artifact_dir / "xi_set_scaler.pkl",
            artifact_dir / "output_scaler.pkl",
        ]
        if any(not path.is_file() for path in required):
            return None
        status = json.loads((artifact_dir / "status.json").read_text(encoding="utf-8"))
        architecture = json.loads(
            (artifact_dir / "architecture_selection_summary.json").read_text(encoding="utf-8")
        )
        if status.get("status") != "completed":
            return None
        if status.get("contract_hash") != contract_hash or architecture.get("contract_hash") != contract_hash:
            raise RuntimeError(f"Completed size {size} has a stale contract for {ablation}")
        for scaler_name in ("x_set_scaler.pkl", "xi_set_scaler.pkl", "output_scaler.pkl"):
            warm_path = (
                args.warm_root / f"size_{size}" / "recall_listwise_tail" / scaler_name
            )
            if sha256(warm_path) != sha256(artifact_dir / scaler_name):
                raise RuntimeError(f"Completed V12 {scaler_name} hash mismatch for size {size}")
        checkpoint_hash = sha256(artifact_dir / "best_model.pth")
        if architecture.get("selected_checkpoint_sha256") != checkpoint_hash:
            raise RuntimeError(f"Completed V12 checkpoint hash mismatch for size {size}")
        checkpoint_hashes.append(checkpoint_hash)
    if len(set(checkpoint_hashes)) != 1:
        raise RuntimeError(f"Completed shared V12 checkpoints differ for {ablation}")
    return shared_status


def train_one_ablation(
    args: argparse.Namespace,
    data: dict[str, Any],
    train_loader: DataLoader,
    train_sampler: SizeBalancedGroupBatchSampler,
    val_loader: DataLoader,
    model_config: dict[str, Any],
    device: torch.device,
    ablation: str,
    contract_hash: str,
) -> dict[str, Any]:
    loss_cfg = ABLATIONS[ablation]
    shared_dir = args.output_root / "shared" / ablation
    shared_dir.mkdir(parents=True, exist_ok=True)
    status_path = shared_dir / "status.json"
    checkpoint_path = shared_dir / "checkpoint.pt"
    log_path = shared_dir / "training.log"
    warm_state_path = (
        args.warm_root / "size_80" / "recall_listwise_tail" / "best_model.pth"
    )

    if args.resume:
        existing = validated_completed_status(args, ablation, contract_hash)
        if existing is not None:
            print(f"[V12 SKIP] completed ablation={ablation}", flush=True)
            return existing

    runner.set_seed(args.seed + 10_000 * (list(ABLATIONS).index(ablation) + 1))
    model = runner.build_model(model_config, warm_state_path).to(device)
    warm_metrics = evaluate_model(
        model,
        val_loader,
        device,
        data["output_scalers"],
        loss_cfg,
        args.rank_temperature,
        args.tail_quantile,
    )
    maximum_scaled_mse = float(warm_metrics["scaled_mse"]) * args.mse_cap_ratio
    best_metrics = copy.deepcopy(warm_metrics)
    best_state = cpu_state_dict(model)
    best_epoch = 0
    best_key = model_selection_key(best_metrics)
    train_losses: list[float] = []
    val_losses: list[float] = []
    validation_history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "eligible_under_mse_cap": True,
            "selected": True,
            **warm_metrics,
        }
    ]
    stale_epochs = 0
    start_epoch = 1
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(2, args.patience // 3),
        min_lr=1e-7,
    )

    if args.resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("contract_hash") != contract_hash:
            raise RuntimeError(f"Resume contract mismatch for {ablation}")
        if checkpoint.get("ablation") != ablation:
            raise RuntimeError(f"Resume ablation mismatch for {ablation}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in checkpoint["best_state"].items()
        }
        best_metrics = checkpoint["best_metrics"]
        best_epoch = int(checkpoint["best_epoch"])
        best_key = model_selection_key(best_metrics)
        train_losses = [float(value) for value in checkpoint["train_losses"]]
        val_losses = [float(value) for value in checkpoint["val_losses"]]
        validation_history = checkpoint["validation_history"]
        stale_epochs = int(checkpoint["stale_epochs"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if checkpoint.get("training_finished"):
            start_epoch = args.epochs + 1
        print(f"[V12 RESUME] ablation={ablation} epoch={start_epoch}", flush=True)

    started = time.perf_counter()
    write_json(
        status_path,
        {
            "status": "running",
            "ablation": ablation,
            "started_or_resumed_utc": utc_now(),
            "contract_hash": contract_hash,
            "warm_validation": warm_metrics,
            "maximum_eligible_scaled_mse": maximum_scaled_mse,
            "next_epoch": start_epoch,
        },
    )
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        for epoch in range(start_epoch, args.epochs + 1):
            train_sampler.set_epoch(epoch)
            model.train()
            running_loss = 0.0
            running_samples = 0
            for (x_vars, xi_vars, x_mask, xi_mask), targets, group_ids, _sizes in train_loader:
                optimizer.zero_grad(set_to_none=True)
                predictions = model(
                    x_vars.to(device),
                    xi_vars.to(device),
                    x_mask.to(device),
                    xi_mask.to(device),
                )
                targets_device = targets.to(device)
                groups_device = group_ids.to(device)
                loss, _ = compute_exact_group_loss(
                    predictions,
                    targets_device,
                    groups_device,
                    loss_cfg,
                    args.rank_temperature,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                optimizer.step()
                count = int(targets.shape[0])
                running_loss += float(loss.item()) * count
                running_samples += count
            train_loss = running_loss / max(running_samples, 1)
            metrics = evaluate_model(
                model,
                val_loader,
                device,
                data["output_scalers"],
                loss_cfg,
                args.rank_temperature,
                args.tail_quantile,
            )
            train_losses.append(train_loss)
            val_losses.append(float(metrics["composite_loss"]))
            eligible = float(metrics["scaled_mse"]) <= maximum_scaled_mse
            key = model_selection_key(metrics)
            selected = bool(eligible and key < best_key)
            if selected:
                best_key = key
                best_metrics = copy.deepcopy(metrics)
                best_state = cpu_state_dict(model)
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
            scheduler_score = float(metrics["normalized_top1_adversarial_regret"])
            if not eligible:
                scheduler_score += 1.0 + max(
                    0.0, float(metrics["scaled_mse"]) / maximum_scaled_mse - 1.0
                )
            scheduler.step(scheduler_score)
            validation_history.append(
                {
                    "epoch": epoch,
                    "eligible_under_mse_cap": eligible,
                    "selected": selected,
                    **metrics,
                }
            )
            message = (
                f"epoch={epoch}/{args.epochs} train={train_loss:.8f} "
                f"val={metrics['composite_loss']:.8f} "
                f"regret={metrics['normalized_top1_adversarial_regret']:.6f} "
                f"recall5={metrics['recall_at_5']:.6f} "
                f"scaled_mse={metrics['scaled_mse']:.8f} eligible={eligible} "
                f"selected={selected} best_epoch={best_epoch} "
                f"lr={optimizer.param_groups[0]['lr']:.3e} stale={stale_epochs}"
            )
            print(f"[V12 {ablation}] {message}", flush=True)
            log.write(f"[{utc_now()}] {message}\n")
            stop_reason = (
                "early_stop"
                if stale_epochs >= args.patience
                else ("max_epochs" if epoch >= args.epochs else None)
            )
            checkpoint = {
                "schema_version": 1,
                "contract_hash": contract_hash,
                "ablation": ablation,
                "epoch": epoch,
                "model_state": cpu_state_dict(model),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_state": best_state,
                "best_metrics": best_metrics,
                "best_epoch": best_epoch,
                "warm_metrics": warm_metrics,
                "maximum_eligible_scaled_mse": maximum_scaled_mse,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "validation_history": validation_history,
                "stale_epochs": stale_epochs,
                "training_finished": stop_reason is not None,
                "stop_reason": stop_reason,
            }
            atomic_torch_save(checkpoint, checkpoint_path)
            write_json(
                status_path,
                {
                    "status": "running",
                    "ablation": ablation,
                    "updated_utc": utc_now(),
                    "contract_hash": contract_hash,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "stale_epochs": stale_epochs,
                    "best_validation": best_metrics,
                },
            )
            if stop_reason == "early_stop":
                log.write(f"[{utc_now()}] early_stop patience={args.patience}\n")
                break

    best_model = runner.build_model(model_config, warm_state_path)
    best_model.load_state_dict(best_state)
    final_metrics = evaluate_model(
        best_model.to(device),
        val_loader,
        device,
        data["output_scalers"],
        loss_cfg,
        args.rank_temperature,
        args.tail_quantile,
    )
    result = {
        "status": "trained",
        "ablation": ablation,
        "loss_configuration": loss_cfg,
        "warm_validation": warm_metrics,
        "maximum_eligible_scaled_mse": maximum_scaled_mse,
        "best_epoch": best_epoch,
        "epochs_completed": len(train_losses),
        "best_validation": final_metrics,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "validation_history": validation_history,
        "runtime_sec_this_invocation": time.perf_counter() - started,
        "trained_model": model.cpu(),
        "best_model": best_model.cpu(),
    }
    return result


def materialize_artifacts(
    args: argparse.Namespace,
    result: dict[str, Any],
    device: torch.device,
    contract_hash: str,
) -> dict[str, Any]:
    ablation = str(result["ablation"])
    artifact_records: list[dict[str, Any]] = []
    for size in SIZES:
        warm_dir = args.warm_root / f"size_{size}" / "recall_listwise_tail"
        artifact_dir = args.output_root / f"size_{size}" / ablation
        artifact_dir.mkdir(parents=True, exist_ok=True)
        runner.copy_scalers(warm_dir, artifact_dir)
        for scaler_name in ("x_set_scaler.pkl", "xi_set_scaler.pkl", "output_scaler.pkl"):
            if sha256(warm_dir / scaler_name) != sha256(artifact_dir / scaler_name):
                raise RuntimeError(f"Copied {scaler_name} changed for size {size}")

        config = json.loads((warm_dir / "config.json").read_text(encoding="utf-8"))
        warm_hybrid_training = config.pop("hybrid_training", None)
        warm_ranktail_ablation = copy.deepcopy(config.get("ranktail_ablation"))
        config["device"] = device
        config["data_root"] = str(args.data_root)
        config["artifact_dir"] = str(artifact_dir)
        config["experiment_group"] = "deepset_v10tail_original_v12"
        config["run_tag"] = args.output_root.name
        config["split_strategy"] = "complete_instance_group"
        config["nn_params"]["max_items"] = size
        config["selected_architecture"] = {
            "name": "frozen_v10_wider48_relu",
            "requires_new_milp_hardcode": False,
            "architecture_changed": False,
            "milp_embedding_equivalence_inherited": True,
        }
        config["training_params"].update(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "optimizer": "adamw",
                "weight_decay": args.weight_decay,
                "grad_clip_norm": args.grad_clip_norm,
                "loss": ablation,
            }
        )
        config["joint_shared_training"] = {
            "enabled": True,
            "sizes": SIZES,
            "one_checkpoint_for_all_sizes": True,
            "same_shared_weights_all_sizes": True,
            "fine_tune_source": "official Neur2RO safe_numeric_v1 exact rows",
            "complete_instance_train_count": 399,
            "complete_instance_validation_count": 101,
        }
        config["training_data_compatibility"] = {
            "feature_order": {"x": X_FEATURE_ORDER, "xi": XI_FEATURE_ORDER},
            "gamma_feature_retained": True,
            "frozen_v10_input_and_per_size_output_scalers": True,
            "benchmark_or_neur2ro_result_outputs_used": False,
        }
        config["warm_start_provenance"] = {
            "source_experiment_group": "deepset_joint_hybrid_v10",
            "source_artifact_dir": str(warm_dir),
            "source_config_sha256": sha256(warm_dir / "config.json"),
            "source_checkpoint_sha256": sha256(warm_dir / "best_model.pth"),
            "source_x_scaler_sha256": sha256(warm_dir / "x_set_scaler.pkl"),
            "source_xi_scaler_sha256": sha256(warm_dir / "xi_set_scaler.pkl"),
            "source_output_scaler_sha256": sha256(warm_dir / "output_scaler.pkl"),
            "v10_hybrid_training": warm_hybrid_training,
            "v10_ranktail_ablation": warm_ranktail_ablation,
            "role": "initial weights and frozen scaling only; not current V12 data semantics",
        }
        config["ranktail_ablation"] = {
            "name": ablation,
            "loss_configuration": result["loss_configuration"],
            "rank_temperature": args.rank_temperature,
            "tail_quantile_for_reporting_only": args.tail_quantile,
            "decision_group_definition": "original draw identity recovered as stable 50-row chunks",
            "all_groups_once_per_epoch": True,
            "size_balanced_group_sampler": True,
            "warm_start_checkpoint": str(
                args.warm_root
                / "size_80"
                / "recall_listwise_tail"
                / "best_model.pth"
            ),
        }
        config["v12_exact_finetune"] = {
            "protocol": str(args.protocol),
            "contract_hash": contract_hash,
            "epoch_zero_warm_start_eligible": True,
            "mse_cap_ratio": args.mse_cap_ratio,
            "maximum_eligible_scaled_mse": result["maximum_eligible_scaled_mse"],
            "selected_epoch": result["best_epoch"],
            "architecture_changed": False,
            "positive_affine_calibration_applied": False,
            "canonical_protocol_compliant": args.canonical_protocol_compliant,
            "full_504_authorized_by_training": False,
        }
        metrics = {
            "schema_version": 1,
            "instance_size": size,
            "ablation": ablation,
            "same_shared_weights_all_sizes": True,
            "official_exact_data_finetune": True,
            "warm_validation": result["warm_validation"],
            "shared_complete_instance_validation": result["best_validation"],
            "selected_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"],
            "selection_mse_cap_ratio": args.mse_cap_ratio,
        }
        base.save_artifacts(
            model=result["trained_model"],
            best_model=result["best_model"],
            train_losses=result["train_losses"],
            val_losses=result["val_losses"],
            metrics_dict=metrics,
            config_dict=config,
            exp_dir=str(artifact_dir),
            max_items=size,
            logger=None,
        )
        required = [
            artifact_dir / "best_model.pth",
            artifact_dir / "model.onnx",
            artifact_dir / "onnx_io_spec.json",
            artifact_dir / "config.json",
            artifact_dir / "metrics.json",
            artifact_dir / "x_set_scaler.pkl",
            artifact_dir / "xi_set_scaler.pkl",
            artifact_dir / "output_scaler.pkl",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(f"V12 materialization incomplete for size {size}: {missing}")
        architecture_summary = {
            "selected_architecture": "frozen_v10_wider48_relu",
            "architecture_changed": False,
            "requires_new_milp_hardcode": False,
            "same_shared_weights_all_sizes": True,
            "contract_hash": contract_hash,
            "warm_checkpoint_sha256": sha256(
                args.warm_root
                / "size_80"
                / "recall_listwise_tail"
                / "best_model.pth"
            ),
            "selected_checkpoint_sha256": sha256(artifact_dir / "best_model.pth"),
        }
        write_json(artifact_dir / "architecture_selection_summary.json", architecture_summary)
        write_json(
            artifact_dir / "status.json",
            {
                "status": "completed",
                "finished_utc": utc_now(),
                "ablation": ablation,
                "size": size,
                "contract_hash": contract_hash,
            },
        )
        artifact_records.append(
            {
                "size": size,
                "artifact_dir": str(artifact_dir),
                "best_model_sha256": architecture_summary["selected_checkpoint_sha256"],
                "onnx_sha256": sha256(artifact_dir / "model.onnx"),
            }
        )
    if len({row["best_model_sha256"] for row in artifact_records}) != 1:
        raise RuntimeError("V12 shared checkpoint hashes differ across materialized sizes")
    return {
        "status": "completed",
        "ablation": ablation,
        "finished_utc": utc_now(),
        "contract_hash": contract_hash,
        "best_epoch": result["best_epoch"],
        "epochs_completed": result["epochs_completed"],
        "runtime_sec_this_invocation": result["runtime_sec_this_invocation"],
        "warm_validation": result["warm_validation"],
        "best_validation": result["best_validation"],
        "maximum_eligible_scaled_mse": result["maximum_eligible_scaled_mse"],
        "artifacts": artifact_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="V12 conservative fine-tune of V10 tail on exact official Neur2RO rows"
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--warm-root", type=Path, default=DEFAULT_WARM_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--ablations", default=",".join(ABLATIONS))
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--rank-temperature", type=float, default=0.05)
    parser.add_argument("--tail-quantile", type=float, default=0.8)
    parser.add_argument("--mse-cap-ratio", type=float, default=1.15)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.warm_root = args.warm_root.resolve()
    args.output_root = args.output_root.resolve()
    args.protocol = args.protocol.resolve()
    ablations = [value.strip() for value in args.ablations.split(",") if value.strip()]
    unknown = sorted(set(ablations).difference(ABLATIONS))
    if unknown:
        raise ValueError(f"Unknown V12 ablations: {unknown}")
    if not ablations:
        raise ValueError("At least one V12 ablation is required")
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("Epochs and patience must be positive")
    if args.batch_size % 50:
        raise ValueError("Batch size must be divisible by the exact group size 50")
    if not 0.0 < args.rank_temperature:
        raise ValueError("Rank temperature must be positive")
    if not 0.5 < args.tail_quantile < 1.0:
        raise ValueError("Tail quantile must lie between 0.5 and 1")
    if args.mse_cap_ratio < 1.0:
        raise ValueError("MSE cap ratio cannot be below the epoch-zero baseline")
    if not args.protocol.is_file():
        raise FileNotFoundError(f"Frozen V12 protocol is missing: {args.protocol}")
    args.canonical_protocol_compliant = bool(
        args.seed == 20260901
        and args.epochs <= 30
        and args.patience == 10
        and args.batch_size == 400
        and math.isclose(args.learning_rate, 1e-5, rel_tol=0.0, abs_tol=1e-15)
        and math.isclose(args.mse_cap_ratio, 1.15, rel_tol=0.0, abs_tol=1e-12)
        and {"exact_mse_conservative", "exact_gap_expected"}.issubset(ablations)
    )

    base.X_INPUT_FEATURE_ORDER = list(X_FEATURE_ORDER)
    base.XI_INPUT_FEATURE_ORDER = list(XI_FEATURE_ORDER)
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "run_manifest.json"
    if manifest_path.exists() and not args.resume:
        raise FileExistsError(f"V12 output exists; use --resume: {args.output_root}")

    corpus_audit_path = (
        EXPERIMENT_ROOT
        / "results"
        / "v12_data_contract_audit_20260831"
        / "corpus_overlap_grid_audit.json"
    )
    if not corpus_audit_path.is_file():
        raise FileNotFoundError(f"Required V12 corpus audit is missing: {corpus_audit_path}")
    corpus_audit = json.loads(corpus_audit_path.read_text(encoding="utf-8"))
    if str(corpus_audit.get("status", "")).lower() != "pass":
        raise RuntimeError("V12 corpus overlap/grid audit did not pass")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V12] device={device} data={args.data_root}", flush=True)
    data = prepare_data(args.data_root, args.warm_root, args.seed)
    warm_contract: dict[str, Any] = {}
    for size in SIZES:
        warm_dir = args.warm_root / f"size_{size}" / "recall_listwise_tail"
        warm_contract[str(size)] = {
            name: sha256(warm_dir / name)
            for name in (
                "config.json",
                "best_model.pth",
                "x_set_scaler.pkl",
                "xi_set_scaler.pkl",
                "output_scaler.pkl",
            )
        }
    contract_payload = {
        "schema_version": 1,
        "trainer_sha256": sha256(SCRIPT_PATH),
        "data_root": str(args.data_root),
        "safe_conversion_audit_sha256": sha256(args.data_root / "conversion_audit.json"),
        "safe_instance_catalog_sha256": sha256(args.data_root / "instances.npz"),
        "safe_row_chunks": data["chunk_manifest"],
        "corpus_audit_sha256": sha256(corpus_audit_path),
        "protocol_sha256": sha256(args.protocol),
        "warm_root": str(args.warm_root),
        "warm_artifacts": warm_contract,
        "feature_order": {"x": X_FEATURE_ORDER, "xi": XI_FEATURE_ORDER},
        "split_seed": args.seed,
        "ablations": {name: ABLATIONS[name] for name in ablations},
        "training": {
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip_norm": args.grad_clip_norm,
            "rank_temperature": args.rank_temperature,
            "tail_quantile": args.tail_quantile,
            "mse_cap_ratio": args.mse_cap_ratio,
            "canonical_protocol_compliant": args.canonical_protocol_compliant,
        },
        "gate_eligible_ablations": ["exact_mse_conservative", "exact_gap_expected"],
        "exploratory_ablations": [
            name for name in ablations if name not in {"exact_mse_conservative", "exact_gap_expected"}
        ],
    }
    contract_hash = json_hash(contract_payload)
    manifest = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "experiment": "knapsack_v12_v10tail_exact_official_finetune",
        "purpose": "benchmark-matched exact-corpus transfer learning with regret-aligned ranking",
        "contract_hash": contract_hash,
        "contract": contract_payload,
        "output_root": str(args.output_root),
        "protocol": str(args.protocol),
        "corpus_audit": str(corpus_audit_path),
        "preflight": data["preflight"],
        "source_conversion": data["conversion_audit"]["source"],
        "benchmark_or_neur2ro_result_outputs_used_for_training_or_selection": False,
        "benchmark_504_outputs_read": False,
        "full_504_authorized": False,
        "solver_launch_policy": "dual offline gate, then worst-three matched-pricing gate",
    }
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("contract_hash") != contract_hash:
            summary_path = args.output_root / "summary.json"
            old_summary = (
                json.loads(summary_path.read_text(encoding="utf-8"))
                if summary_path.is_file()
                else {}
            )
            no_training_started = not (args.output_root / "shared").exists()
            if old_summary.get("status") == "preflight_only" and no_training_started:
                write_json(manifest_path, manifest)
            else:
                raise RuntimeError("Existing V12 manifest contract differs from this invocation")
    else:
        write_json(manifest_path, manifest)
    write_json(
        args.output_root / "preflight.json",
        {
            "status": "pass",
            "created_utc": utc_now(),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "contract_hash": contract_hash,
            **data["preflight"],
        },
    )
    if args.preflight_only:
        write_json(
            args.output_root / "summary.json",
            {
                "status": "preflight_only",
                "finished_utc": utc_now(),
                "contract_hash": contract_hash,
                "records": [],
            },
        )
        print("[V12 PREFLIGHT OK]", flush=True)
        return 0

    train_loader, train_sampler, val_loader = build_loaders(data, args.batch_size, args.seed)
    model_config_path = (
        args.warm_root / "size_80" / "recall_listwise_tail" / "config.json"
    )
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    if (
        int(model_config["nn_params"]["x_in_dim"]) != 8
        or int(model_config["nn_params"]["xi_in_dim"]) != 8
    ):
        raise RuntimeError("V10 tail warm checkpoint does not use the eight-feature contract")

    records: list[dict[str, Any]] = []
    for ablation in ablations:
        trained = train_one_ablation(
            args,
            data,
            train_loader,
            train_sampler,
            val_loader,
            model_config,
            device,
            ablation,
            contract_hash,
        )
        if trained.get("status") == "completed":
            completed = trained
        else:
            completed = materialize_artifacts(args, trained, device, contract_hash)
            write_json(args.output_root / "shared" / ablation / "status.json", completed)
            del trained["trained_model"], trained["best_model"]
        records.append(completed)
        write_json(
            args.output_root / "summary.json",
            {
                "status": "running",
                "updated_utc": utc_now(),
                "contract_hash": contract_hash,
                "expected_ablations": ablations,
                "records": records,
            },
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(
        args.output_root / "summary.json",
        {
            "status": "completed",
            "finished_utc": utc_now(),
            "contract_hash": contract_hash,
            "expected_ablations": ablations,
            "records": records,
            "solver_or_504_launched": False,
        },
    )
    print(f"[V12 OK] training complete root={args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
