from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capital_budgeting.ml_features import sha256  # noqa: E402
from capital_budgeting.model import Architecture, CapitalBudgetingDeepSet  # noqa: E402


SCENARIOS_PER_DECISION = 50
PAIRWISE_COEFFICIENT = 0.075
EXPECTED_REGRET_COEFFICIENT = 0.175
MSE_CAP_RATIO = 1.15


def load_base_trainer() -> Any:
    path = ROOT / "scripts" / "03_train_deepset.py"
    spec = importlib.util.spec_from_file_location("capital_base_deepset_trainer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decision_group_ids(data_run: Path) -> np.ndarray:
    manifest = json.loads((data_run / "manifest.json").read_text(encoding="utf-8"))
    parts: list[np.ndarray] = []
    offset = 0
    expected_scenarios = np.arange(SCENARIOS_PER_DECISION, dtype=np.int64)
    for size in [int(value) for value in manifest["sizes"]]:
        with np.load(data_run / f"size_{size}.npz", allow_pickle=False) as data:
            feasible = np.asarray(data["feasible"], dtype=bool)
            if not np.all(feasible):
                raise RuntimeError(
                    "V18 rank fine-tuning requires complete exact 50-scenario groups; "
                    f"size {size} contains infeasible/filtered rows"
                )
            scenarios = np.asarray(data["scenario_index"], dtype=np.int64)
            if len(scenarios) % SCENARIOS_PER_DECISION:
                raise RuntimeError(f"Size {size} row count is not divisible by 50")
            reshaped = scenarios.reshape(-1, SCENARIOS_PER_DECISION)
            if not np.all(reshaped == expected_scenarios[None, :]):
                raise RuntimeError(f"Size {size} does not preserve exact scenario order 0..49")
            count = reshaped.shape[0]
            parts.append(
                np.repeat(
                    np.arange(offset, offset + count, dtype=np.int64),
                    SCENARIOS_PER_DECISION,
                )
            )
            offset += count
    groups = np.concatenate(parts)
    if not np.array_equal(
        groups,
        np.repeat(
            np.arange(len(groups) // SCENARIOS_PER_DECISION, dtype=np.int64),
            SCENARIOS_PER_DECISION,
        ),
    ):
        raise RuntimeError("Decision groups are not contiguous exact 50-row blocks")
    return groups


def split_groups(indices: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    groups = np.unique(group_ids[indices])
    membership = np.zeros(len(group_ids), dtype=bool)
    membership[indices] = True
    for group in groups:
        members = np.arange(
            int(group) * SCENARIOS_PER_DECISION,
            (int(group) + 1) * SCENARIOS_PER_DECISION,
        )
        if not np.all(membership[members]):
            raise RuntimeError(f"Split contains incomplete decision group {group}")
    return groups


def group_members(groups: np.ndarray) -> np.ndarray:
    starts = groups[:, None] * SCENARIOS_PER_DECISION
    return starts + np.arange(SCENARIOS_PER_DECISION, dtype=np.int64)[None, :]


def scaleaware_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    sizes: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise RuntimeError("Ranking batches must have shape (groups, 50)")
    centered = prediction - prediction.mean(dim=1, keepdim=True)
    standardized = centered / torch.sqrt(
        torch.mean(torch.square(centered), dim=1, keepdim=True) + 1e-8
    )
    target_difference = target[:, :, None] - target[:, None, :]
    ordered = target_difference > 0
    span = target.max(dim=1).values - target.min(dim=1).values + 1e-8
    weights = target_difference / span[:, None, None]
    prediction_difference = standardized[:, :, None] - standardized[:, None, :]
    pair_terms = weights * F.softplus(-prediction_difference)
    pairwise_by_group = (pair_terms * ordered).sum(dim=(1, 2)) / ordered.sum(
        dim=(1, 2)
    ).clamp_min(1)
    probabilities = torch.softmax(standardized, dim=1)
    normalized_regret = (
        target.max(dim=1, keepdim=True).values - target
    ) / span[:, None]
    regret_by_group = torch.sum(probabilities * normalized_regret, dim=1)

    present_sizes = torch.unique(sizes)
    mse = torch.stack(
        [
            torch.mean(torch.square(prediction[sizes == size] - target[sizes == size]))
            for size in present_sizes
        ]
    ).mean()
    pairwise = torch.stack(
        [pairwise_by_group[sizes == size].mean() for size in present_sizes]
    ).mean()
    regret = torch.stack(
        [regret_by_group[sizes == size].mean() for size in present_sizes]
    ).mean()
    balanced_pairwise = pairwise * mse.detach() / (pairwise.detach() + 1e-12)
    balanced_regret = regret * mse.detach() / (regret.detach() + 1e-12)
    total = (
        mse
        + PAIRWISE_COEFFICIENT * balanced_pairwise
        + EXPECTED_REGRET_COEFFICIENT * balanced_regret
    )
    return total, {
        "mse_anchor": float(mse.detach().cpu()),
        "pairwise_raw": float(pairwise.detach().cpu()),
        "expected_regret_raw": float(regret.detach().cpu()),
    }


@torch.no_grad()
def evaluate(
    model: CapitalBudgetingDeepSet,
    x: np.ndarray,
    xi: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    groups: np.ndarray,
    scalers: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    predictions: list[np.ndarray] = []
    for start in range(0, len(indices), 4096):
        batch = indices[start : start + 4096]
        predictions.append(
            model(
                torch.from_numpy(x[batch]).to(device),
                torch.from_numpy(xi[batch]).to(device),
                torch.from_numpy(mask[batch]).to(device),
            )
            .cpu()
            .numpy()
        )
    predicted_scaled = np.concatenate(predictions)
    target_scaled = y[indices]
    sizes = rows["size"][indices]
    predicted_original = np.empty_like(predicted_scaled, dtype=np.float64)
    target_original = rows["loss"][indices].astype(np.float64)
    for size_text, limits in scalers["label_by_size"].items():
        selected = sizes == int(size_text)
        predicted_original[selected] = (
            predicted_scaled[selected] * (limits["max"] - limits["min"])
            + limits["min"]
        )

    local_by_row = np.full(len(rows["loss"]), -1, dtype=np.int64)
    local_by_row[indices] = np.arange(len(indices), dtype=np.int64)
    group_rows: list[dict[str, float | int]] = []
    for group in groups:
        members = np.arange(
            int(group) * SCENARIOS_PER_DECISION,
            (int(group) + 1) * SCENARIOS_PER_DECISION,
        )
        local = local_by_row[members]
        if np.any(local < 0):
            raise RuntimeError(f"Evaluation group {group} is incomplete")
        exact = target_original[local]
        predicted = predicted_original[local]
        size_values = np.unique(sizes[local])
        if len(size_values) != 1:
            raise RuntimeError(f"Evaluation group {group} mixes sizes")
        exact_best = int(np.argmax(exact))
        order = np.argsort(-predicted, kind="stable")
        span = max(float(exact.max() - exact.min()), 1e-8)
        group_rows.append(
            {
                "size": int(size_values[0]),
                "normalized_regret": float(
                    (exact[exact_best] - exact[order[0]]) / span
                ),
                "top1": float(order[0] == exact_best),
                "recall_at_5": float(exact_best in order[:5]),
            }
        )

    def block(row_selection: np.ndarray, group_selection: list[dict[str, Any]]) -> dict[str, Any]:
        scaled_error = predicted_scaled[row_selection] - target_scaled[row_selection]
        original_error = predicted_original[row_selection] - target_original[row_selection]
        return {
            "row_count": int(np.sum(row_selection)),
            "decision_group_count": len(group_selection),
            "scaled_mse": float(np.mean(np.square(scaled_error))),
            "original_mse": float(np.mean(np.square(original_error))),
            "original_mae": float(np.mean(np.abs(original_error))),
            "normalized_top1_adversarial_regret": float(
                np.mean([row["normalized_regret"] for row in group_selection])
            ),
            "top1_exact_worst_hit_rate": float(
                np.mean([row["top1"] for row in group_selection])
            ),
            "recall_at_5": float(
                np.mean([row["recall_at_5"] for row in group_selection])
            ),
        }

    metrics = block(np.ones(len(indices), dtype=bool), group_rows)
    metrics["by_size"] = {}
    for size in sorted(np.unique(sizes)):
        size_int = int(size)
        metrics["by_size"][str(size_int)] = block(
            sizes == size_int,
            [row for row in group_rows if int(row["size"]) == size_int],
        )
    return metrics


def mse_cap(candidate: dict[str, Any], warm: dict[str, Any]) -> dict[str, Any]:
    ratios = {
        "aggregate_scaled_mse": candidate["scaled_mse"] / warm["scaled_mse"],
        "aggregate_original_mse": candidate["original_mse"] / warm["original_mse"],
    }
    for size, values in candidate["by_size"].items():
        ratios[f"size_{size}_scaled_mse"] = (
            values["scaled_mse"] / warm["by_size"][size]["scaled_mse"]
        )
        ratios[f"size_{size}_original_mse"] = (
            values["original_mse"] / warm["by_size"][size]["original_mse"]
        )
    return {
        "cap_ratio": MSE_CAP_RATIO,
        "pass": all(value <= MSE_CAP_RATIO + 1e-12 for value in ratios.values()),
        "maximum_ratio": float(max(ratios.values())),
        "ratios": {key: float(value) for key, value in ratios.items()},
    }


def selection_key(metrics: dict[str, Any]) -> tuple[float, ...]:
    by_size = list(metrics["by_size"].values())
    return (
        max(value["normalized_top1_adversarial_regret"] for value in by_size),
        metrics["normalized_top1_adversarial_regret"],
        -min(value["recall_at_5"] for value in by_size),
        metrics["scaled_mse"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune the accepted capital DeepSet with the V18 scale-aware ranking loss."
    )
    parser.add_argument("--warm-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--group-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--seed", type=int, default=74001)
    args = parser.parse_args()

    warm_dir = args.warm_artifact_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite V18 artifact: {output_dir}")
    warm_config = json.loads((warm_dir / "config.json").read_text(encoding="utf-8"))
    warm_acceptance = json.loads(
        (warm_dir / "acceptance.json").read_text(encoding="utf-8")
    )
    if warm_acceptance.get("accepted") is not True:
        raise RuntimeError("Warm-start artifact is not accepted")
    if warm_config.get("prediction_target") != "negative_total_revenue":
        raise RuntimeError("Warm-start target is not negative_total_revenue")
    if warm_config.get("exact_feasibility_oracle") is not True:
        raise RuntimeError("Warm-start lacks exact feasibility provenance")

    data_run = Path(warm_config["data_run"]).resolve()
    base = load_base_trainer()
    rows = base.load_rows(data_run)
    train_idx, val_idx, test_idx = base.split_indices(rows, args.seed)
    scalers = json.loads((warm_dir / "scalers.json").read_text(encoding="utf-8"))
    x, xi, y = base.transform(rows, scalers)
    decision_groups = decision_group_ids(data_run)
    if len(decision_groups) != len(rows["loss"]):
        raise RuntimeError("Decision-group vector does not align with training rows")
    train_groups = split_groups(train_idx, decision_groups)
    val_groups = split_groups(val_idx, decision_groups)
    test_groups = split_groups(test_idx, decision_groups)

    architecture_data = json.loads(
        (warm_dir / "architecture.json").read_text(encoding="utf-8")
    )
    architecture = Architecture(
        x_item_dims=tuple(architecture_data["x_item_dims"]),
        x_post_dims=tuple(architecture_data["x_post_dims"]),
        xi_item_dims=tuple(architecture_data["xi_item_dims"]),
        xi_post_dims=tuple(architecture_data["xi_post_dims"]),
        value_dims=tuple(architecture_data["value_dims"]),
        aggregation=architecture_data["aggregation"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = CapitalBudgetingDeepSet(architecture).to(device)
    warm_state = torch.load(
        warm_dir / "best_model_state.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(warm_state, strict=True)

    warm_validation = evaluate(
        model, x, xi, rows["mask"], y, rows, val_idx, val_groups, scalers, device
    )
    best_state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    best_metrics = warm_validation
    best_epoch = 0
    best_key = selection_key(warm_validation)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = train_groups.copy()
        rng.shuffle(shuffled)
        totals: list[float] = []
        components: list[dict[str, float]] = []
        for start in range(0, len(shuffled), args.group_batch_size):
            selected_groups = shuffled[start : start + args.group_batch_size]
            members = group_members(selected_groups)
            flat = members.reshape(-1)
            group_sizes = torch.from_numpy(
                rows["size"][members[:, 0]].astype(np.int64)
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                torch.from_numpy(x[flat]).to(device),
                torch.from_numpy(xi[flat]).to(device),
                torch.from_numpy(rows["mask"][flat]).to(device),
            ).reshape(-1, SCENARIOS_PER_DECISION)
            target = torch.from_numpy(y[flat]).to(device).reshape(
                -1, SCENARIOS_PER_DECISION
            )
            loss, detail = scaleaware_loss(prediction, target, group_sizes)
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach().cpu()))
            components.append(detail)

        validation = evaluate(
            model, x, xi, rows["mask"], y, rows, val_idx, val_groups, scalers, device
        )
        cap = mse_cap(validation, warm_validation)
        key = selection_key(validation)
        record = {
            "epoch": epoch,
            "mean_training_loss": float(np.mean(totals)),
            "mean_mse_anchor": float(
                np.mean([value["mse_anchor"] for value in components])
            ),
            "mean_pairwise_raw": float(
                np.mean([value["pairwise_raw"] for value in components])
            ),
            "mean_expected_regret_raw": float(
                np.mean([value["expected_regret_raw"] for value in components])
            ),
            "validation": validation,
            "mse_cap": cap,
            "eligible": bool(cap["pass"]),
            "selection_key": list(key),
        }
        history.append(record)
        print(
            f"[epoch {epoch:02d}/{args.epochs}] "
            f"regret={validation['normalized_top1_adversarial_regret']:.6f} "
            f"recall5={validation['recall_at_5']:.6f} "
            f"mse_ratio={cap['maximum_ratio']:.6f} eligible={cap['pass']}",
            flush=True,
        )
        if cap["pass"] and key < best_key:
            best_key = key
            best_metrics = validation
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    model.load_state_dict(best_state, strict=True)
    selected_validation = evaluate(
        model, x, xi, rows["mask"], y, rows, val_idx, val_groups, scalers, device
    )
    selected_test = evaluate(
        model, x, xi, rows["mask"], y, rows, test_idx, test_groups, scalers, device
    )
    selected_cap = mse_cap(selected_validation, warm_validation)
    accepted = bool(selected_cap["pass"] and selection_key(selected_validation) <= selection_key(warm_validation))

    output_dir.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, output_dir / "best_model_state.pt")
    (output_dir / "architecture.json").write_text(
        json.dumps(asdict(architecture), indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "scalers.json").write_text(
        json.dumps(scalers, indent=2) + "\n", encoding="utf-8"
    )
    metrics = {
        "warm_start_validation": warm_validation,
        "selected_validation": selected_validation,
        "selected_test": selected_test,
        "selected_epoch": best_epoch,
        "selected_mse_cap": selected_cap,
        "ranking_improved_on_validation": (
            selection_key(selected_validation) < selection_key(warm_validation)
        ),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    config = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "capital_budgeting_v18_scaleaware_ranking_finetune",
        "warm_artifact_dir": str(warm_dir),
        "warm_model_sha256": sha256(warm_dir / "best_model_state.pt"),
        "data_run": str(data_run),
        "source_manifest_sha256": warm_config["source_manifest_sha256"],
        "prediction_target": "negative_total_revenue",
        "exact_feasibility_oracle": True,
        "milp_safe_modules": ["Linear", "ReLU"],
        "aggregation": "sum",
        "device": str(device),
        "epochs": args.epochs,
        "group_batch_size": args.group_batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "scenarios_per_decision": SCENARIOS_PER_DECISION,
        "loss": {
            "mse_anchor": 1.0,
            "balanced_pairwise": PAIRWISE_COEFFICIENT,
            "balanced_expected_regret": EXPECTED_REGRET_COEFFICIENT,
            "prediction_standardization": "within_exact_50_scenario_decision_group",
            "normalization": "detached_batchwise_match_to_mse",
        },
        "mse_cap_ratio": MSE_CAP_RATIO,
        "split_counts": {
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "train_decision_groups": int(len(train_groups)),
            "validation_decision_groups": int(len(val_groups)),
            "test_decision_groups": int(len(test_groups)),
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    acceptance = {
        "accepted": accepted,
        "source_manifest_sha256": warm_config["source_manifest_sha256"],
        "selected_epoch": best_epoch,
        "validation_mse_cap_passed": selected_cap["pass"],
        "ranking_selection_not_worse_than_warm": (
            selection_key(selected_validation) <= selection_key(warm_validation)
        ),
        "ranking_improved_on_validation": (
            selection_key(selected_validation) < selection_key(warm_validation)
        ),
        "test_was_not_used_for_selection": True,
    }
    (output_dir / "acceptance.json").write_text(
        json.dumps(acceptance, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] accepted={accepted} selected_epoch={best_epoch} output={output_dir}")
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
