from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capital_budgeting.model import Architecture, CapitalBudgetingDeepSet  # noqa: E402
from capital_budgeting.ml_features import sha256  # noqa: E402


def latest_training_run(data_root: Path) -> Path:
    runs = sorted(path for path in data_root.glob("run_*_tag_paper_distribution_exact_total_objective_v002") if (path / "manifest.json").is_file())
    if not runs:
        raise FileNotFoundError(f"No indexed training-data runs under {data_root}")
    return runs[-1]


def safe_span(minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    span = maximum - minimum
    return np.where(np.abs(span) < 1e-12, 1.0, span)


def load_rows(run_dir: Path) -> dict[str, np.ndarray]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("Training-data manifest must have status=completed")
    if manifest.get("prediction_target") != "negative_total_revenue":
        raise ValueError("Training data must target negative_total_revenue")
    if manifest.get("exact_binary_recourse_required") is not True:
        raise ValueError("Training labels must require exact binary recourse")

    sizes = [int(value) for value in manifest["sizes"]]
    max_size = max(sizes)
    rows: dict[str, list[np.ndarray]] = {
        "x": [],
        "xi": [],
        "mask": [],
        "loss": [],
        "size": [],
        "group": [],
    }
    group_offset = 0
    for size in sizes:
        with np.load(run_dir / f"size_{size}.npz", allow_pickle=False) as data:
            feasible = np.asarray(data["feasible"], dtype=bool)
            x = np.asarray(data["x"], dtype=np.float64)[feasible]
            xi = np.asarray(data["xi"], dtype=np.float64)[feasible]
            loss = np.asarray(data["loss"], dtype=np.float64)[feasible]
            inst_index = np.asarray(data["instance_index"], dtype=np.int64)[feasible]
            c_bar = np.asarray(data["c_bar"], dtype=np.float64)[inst_index]
            r_bar = np.asarray(data["r_bar"], dtype=np.float64)[inst_index]
            phi = np.asarray(data["phi"], dtype=np.float64)[inst_index]
            psi = np.asarray(data["psi"], dtype=np.float64)[inst_index]
            cost_mult = 1.0 + np.einsum("nij,nj->ni", phi, xi) / 2.0
            revenue_mult = 1.0 + np.einsum("nij,nj->ni", psi, xi) / 2.0
            x_features = np.stack((x, c_bar, r_bar), axis=-1)
            xi_features = np.stack((cost_mult, revenue_mult, c_bar, r_bar), axis=-1)

            count = len(loss)
            x_padded = np.zeros((count, max_size, 3), dtype=np.float32)
            xi_padded = np.zeros((count, max_size, 4), dtype=np.float32)
            mask = np.zeros((count, max_size), dtype=np.float32)
            x_padded[:, :size] = x_features
            xi_padded[:, :size] = xi_features
            mask[:, :size] = 1.0
            rows["x"].append(x_padded)
            rows["xi"].append(xi_padded)
            rows["mask"].append(mask)
            rows["loss"].append(loss.astype(np.float32))
            rows["size"].append(np.full(count, size, dtype=np.int64))
            rows["group"].append(inst_index + group_offset)
            group_offset += int(np.asarray(data["c_bar"]).shape[0])

    return {name: np.concatenate(values, axis=0) for name, values in rows.items()}


def split_indices(rows: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for size in sorted(np.unique(rows["size"])):
        size_indices = np.flatnonzero(rows["size"] == size)
        groups = np.unique(rows["group"][size_indices])
        rng.shuffle(groups)
        if len(groups) >= 5:
            n_test = max(1, int(round(0.1 * len(groups))))
            n_val = max(1, int(round(0.1 * len(groups))))
            test_groups = groups[:n_test]
            val_groups = groups[n_test : n_test + n_val]
            train_groups = groups[n_test + n_val :]
            train_parts.append(size_indices[np.isin(rows["group"][size_indices], train_groups)])
            val_parts.append(size_indices[np.isin(rows["group"][size_indices], val_groups)])
            test_parts.append(size_indices[np.isin(rows["group"][size_indices], test_groups)])
        else:
            shuffled = size_indices.copy()
            rng.shuffle(shuffled)
            n_test = max(1, int(round(0.15 * len(shuffled))))
            n_val = max(1, int(round(0.15 * len(shuffled))))
            test_parts.append(shuffled[:n_test])
            val_parts.append(shuffled[n_test : n_test + n_val])
            train_parts.append(shuffled[n_test + n_val :])
    return tuple(np.concatenate(parts) for parts in (train_parts, val_parts, test_parts))


def fit_scalers(rows: dict[str, np.ndarray], train_idx: np.ndarray) -> dict:
    train_mask = rows["mask"][train_idx].astype(bool)
    x_train = rows["x"][train_idx][train_mask]
    xi_train = rows["xi"][train_idx][train_mask]
    x_min, x_max = x_train.min(axis=0), x_train.max(axis=0)
    xi_min, xi_max = xi_train.min(axis=0), xi_train.max(axis=0)
    x_min[0], x_max[0] = 0.0, 1.0
    xi_min[:2], xi_max[:2] = 0.5, 1.5
    label_by_size = {}
    for size in sorted(np.unique(rows["size"])):
        selected = train_idx[rows["size"][train_idx] == size]
        minimum = float(rows["loss"][selected].min())
        maximum = float(rows["loss"][selected].max())
        if math.isclose(minimum, maximum):
            maximum = minimum + 1.0
        label_by_size[str(int(size))] = {"min": minimum, "max": maximum}
    return {
        "feature_scaling": "minmax",
        "label_scaling": "minmax_by_size",
        "x_min": x_min.tolist(),
        "x_max": x_max.tolist(),
        "xi_min": xi_min.tolist(),
        "xi_max": xi_max.tolist(),
        "label_by_size": label_by_size,
    }


def transform(rows: dict[str, np.ndarray], scalers: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min = np.asarray(scalers["x_min"], dtype=np.float32)
    x_max = np.asarray(scalers["x_max"], dtype=np.float32)
    xi_min = np.asarray(scalers["xi_min"], dtype=np.float32)
    xi_max = np.asarray(scalers["xi_max"], dtype=np.float32)
    x = (rows["x"] - x_min) / safe_span(x_min, x_max)
    xi = (rows["xi"] - xi_min) / safe_span(xi_min, xi_max)
    x *= rows["mask"][..., None]
    xi *= rows["mask"][..., None]
    y = np.empty_like(rows["loss"], dtype=np.float32)
    for size_text, limits in scalers["label_by_size"].items():
        selected = rows["size"] == int(size_text)
        y[selected] = (rows["loss"][selected] - limits["min"]) / (limits["max"] - limits["min"])
    return x.astype(np.float32), xi.astype(np.float32), y


def loader(x, xi, mask, y, indices, batch_size, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(x[indices]),
        torch.from_numpy(xi[indices]),
        torch.from_numpy(mask[indices]),
        torch.from_numpy(y[indices]),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def mse(model, data_loader, device) -> float:
    total, count = 0.0, 0
    model.eval()
    for x, xi, mask, y in data_loader:
        prediction = model(x.to(device), xi.to(device), mask.to(device))
        total += torch.square(prediction - y.to(device)).sum().item()
        count += len(y)
    return total / max(count, 1)


def original_metrics(model, x, xi, mask, rows, indices, scalers, device) -> dict:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(indices), 2048):
            batch = indices[start : start + 2048]
            pred = model(
                torch.from_numpy(x[batch]).to(device),
                torch.from_numpy(xi[batch]).to(device),
                torch.from_numpy(mask[batch]).to(device),
            ).cpu().numpy()
            predictions.append(pred)
    scaled = np.concatenate(predictions) if predictions else np.empty(0)
    original = np.empty_like(scaled)
    for size_text, limits in scalers["label_by_size"].items():
        selected = rows["size"][indices] == int(size_text)
        original[selected] = scaled[selected] * (limits["max"] - limits["min"]) + limits["min"]
    exact = rows["loss"][indices]
    errors = original - exact
    decision_groups: dict[tuple[int, bytes], list[int]] = {}
    for local_index, row_index in enumerate(indices):
        packed_x = np.packbits(rows["x"][row_index] > 0.5).tobytes()
        key = (int(rows["group"][row_index]), packed_x)
        decision_groups.setdefault(key, []).append(local_index)
    top1_hits, top5_hits, regrets = [], [], []
    for members in decision_groups.values():
        member_index = np.asarray(members, dtype=np.int64)
        true_values = exact[member_index]
        predicted_values = original[member_index]
        predicted_order = np.argsort(-predicted_values, kind="stable")
        true_max = float(np.max(true_values))
        top1_hits.append(float(true_values[predicted_order[0]] >= true_max - 1e-10))
        top5_hits.append(float(np.max(true_values[predicted_order[:5]]) >= true_max - 1e-10))
        regrets.append(true_max - float(true_values[predicted_order[0]]))
    return {
        "count": int(len(indices)),
        "original_mse": float(np.mean(np.square(errors))),
        "original_mae": float(np.mean(np.abs(errors))),
        "original_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "adversarial_ranking": {
            "decision_groups": len(decision_groups),
            "top1_exact_worst_hit_rate": float(np.mean(top1_hits)),
            "top5_exact_worst_hit_rate": float(np.mean(top5_hits)),
            "mean_exact_loss_regret_at_predicted_worst": float(np.mean(regrets)),
            "p95_exact_loss_regret_at_predicted_worst": float(np.percentile(regrets, 95)),
            "max_exact_loss_regret_at_predicted_worst": float(np.max(regrets)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a MILP-safe capital-budgeting DeepSet.")
    parser.add_argument("--data-run", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "training")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / "deepset")
    parser.add_argument("--tag", default="capital_budgeting_total_objective_milpsafe_v002")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=74001)
    args = parser.parse_args()

    data_run = args.data_run.resolve() if args.data_run else latest_training_run(args.data_root)
    rows = load_rows(data_run)
    train_idx, val_idx, test_idx = split_indices(rows, args.seed)
    scalers = fit_scalers(rows, train_idx)
    x, xi, y = transform(rows, scalers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    architecture = Architecture()
    best_state = None
    best_val = float("inf")
    histories = []

    train_loader = loader(x, xi, rows["mask"], y, train_idx, args.batch_size, True)
    val_loader = loader(x, xi, rows["mask"], y, val_idx, args.batch_size, False)
    test_loader = loader(x, xi, rows["mask"], y, test_idx, args.batch_size, False)
    for restart in range(args.restarts):
        torch.manual_seed(args.seed + restart)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + restart)
        model = CapitalBudgetingDeepSet(architecture).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        restart_best = float("inf")
        restart_state = None
        stale = 0
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, xib, maskb, yb in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = model(xb.to(device), xib.to(device), maskb.to(device))
                loss_value = torch.mean(torch.square(prediction - yb.to(device)))
                loss_value.backward()
                optimizer.step()
            val_mse = mse(model, val_loader, device)
            history.append({"epoch": epoch, "validation_scaled_mse": val_mse})
            if val_mse < restart_best - 1e-10:
                restart_best = val_mse
                restart_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= args.patience:
                break
        histories.append({"restart": restart, "best_validation_scaled_mse": restart_best, "history": history})
        print(f"[restart {restart + 1}/{args.restarts}] best validation scaled MSE={restart_best:.8g}")
        if restart_best < best_val:
            best_val = restart_best
            best_state = restart_state

    if best_state is None:
        raise RuntimeError("Training did not produce a model state")
    model = CapitalBudgetingDeepSet(architecture).to(device)
    model.load_state_dict(best_state)
    metrics = {
        "train": original_metrics(model, x, xi, rows["mask"], rows, train_idx, scalers, device),
        "validation": original_metrics(model, x, xi, rows["mask"], rows, val_idx, scalers, device),
        "test": original_metrics(model, x, xi, rows["mask"], rows, test_idx, scalers, device),
        "best_validation_scaled_mse": best_val,
        "test_scaled_mse": mse(model, test_loader, device),
    }

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = args.output_root / f"exp_{timestamp}_tag_{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run_dir / "best_model_state.pt")
    (run_dir / "architecture.json").write_text(
        json.dumps(asdict(architecture), indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "scalers.json").write_text(json.dumps(scalers, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    config = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_run": str(data_run),
        "source_manifest_sha256": sha256(data_run / "manifest.json"),
        "prediction_target": "negative_total_revenue",
        "exact_feasibility_oracle": True,
        "milp_safe_modules": ["Linear", "ReLU"],
        "aggregation": "sum",
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "restarts": args.restarts,
        "seed": args.seed,
        "split_counts": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (run_dir / "training_history.json").write_text(json.dumps(histories, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Model artifacts: {run_dir}")
    print(f"[OK] Test metrics: {metrics['test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





