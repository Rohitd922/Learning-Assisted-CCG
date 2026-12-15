from __future__ import annotations

import torch
import torch.nn.functional as F

import train_ranktail_ablation_v7p2 as runner


runner.ABLATIONS.clear()
runner.ABLATIONS.update(
    {
        "rank_fullgroup": {
            "regression": "mse",
            "rank_coefficient": 0.25,
            "top1_coefficient": 0.0,
            "tail_weight": 1.0,
            "underprediction_coefficient": 0.0,
            "ranking_loss_normalization": "detached_batchwise_match_to_regression",
        },
        "recall_listwise": {
            "regression": "mse",
            "rank_coefficient": 0.15,
            "top1_coefficient": 0.35,
            "tail_weight": 1.0,
            "underprediction_coefficient": 0.0,
            "ranking_loss_normalization": "detached_batchwise_match_to_regression",
            "top1_loss": "exact_adversary_cross_entropy",
        },
        "recall_listwise_tail": {
            "regression": "mse",
            "rank_coefficient": 0.15,
            "top1_coefficient": 0.35,
            "tail_weight": 2.0,
            "underprediction_coefficient": 0.25,
            "ranking_loss_normalization": "detached_batchwise_match_to_regression",
            "top1_loss": "exact_adversary_cross_entropy",
        },
    }
)


def balanced_component(raw: torch.Tensor, regression: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if raw.detach().item() <= 0:
        zero = raw.new_tensor(0.0)
        return zero, zero
    factor = regression.detach() / torch.clamp(raw.detach(), min=1e-12)
    return raw * factor, factor


def compute_recallaware_group_loss(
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
    top1_terms: list[torch.Tensor] = []
    under_terms: list[torch.Tensor] = []
    pair_count = 0

    for group_id in torch.unique(group_ids):
        group_index = torch.where(group_ids == group_id)[0]
        if group_index.numel() == 0:
            continue
        group_targets = targets[group_index]
        group_predictions = predictions[group_index]
        threshold = torch.quantile(group_targets.detach(), tail_quantile)
        tail_index = group_index[group_targets >= threshold]
        if float(loss_cfg.get("tail_weight", 1.0)) > 1.0 and tail_index.numel() > 0:
            weights[tail_index] = float(loss_cfg["tail_weight"])
        if tail_index.numel() > 0:
            under_terms.append(torch.relu(targets[tail_index] - predictions[tail_index]).pow(2).mean())

        if group_index.numel() >= 2 and float(loss_cfg.get("rank_coefficient", 0.0)) > 0:
            pairs = torch.triu_indices(
                group_index.numel(), group_index.numel(), offset=1, device=group_index.device
            )
            left = group_index[pairs[0]]
            right = group_index[pairs[1]]
            target_difference = targets[left] - targets[right]
            usable = torch.abs(target_difference) > 1e-6
            if torch.any(usable):
                direction = torch.sign(target_difference[usable]).detach()
                predicted_difference = predictions[left[usable]] - predictions[right[usable]]
                rank_terms.append(
                    F.softplus(-direction * predicted_difference / rank_temperature).mean()
                )
                pair_count += int(usable.sum().item())

        if group_index.numel() >= 2 and float(loss_cfg.get("top1_coefficient", 0.0)) > 0:
            exact_best = torch.argmax(group_targets.detach()).reshape(1)
            top1_terms.append(
                F.cross_entropy(
                    (group_predictions / rank_temperature).reshape(1, -1),
                    exact_best,
                )
            )

    regression_loss = (weights * errors.pow(2)).mean()
    rank_raw = torch.stack(rank_terms).mean() if rank_terms else predictions.new_tensor(0.0)
    top1_raw = torch.stack(top1_terms).mean() if top1_terms else predictions.new_tensor(0.0)
    under_loss = torch.stack(under_terms).mean() if under_terms else predictions.new_tensor(0.0)
    rank_balanced, rank_factor = balanced_component(rank_raw, regression_loss)
    top1_balanced, top1_factor = balanced_component(top1_raw, regression_loss)
    total = (
        regression_loss
        + float(loss_cfg.get("rank_coefficient", 0.0)) * rank_balanced
        + float(loss_cfg.get("top1_coefficient", 0.0)) * top1_balanced
        + float(loss_cfg.get("underprediction_coefficient", 0.0)) * under_loss
    )
    return total, {
        "regression": float(regression_loss.detach().item()),
        "ranking_raw": float(rank_raw.detach().item()),
        "ranking_balanced": float(rank_balanced.detach().item()),
        "ranking_balance_factor": float(rank_factor.detach().item()),
        "top1_raw": float(top1_raw.detach().item()),
        "top1_balanced": float(top1_balanced.detach().item()),
        "top1_balance_factor": float(top1_factor.detach().item()),
        "underprediction": float(under_loss.detach().item()),
        "pairs": pair_count,
    }


runner.compute_group_loss = compute_recallaware_group_loss


if __name__ == "__main__":
    raise SystemExit(runner.main())
