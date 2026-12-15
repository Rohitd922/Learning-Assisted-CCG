"""Batched gradient helper for strict fixed-x LP-ascent restarts."""

from __future__ import annotations

import numpy as np
import torch


def outputs_and_uncertainty_gradients(
    evaluator,
    xi_values,
    uncertainty_column_zero_based: int,
    active_uncertainty_count: int,
    uncertainty_scale_denom: float,
):
    """Evaluate independent scenarios in one graph and return per-row xi gradients."""
    evaluator._require_open()
    array = np.asarray(xi_values, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] < 1:
        raise ValueError(f"xi_values must have nonempty rank 3, got shape {array.shape}")
    column = int(uncertainty_column_zero_based)
    active = int(active_uncertainty_count)
    denom = float(uncertainty_scale_denom)
    if not 0 <= column < array.shape[2]:
        raise ValueError(f"uncertainty column {column} is outside shape {array.shape}")
    if not 1 <= active <= array.shape[1]:
        raise ValueError(f"active uncertainty count {active} is outside shape {array.shape}")
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError(f"uncertainty_scale_denom must be positive and finite, got {denom}")

    xi_leaf = torch.from_numpy(np.ascontiguousarray(array)).clone().requires_grad_(True)
    outputs = evaluator._predict(xi_leaf).reshape(-1)
    (gradient,) = torch.autograd.grad(
        outputs.sum(),
        xi_leaf,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )
    uncertainty_gradient = gradient[:, :active, column] / denom
    evaluator.assert_contract()
    return (
        outputs.detach().cpu().numpy().astype(np.float64, copy=False),
        uncertainty_gradient.detach().cpu().numpy().astype(np.float64, copy=False),
    )
