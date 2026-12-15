from __future__ import annotations

from itertools import product
from typing import Sequence
import time

import numpy as np
import torch

from .surrogate import CapitalBudgetingSurrogate


def box_corners(dim: int) -> np.ndarray:
    return np.asarray(list(product((-1.0, 1.0), repeat=dim)), dtype=np.float32)


def generate_lp_ascent_candidates(
    surrogate: CapitalBudgetingSurrogate,
    x: Sequence[float],
    *,
    num_restarts: int = 100,
    max_iterations: int = 300,
    step_sizes: tuple[float, ...] = (1.0, 0.7, 0.3),
    tolerance: float = 1e-8,
    seed: int = 20260312,
    deadline: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    if num_restarts < 1:
        raise ValueError("num_restarts must be positive")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Shared instance deadline before original LP ascent")
    rng = np.random.default_rng(seed)
    corners = box_corners(surrogate.instance.xi_dim)
    starts = [np.zeros((1, surrogate.instance.xi_dim), dtype=np.float32), corners]
    used = 1 + len(corners)
    if num_restarts > used:
        starts.append(
            rng.uniform(-1.0, 1.0, size=(num_restarts - used, surrogate.instance.xi_dim)).astype(np.float32)
        )
    points = torch.tensor(
        np.concatenate(starts, axis=0)[:num_restarts],
        dtype=torch.float32,
        device=surrogate.device,
    )
    fixed_x_count_before = surrogate.fixed_x_embedding_compute_count
    fixed_x_embedding = surrogate.prepare_fixed_x(x)

    for _ in range(max_iterations):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Shared instance deadline during original LP ascent")
        points = points.detach().requires_grad_(True)
        scores = surrogate.loss_tensor_fixed_x(fixed_x_embedding, points)
        gradient = torch.autograd.grad(scores.sum(), points)[0]
        vertex = torch.where(gradient >= 0.0, torch.ones_like(points), -torch.ones_like(points))
        with torch.no_grad():
            trial_points = [points.detach()]
            for step in step_sizes:
                trial_points.append((1.0 - step) * points.detach() + step * vertex)
            stacked = torch.stack(trial_points, dim=0)
            trial_scores = surrogate.loss_tensor_fixed_x(
                fixed_x_embedding, stacked.reshape(-1, surrogate.instance.xi_dim)
            ).reshape(len(trial_points), -1)
            best_index = torch.argmax(trial_scores, dim=0)
            column = torch.arange(points.shape[0], device=points.device)
            next_points = stacked[best_index, column]
            improvement = trial_scores[best_index, column] - scores.detach()
            points = next_points
            if float(torch.max(improvement).cpu()) <= tolerance:
                break

    with torch.no_grad():
        final_scores = surrogate.loss_tensor_fixed_x(
            fixed_x_embedding, points
        ).cpu().numpy()
        final_points = points.cpu().numpy()
    candidates: dict[tuple[float, ...], tuple[np.ndarray, float]] = {}
    for point, score in zip(final_points, final_scores):
        key = tuple(np.round(point, 8).tolist())
        current = candidates.get(key)
        if current is None or float(score) > current[1]:
            candidates[key] = (point.astype(float), float(score))
    # Preserve every box vertex when an ascent path moves to an interior ReLU breakpoint.
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Shared instance deadline before original LP-ascent corner scoring")
    with torch.no_grad():
        corner_tensor = torch.tensor(corners, dtype=torch.float32, device=surrogate.device)
        corner_scores = surrogate.loss_tensor_fixed_x(
            fixed_x_embedding, corner_tensor
        ).cpu().numpy()
    for point, score in zip(corners, corner_scores):
        key = tuple(np.round(point, 8).tolist())
        current = candidates.get(key)
        if current is None or float(score) > current[1]:
            candidates[key] = (point.astype(float), float(score))
    fixed_x_count_delta = (
        surrogate.fixed_x_embedding_compute_count - fixed_x_count_before
    )
    if fixed_x_count_delta != 1:
        raise RuntimeError(
            "Strict fixed-x contract violated: expected one first-stage "
            f"embedding computation, observed {fixed_x_count_delta}"
        )
    return sorted(candidates.values(), key=lambda item: item[1], reverse=True)


