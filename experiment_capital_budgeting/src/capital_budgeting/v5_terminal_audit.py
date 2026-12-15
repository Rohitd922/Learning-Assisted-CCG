from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .problem import CapitalBudgetingInstance, solve_fixed_x_recourse


def _key(xi: np.ndarray, digits: int) -> tuple[float, ...]:
    return tuple(np.round(xi, decimals=digits).tolist())


def terminal_exact_audit(
    instance: CapitalBudgetingInstance,
    x_terminal: Sequence[float],
    predicted_candidates: Iterable[tuple[Sequence[float], float]],
    history_candidates: Iterable[Sequence[float]] = (),
    *,
    predicted_top_k: int = 100,
    history_k: int = 8,
    exact_eval_limit: int = 108,
    dedup_digits: int = 8,
    recourse_time_limit_sec: float = 60.0,
    predicted_source: str = "lp_ascent",
) -> dict[str, Any]:
    """Apply V5 exact reranking to a finite terminal candidate portfolio.

    Surrogate scores use the minimization convention, so larger scores indicate
    worse scenarios. The returned value is not certified over the full box.
    """
    x_array = instance.validate_x(x_terminal)
    ranked = sorted(predicted_candidates, key=lambda item: float(item[1]), reverse=True)
    selected: list[tuple[np.ndarray, str, float | None]] = []
    seen: set[tuple[float, ...]] = set()

    def add(candidate: Sequence[float], source: str, score: float | None) -> None:
        if len(selected) >= exact_eval_limit:
            return
        xi = instance.validate_xi(candidate)
        key = _key(xi, dedup_digits)
        if key in seen:
            return
        seen.add(key)
        selected.append((xi, source, score))

    for xi, score in ranked[:predicted_top_k]:
        add(xi, predicted_source, float(score))
    for xi in list(history_candidates)[:history_k]:
        add(xi, "master_history", None)
    if not selected:
        raise ValueError("Terminal audit candidate portfolio is empty")

    records: list[dict[str, Any]] = []
    for xi, source, score in selected:
        result = solve_fixed_x_recourse(
            instance,
            x_array,
            xi,
            time_limit_sec=recourse_time_limit_sec,
        )
        if result.status != "optimal" or result.loss is None:
            raise RuntimeError(
                f"Terminal candidate is not exactly evaluable: status={result.status}, xi={xi.tolist()}"
            )
        records.append(
            {
                "xi": xi.tolist(),
                "source": source,
                "surrogate_score": score,
                "exact_loss": result.loss,
                "exact_total_revenue": result.total_revenue,
            }
        )

    records.sort(key=lambda record: (-record["exact_loss"], tuple(record["xi"])))
    best = records[0]
    return {
        "result_schema_version": 1,
        "solution_selection_policy": "terminal_incumbent_broad_exact_rerank",
        "recommended_objective_field": "selected_candidate_loss",
        "selected_candidate_loss": best["exact_loss"],
        "selected_candidate_total_revenue": best["exact_total_revenue"],
        "selected_candidate_uncertainty": best["xi"],
        "selected_candidate_source": best["source"],
        "selected_candidate_adversarial_oracle_certified": False,
        "selected_candidate_robust_bound": None,
        "selected_candidate_certified_optimality_gap": None,
        "terminal_audit_candidate_count": len(records),
        "terminal_audit_candidates": records,
    }




