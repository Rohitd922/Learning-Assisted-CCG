from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .problem import CapitalBudgetingInstance


FEATURE_CONTRACT = "c_bar,r_bar,phi_row_major,psi_row_major,budget,k"


def instance_feature_vector(instance: CapitalBudgetingInstance) -> np.ndarray:
    instance.validate()
    return np.concatenate(
        (
            instance.c_bar,
            instance.r_bar,
            instance.phi.reshape(-1),
            instance.psi.reshape(-1),
            np.asarray([instance.budget, instance.k], dtype=float),
        )
    ).astype(np.float32)


def raw_instance_feature_vector(
    c_bar: np.ndarray,
    r_bar: np.ndarray,
    phi: np.ndarray,
    psi: np.ndarray,
    budget: float,
    k: float,
) -> np.ndarray:
    return np.concatenate(
        (
            np.asarray(c_bar, dtype=float),
            np.asarray(r_bar, dtype=float),
            np.asarray(phi, dtype=float).reshape(-1),
            np.asarray(psi, dtype=float).reshape(-1),
            np.asarray([budget, k], dtype=float),
        )
    ).astype(np.float32)


def fit_minmax(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
    }


def transform_minmax(values: np.ndarray, scaler: dict) -> np.ndarray:
    minimum = np.asarray(scaler["min"], dtype=np.float32)
    maximum = np.asarray(scaler["max"], dtype=np.float32)
    scale = np.maximum(maximum - minimum, 1e-12)
    return (np.asarray(values, dtype=np.float32) - minimum) / scale


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

