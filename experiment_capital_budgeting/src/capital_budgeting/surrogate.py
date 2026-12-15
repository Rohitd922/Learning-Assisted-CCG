from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .model import Architecture, CapitalBudgetingDeepSet
from .problem import CapitalBudgetingInstance


class CapitalBudgetingSurrogate:
    def __init__(self, artifact_dir: str | Path, instance: CapitalBudgetingInstance, device: str = "cpu"):
        self.artifact_dir = Path(artifact_dir).resolve()
        self.instance = instance
        self.device = torch.device(device)
        architecture_data = json.loads(
            (self.artifact_dir / "architecture.json").read_text(encoding="utf-8")
        )
        architecture = Architecture(
            x_item_dims=tuple(architecture_data["x_item_dims"]),
            x_post_dims=tuple(architecture_data["x_post_dims"]),
            xi_item_dims=tuple(architecture_data["xi_item_dims"]),
            xi_post_dims=tuple(architecture_data["xi_post_dims"]),
            value_dims=tuple(architecture_data["value_dims"]),
            aggregation=architecture_data["aggregation"],
        )
        self.model = CapitalBudgetingDeepSet(architecture).to(self.device)
        state = torch.load(
            self.artifact_dir / "best_model_state.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.scalers = json.loads((self.artifact_dir / "scalers.json").read_text(encoding="utf-8"))
        size_scaler = self.scalers["label_by_size"].get(str(instance.n_items))
        if size_scaler is None:
            raise ValueError(f"Artifact has no label scaler for size {instance.n_items}")
        self.label_min = float(size_scaler["min"])
        self.label_max = float(size_scaler["max"])
        self.x_min = torch.tensor(self.scalers["x_min"], dtype=torch.float32, device=self.device)
        self.x_span = torch.tensor(
            np.maximum(np.asarray(self.scalers["x_max"]) - np.asarray(self.scalers["x_min"]), 1e-12),
            dtype=torch.float32,
            device=self.device,
        )
        self.xi_min = torch.tensor(self.scalers["xi_min"], dtype=torch.float32, device=self.device)
        self.xi_span = torch.tensor(
            np.maximum(np.asarray(self.scalers["xi_max"]) - np.asarray(self.scalers["xi_min"]), 1e-12),
            dtype=torch.float32,
            device=self.device,
        )
        self.c_bar = torch.tensor(instance.c_bar, dtype=torch.float32, device=self.device)
        self.r_bar = torch.tensor(instance.r_bar, dtype=torch.float32, device=self.device)
        self.phi = torch.tensor(instance.phi, dtype=torch.float32, device=self.device)
        self.psi = torch.tensor(instance.psi, dtype=torch.float32, device=self.device)
        self.fixed_x_embedding_compute_count = 0

    @torch.no_grad()
    def prepare_fixed_x(self, x: Sequence[float]) -> torch.Tensor:
        """Compute the first-stage branch once for one fixed CCG decision."""
        x_array = self.instance.validate_x(x)
        x_tensor = torch.tensor(x_array, dtype=torch.float32, device=self.device)
        x_features = torch.stack((x_tensor, self.c_bar, self.r_bar), dim=-1)
        x_features = (x_features - self.x_min) / self.x_span
        embedding = self.model.x_post(self.model.x_item(x_features).sum(dim=0))
        self.fixed_x_embedding_compute_count += 1
        return embedding.detach()

    def loss_tensor_fixed_x(
        self,
        fixed_x_embedding: torch.Tensor,
        xi: torch.Tensor,
    ) -> torch.Tensor:
        """Score scenarios while evaluating only the uncertainty and value branches."""
        if xi.ndim == 1:
            xi = xi.unsqueeze(0)
        if xi.ndim != 2 or xi.shape[1] != self.instance.xi_dim:
            raise ValueError(
                f"xi must have shape (batch, {self.instance.xi_dim}); got {tuple(xi.shape)}"
            )
        xi = xi.to(device=self.device, dtype=torch.float32)
        batch = xi.shape[0]
        c_bar = self.c_bar.unsqueeze(0).expand(batch, -1)
        r_bar = self.r_bar.unsqueeze(0).expand(batch, -1)
        cost_multiplier = 1.0 + torch.einsum("ij,bj->bi", self.phi, xi) / 2.0
        revenue_multiplier = 1.0 + torch.einsum("ij,bj->bi", self.psi, xi) / 2.0
        xi_features = torch.stack((cost_multiplier, revenue_multiplier, c_bar, r_bar), dim=-1)
        xi_features = (xi_features - self.xi_min) / self.xi_span
        xi_embedding = self.model.xi_post(self.model.xi_item(xi_features).sum(dim=1))
        x_embedding = fixed_x_embedding.to(
            device=self.device, dtype=torch.float32
        ).unsqueeze(0).expand(batch, -1)
        scaled = self.model.value(
            torch.cat((x_embedding, xi_embedding), dim=-1)
        ).squeeze(-1)
        return scaled * (self.label_max - self.label_min) + self.label_min

    def loss_tensor(self, x: Sequence[float], xi: torch.Tensor) -> torch.Tensor:
        return self.loss_tensor_fixed_x(self.prepare_fixed_x(x), xi)

    @torch.no_grad()
    def predict(self, x: Sequence[float], xi: np.ndarray) -> np.ndarray:
        values = torch.tensor(np.asarray(xi), dtype=torch.float32, device=self.device)
        return self.loss_tensor(x, values).cpu().numpy()

