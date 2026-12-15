from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


def make_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, int(width)), nn.ReLU()))
        previous = int(width)
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class Architecture:
    x_item_dims: tuple[int, ...] = (32, 16)
    x_post_dims: tuple[int, ...] = (32, 8)
    xi_item_dims: tuple[int, ...] = (32, 16)
    xi_post_dims: tuple[int, ...] = (32, 8)
    value_dims: tuple[int, ...] = (16, 8)
    aggregation: str = "sum"


class CapitalBudgetingDeepSet(nn.Module):
    """MILP-safe Linear/ReLU DeepSet for total capital-budgeting loss."""

    def __init__(self, architecture: Architecture = Architecture()):
        super().__init__()
        if architecture.aggregation != "sum":
            raise ValueError("Only sum aggregation is supported")
        self.architecture = architecture
        self.x_item = make_mlp(3, architecture.x_item_dims[:-1], architecture.x_item_dims[-1])
        self.x_post = make_mlp(
            architecture.x_item_dims[-1],
            architecture.x_post_dims[:-1],
            architecture.x_post_dims[-1],
        )
        self.xi_item = make_mlp(4, architecture.xi_item_dims[:-1], architecture.xi_item_dims[-1])
        self.xi_post = make_mlp(
            architecture.xi_item_dims[-1],
            architecture.xi_post_dims[:-1],
            architecture.xi_post_dims[-1],
        )
        self.value = make_mlp(
            architecture.x_post_dims[-1] + architecture.xi_post_dims[-1],
            architecture.value_dims,
            1,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x_features: torch.Tensor,
        xi_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_expanded = mask.unsqueeze(-1)
        x_aggregate = (self.x_item(x_features) * mask_expanded).sum(dim=1)
        xi_aggregate = (self.xi_item(xi_features) * mask_expanded).sum(dim=1)
        x_embedding = self.x_post(x_aggregate)
        xi_embedding = self.xi_post(xi_aggregate)
        return self.value(torch.cat((x_embedding, xi_embedding), dim=-1)).squeeze(-1)

