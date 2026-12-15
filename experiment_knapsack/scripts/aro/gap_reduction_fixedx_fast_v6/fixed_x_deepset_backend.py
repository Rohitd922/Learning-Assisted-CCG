"""Strict fixed-x inference backend for the LP-ascent adversarial oracle.

The first-stage embedding is computed exactly once for each evaluator.  Every
objective and gradient query thereafter evaluates only the uncertainty branch
and the value network.  A forward hook makes this a fail-closed runtime
contract: an accidental call through the full model raises before results can
be accepted.
"""

from __future__ import annotations

import numpy as np
import torch


REQUIRED_MODEL_ATTRIBUTES = ("first_embed", "scenario_embed", "value_net")


def _require_decomposable_model(model) -> None:
    missing = [name for name in REQUIRED_MODEL_ATTRIBUTES if not hasattr(model, name)]
    if missing:
        raise RuntimeError(
            "STRICT_FIXED_X_EMBEDDING_REQUIRED: model cannot be decomposed; "
            f"missing attributes {missing}"
        )


def validate_split_forward_parity(
    model,
    x_batch,
    xi_batch,
    x_mask,
    xi_mask,
    atol: float = 1.0e-6,
) -> float:
    """Validate once that the split fixed-x path equals the full model path."""
    _require_decomposable_model(model)
    model.eval()
    with torch.inference_mode():
        full = model(x_batch, xi_batch, x_mask, xi_mask)
        x_embedding = model.first_embed(x_batch, x_mask)
        xi_embedding = model.scenario_embed(xi_batch, xi_mask)
        split = model.value_net(torch.cat((x_embedding, xi_embedding), dim=-1))
        max_abs_diff = float(torch.max(torch.abs(full - split)).cpu().item())
    if not np.isfinite(max_abs_diff) or max_abs_diff > float(atol):
        raise RuntimeError(
            "STRICT_FIXED_X_EMBEDDING_REQUIRED: split/full forward parity failed; "
            f"max_abs_diff={max_abs_diff}, atol={atol}"
        )
    return max_abs_diff


class StrictFixedXEvaluator:
    """Evaluate a DeepSet with one cached, detached first-stage embedding."""

    def __init__(self, model, x_batch, x_mask, xi_mask):
        _require_decomposable_model(model)
        model.eval()

        self.model = model
        self.xi_mask = xi_mask
        self._first_embed_call_count = 0
        self._closed = False
        self._original_requires_grad = [p.requires_grad for p in model.parameters()]
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        def count_first_embedding(_module, _inputs, _output):
            self._first_embed_call_count += 1

        self._hook_handle = model.first_embed.register_forward_hook(count_first_embedding)
        with torch.inference_mode():
            self.x_embedding = model.first_embed(x_batch, x_mask).detach()
        self.assert_contract()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("STRICT_FIXED_X_EMBEDDING_REQUIRED: evaluator is closed")

    def _predict(self, xi_batch):
        xi_embedding = self.model.scenario_embed(xi_batch, self.xi_mask)
        fixed_embedding = self.x_embedding.expand(xi_embedding.shape[0], -1)
        return self.model.value_net(torch.cat((fixed_embedding, xi_embedding), dim=-1))

    def outputs_from_numpy(self, xi_values):
        """Return one prediction per scenario in a 2-D or 3-D numpy array."""
        self._require_open()
        array = np.asarray(xi_values, dtype=np.float32)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        if array.ndim != 3:
            raise ValueError(f"xi_values must have rank 2 or 3, got shape {array.shape}")
        xi_batch = torch.from_numpy(np.ascontiguousarray(array))
        with torch.inference_mode():
            outputs = self._predict(xi_batch).reshape(-1)
        self.assert_contract()
        return outputs.detach().cpu().numpy().astype(np.float64, copy=False)

    def output_and_grad_from_numpy(self, xi_values):
        """Return scalar prediction and gradient for one uncertainty matrix."""
        self._require_open()
        array = np.asarray(xi_values, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"xi_values must have rank 2, got shape {array.shape}")
        xi_leaf = torch.from_numpy(np.ascontiguousarray(array)).clone().requires_grad_(True)
        output = self._predict(xi_leaf.unsqueeze(0)).reshape(())
        (gradient,) = torch.autograd.grad(
            output,
            xi_leaf,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        self.assert_contract()
        return (
            float(output.detach().cpu().item()),
            gradient.detach().cpu().numpy().astype(np.float64, copy=False),
        )

    def assert_contract(self) -> None:
        self._require_open()
        if self._first_embed_call_count != 1:
            raise RuntimeError(
                "STRICT_FIXED_X_EMBEDDING_REQUIRED: first_embed was called "
                f"{self._first_embed_call_count} times; expected exactly once"
            )
        if self.x_embedding.requires_grad or self.x_embedding.grad_fn is not None:
            raise RuntimeError(
                "STRICT_FIXED_X_EMBEDDING_REQUIRED: cached x embedding is not detached"
            )

    def contract_stats(self) -> dict:
        self.assert_contract()
        return {
            "strict_fixed_x_embedding_required": True,
            "fixed_x_embedding_compute_count": self._first_embed_call_count,
            "fixed_x_embedding_detached": True,
            "full_model_candidate_calls": 0,
        }

    def close(self) -> None:
        if self._closed:
            return
        self.assert_contract()
        self._hook_handle.remove()
        for parameter, requires_grad in zip(
            self.model.parameters(), self._original_requires_grad, strict=True
        ):
            parameter.requires_grad_(requires_grad)
        self._closed = True

