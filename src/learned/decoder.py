"""Amortized decoder for sparse superposition states.

The decoder consumes the probe readout ``Y = S Q`` (with the target query as
the first column) and predicts both the target value and its support.  It is
trained on the same synthetic distribution as the phase diagram, then compared
against OMP/IHT at matched probe counts.
"""

from __future__ import annotations

import torch
from torch import nn


class AmortizedDecoder(nn.Module):
    """MLP decoder over the flattened probe matrix plus the query."""

    def __init__(self, d: int, num_probes: int, hidden: int = 512, depth: int = 3) -> None:
        super().__init__()
        self.d = int(d)
        self.num_probes = int(num_probes)
        input_dim = self.d * self.num_probes + self.d
        layers: list[nn.Module] = []
        last = input_dim
        for _ in range(depth):
            layers.extend(
                [
                    nn.Linear(last, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                ]
            )
            last = hidden
        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Linear(hidden, self.d)
        self.support_head = nn.Linear(hidden, self.d)

        # Small random heads keep the initial decoder close to the linear
        # readout without blocking gradients to the trunk.
        nn.init.normal_(self.value_head.weight, std=0.01)
        nn.init.zeros_(self.value_head.bias)
        nn.init.normal_(self.support_head.weight, std=0.01)
        nn.init.zeros_(self.support_head.bias)

    def forward(self, Y: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if Y.ndim != 3 or Y.shape[1] != self.d or Y.shape[2] != self.num_probes:
            raise ValueError(
                f"Y must have shape (B, {self.d}, {self.num_probes}), got {tuple(Y.shape)}"
            )
        if q.ndim != 2 or q.shape[1] != self.d:
            raise ValueError(f"q must have shape (B, {self.d}), got {tuple(q.shape)}")
        x = torch.cat([Y.flatten(start_dim=1), q], dim=-1)
        h = self.trunk(x)
        return self.value_head(h), self.support_head(h)


def decoder_loss(
    value_hat: torch.Tensor,
    support_logits: torch.Tensor,
    value: torch.Tensor,
    support: torch.Tensor,
    *,
    support_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """MSE on the value plus BCE on the support."""

    mse = torch.mean((value_hat - value) ** 2)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(support_logits, support)
    loss = mse + support_weight * bce
    return loss, {"loss": float(loss.detach()), "mse": float(mse.detach()), "bce": float(bce.detach())}


@torch.no_grad()
def evaluate_decoder_batch(
    model: AmortizedDecoder,
    Y: torch.Tensor,
    q: torch.Tensor,
    value: torch.Tensor,
    support: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-example reconstruction metrics for a batch."""

    value_hat, support_logits = model(Y, q)
    diff = value_hat - value
    rel_err = torch.linalg.vector_norm(diff, dim=-1) / torch.linalg.vector_norm(value, dim=-1).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(value_hat, value, dim=-1)
    support_pred = support_logits > 0
    support_true = support > 0.5
    tp = (support_pred & support_true).sum(dim=-1).float()
    fp = (support_pred & ~support_true).sum(dim=-1).float()
    fn = (~support_pred & support_true).sum(dim=-1).float()
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1e-12)
    return {
        "rel_err": rel_err,
        "cosine": cosine,
        "exact": (cosine > 0.9).float(),
        "support_f1": f1,
        "support_pred": support_pred,
    }
