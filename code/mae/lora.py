"""LoRA (low-rank adaptation) for the MAE encoder MLP.

Replaces the ``fc1``/``fc2`` linears inside each encoder block's timm ``Mlp``
with :class:`LoRALinear`, which keeps the pretrained weight/bias frozen and adds
a small trainable low-rank update. Used to fine-tune (and continue-pretrain) the
MAE encoder MLP with ~1/200 of the parameters instead of training the full MLP.

The base parameters keep the names ``weight``/``bias`` so an existing checkpoint
(``blocks.N.mlp.fc1.weight`` etc.) still loads verbatim; the adapter only adds
``lora_A``/``lora_B`` keys. ``lora_B`` starts at zero, so at initialization the
adapter is a no-op and the module reproduces the base linear exactly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """A linear layer with a frozen base weight/bias plus a trainable low-rank adapter.

    ``y = W x + b + (alpha / r) * (B A) x`` where ``A`` is ``(r, in)`` and ``B`` is
    ``(out, r)``. Freezing of the base ``weight``/``bias`` is left to the caller's
    trainability configuration; this module never touches ``requires_grad``.
    """

    def __init__(
        self,
        weight: nn.Parameter,
        bias: nn.Parameter | None,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError("LoRA rank r must be >= 1")
        out_features, in_features = weight.shape
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = alpha / r
        self.register_parameter("weight", weight)  # base (reused, frozen by caller)
        self.register_parameter("bias", bias)      # may be None
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base + self.scaling * lora

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, r: int, alpha: float, dropout: float = 0.0
    ) -> "LoRALinear":
        """Wrap an existing ``nn.Linear``, reusing its weight/bias parameters."""
        return cls(linear.weight, linear.bias, r, alpha, dropout=dropout)


def inject_mlp_lora(module: nn.Module, r: int, alpha: float, dropout: float = 0.0) -> int:
    """Replace ``fc1``/``fc2`` with :class:`LoRALinear` in every ENCODER block's mlp.

    ``module`` may be a ``MaskedAutoencoderViT`` or the ``.mae`` submodule
    of a cross-channel model. Only ``module.blocks`` (the encoder) is adapted; the
    decoder blocks are left untouched. Returns the number of blocks adapted.
    """
    blocks = getattr(module, "blocks", None)
    if blocks is None:
        raise ValueError("inject_mlp_lora: module has no .blocks (expected the encoder)")
    count = 0
    for block in blocks:
        mlp = block.mlp
        mlp.fc1 = LoRALinear.from_linear(mlp.fc1, r, alpha, dropout)
        mlp.fc2 = LoRALinear.from_linear(mlp.fc2, r, alpha, dropout)
        count += 1
    return count
