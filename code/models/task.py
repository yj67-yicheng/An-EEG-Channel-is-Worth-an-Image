# downstream wrapper

from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import build_mae_backbone


class MAETaskModel(nn.Module):
    def __init__(
        self,
        param,
        num_channels: int,
        seq_len: int,
        num_classes: int,
        task_type: str,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.task_type = task_type

        self.backbone = build_mae_backbone(param)
        self.backbone.return_image_tokens = True  # need full (B, C, T, E) for patch-token GAP
        embed_dim = self.backbone.embed_dim
        out_dim = 1 if task_type in {"binary", "regression"} else num_classes
        # Head: global-average-pool the patch tokens per channel, concat channels, single Linear.
        self.classifier = nn.Linear(num_channels * embed_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bz, ch_num, seq_len, patch_size = x.shape
        if ch_num != self.num_channels or seq_len != self.seq_len or patch_size != 200:
            raise ValueError(
                f"expected (B, {self.num_channels}, {self.seq_len}, 200), got {tuple(x.shape)}"
            )
        feats = self.backbone(x)                  # (B, C, T, E)
        feats = feats[:, :, 1:, :].mean(dim=2)    # GAP over patch tokens (drop CLS) -> (B, C, E)
        reps = feats.contiguous().view(bz, ch_num * feats.shape[-1])
        out = self.classifier(reps)
        if self.task_type in {"binary", "regression"}:
            return out.reshape(-1)
        return out


def make_task_model(task_name: str, params) -> "MAETaskModel":
    from tasks import TASK_CONFIGS
    cfg = TASK_CONFIGS[task_name]
    return MAETaskModel(
        params,
        num_channels=cfg["channels"],
        seq_len=cfg["segments"],
        num_classes=cfg["num_classes"],
        task_type=cfg["task_type"],
    )
