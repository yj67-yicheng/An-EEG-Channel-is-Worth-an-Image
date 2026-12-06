'''
    backbone wrapper: shared per-channel MAE encoder + global cross-channel attention
'''

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from mae.basic import mae_vit_base_patch16
from mae.lora import inject_mlp_lora
from mae.global_attn import ChannelTokenAttentionStack
from heatmaps.render import signals_to_images


class MAEHeatmapBackbone(nn.Module):
    """CBraMod-shaped EEG input -> basic MAE per-channel representations.

    Input shape stays compatible with CBraMod downstream loaders:
    (batch, channels, segments, 200). Each channel is flattened to one 1D
    signal, reshaped into the UVH heatmap used by the basic MAE pipeline,
    resized to 224 x 224, replicated to RGB, and encoded with the shared MAE.
    """

    def __init__(
        self,
        param,
        heatmap_patch_size: int = 100,
        image_size: int = 224,
        channel_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.heatmap_patch_size = heatmap_patch_size
        self.channel_batch_size = channel_batch_size or getattr(param, "mae_channel_batch_size", 16)
        self.mae = mae_vit_base_patch16(
            drop_path_rate=getattr(param, "drop_path", 0.0)
        )
        self.embed_dim = 768
        self.return_image_tokens = False

        # LoRA-inject the encoder MLP before loading weights so the checkpoint's
        # lora_A/lora_B keys (from LoRA pretraining) map onto existing parameters.
        if getattr(param, "mae_mlp_lora", False):
            inject_mlp_lora(
                self.mae,
                getattr(param, "lora_rank", 8),
                getattr(param, "lora_alpha", 16.0),
                getattr(param, "lora_dropout", 0.0),
            )

        if getattr(param, "use_pretrained_weights", True):
            ckpt_path = getattr(param, "foundation_dir", "")
            if ckpt_path:
                self.load_info = load_mae_checkpoint(self.mae, ckpt_path)
            else:
                self.load_info = {"loaded": [], "skipped": [], "missing": [], "unexpected": []}
        else:
            self.load_info = {"loaded": [], "skipped": [], "missing": [], "unexpected": []}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.return_image_tokens:
            return self.encode_image_tokens(x)
        return self.encode_channel_tokens(x)

    def encode_image_tokens(self, x: torch.Tensor) -> torch.Tensor:
        bz, ch_num, seq_len, patch_size = x.shape
        signals = x.contiguous().view(bz * ch_num, seq_len * patch_size)
        # channel_batch_size <= 0 (or None) means no chunking: encode all channel-images
        # in one pass, matching the pretraining path (mae/global_attn.py _flat_slices).
        step = self.channel_batch_size or signals.shape[0]
        tokens = []
        for start in range(0, signals.shape[0], step):
            chunk = signals[start : start + step]
            imgs = signals_to_heatmap_images(
                chunk,
                heatmap_patch_size=self.heatmap_patch_size,
                image_size=self.image_size,
            )
            tokens.append(self.mae.forward_features(imgs))
        tokens = torch.cat(tokens, dim=0)
        return tokens.view(bz, ch_num, tokens.shape[1], self.embed_dim)

    def encode_channel_tokens(self, x: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.encode_image_tokens(x)
        return token_embeddings[:, :, 0, :]


class MAEGlobalAttentionBackbone(MAEHeatmapBackbone):
    """Basic MAE per-channel encoder plus trainable global channel attention."""

    def __init__(
        self,
        param,
        heatmap_patch_size: int = 100,
        image_size: int = 224,
        channel_batch_size: int | None = None,
    ) -> None:
        super().__init__(param, heatmap_patch_size, image_size, channel_batch_size)
        self.global_attention = self._make_attention_stack(
            embed_dim=self.embed_dim,
            depth=getattr(param, "global_attn_depth", 2),
            num_heads=getattr(param, "global_attn_num_heads", 12),
            mlp_ratio=getattr(param, "global_attn_mlp_ratio", 4.0),
            max_channels=getattr(param, "global_attn_max_channels", 128),
            dropout=getattr(param, "global_attn_dropout", 0.0),
            attn_dropout=getattr(param, "global_attn_attn_dropout", 0.0),
        )
        if getattr(param, "use_pretrained_weights", True):
            ckpt_path = getattr(param, "foundation_dir", "")
            if ckpt_path:
                self.global_attention_load_info = load_global_attention_checkpoint(
                    self.global_attention,
                    ckpt_path,
                )
            else:
                self.global_attention_load_info = {
                    "loaded": [],
                    "skipped": [],
                    "missing": [],
                    "unexpected": [],
                }
        else:
            self.global_attention_load_info = {
                "loaded": [],
                "skipped": [],
                "missing": [],
                "unexpected": [],
            }

    def _make_attention_stack(self, **kwargs) -> nn.Module:
        """Overridable so subclasses can swap the cross-channel attention stack."""
        return ChannelTokenAttentionStack(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.encode_image_tokens(x)
        updated = self.global_attention(token_embeddings)
        if self.return_image_tokens:
            return updated
        return updated[:, :, 0, :]


def build_mae_backbone(param) -> nn.Module:
    backbone_name = getattr(param, "mae_backbone", "global_attn")
    if backbone_name in {"global", "global_attn", "global_attention"}:
        return MAEGlobalAttentionBackbone(param)
    raise ValueError(f"unknown mae_backbone {backbone_name!r}")


def signals_to_heatmap_images(
    signals: torch.Tensor,
    heatmap_patch_size: int = 100,
    image_size: int = 224,
) -> torch.Tensor:
    """Batch (N, signal_len) of /100-scaled signals -> (N, 3, H, W) images.

    Downstream loaders already divide by 100 (CustomDataset scale=100.0).
    No further normalization here — CBraMod recipe.
    """
    return signals_to_images(signals, patch_size=heatmap_patch_size, image_size=image_size)


def load_mae_checkpoint(model: nn.Module, ckpt_path: str | Path) -> dict:
    ckpt_path = str(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    own = model.state_dict()
    loaded, skipped = [], []
    for key, value in sd.items():
        normalized = key[4:] if key.startswith("mae.") else key
        if normalized in own and own[normalized].shape == value.shape:
            own[normalized] = value
            loaded.append(normalized)
        else:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(own, strict=False)
    return {
        "loaded": loaded,
        "skipped": skipped,
        "missing": list(missing),
        "unexpected": list(unexpected),
        "ckpt_args": ckpt.get("args") if isinstance(ckpt.get("args"), dict) else None,
    }


def load_global_attention_checkpoint(model: nn.Module, ckpt_path: str | Path) -> dict:
    ckpt_path = str(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    own = model.state_dict()
    loaded, skipped = [], []
    prefixes = (
        "global_attention.",
        "module.global_attention.",
        "backbone.global_attention.",
        "module.backbone.global_attention.",
    )
    for key, value in sd.items():
        normalized = None
        if key in own:
            normalized = key
        else:
            for prefix in prefixes:
                if key.startswith(prefix):
                    normalized = key[len(prefix):]
                    break

        if normalized is None:
            continue
        if normalized in own and own[normalized].shape == value.shape:
            own[normalized] = value
            loaded.append(normalized)
        else:
            skipped.append(key)

    missing, unexpected = model.load_state_dict(own, strict=False)
    return {
        "loaded": loaded,
        "skipped": skipped,
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
