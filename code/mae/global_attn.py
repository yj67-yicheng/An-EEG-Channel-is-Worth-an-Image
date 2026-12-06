"""Global-attention layers for MAE channel representations.

The basic MAE path encodes each EEG channel independently. This module adds
cross-channel attention while preserving the MAE token axis: pooled channel
summaries produce query/key weights, and full MAE token embeddings are used as
values so downstream and reconstruction paths can keep MAE-compatible shapes.
"""

from __future__ import annotations 

from functools import partial   # partial(fn, arg)

import torch
import torch.nn as nn
# from timm.models.vision_transformer import Block

from mae.basic import _init_mae_linear, mae_vit_base_patch16


def _check_channel_token_shape(
    t: "torch.Tensor", expected_embed_dim: int, max_channels: int
) -> tuple[int, int, int, int]:
    """Validate (batch, channels, tokens, embed_dim) shape, return the four dims."""
    if t.ndim != 4:
        raise ValueError(
            "token_embeddings must be shaped "
            "(batch, channels, tokens, embed_dim), "
            f"got {tuple(t.shape)}"
        )
    batch_size, channels, tokens, embed_dim = t.shape
    if embed_dim != expected_embed_dim:
        raise ValueError(f"expected embed_dim={expected_embed_dim}, got {embed_dim}")
    if channels > max_channels:
        raise ValueError(
            f"got {channels} channels, but max_channels={max_channels}"
        )
    return batch_size, channels, tokens, embed_dim


class ChannelTokenAttention(nn.Module):
    """Token-preserving self-attention over EEG channels.

    Args:
        token_embeddings: Tensor shaped ``(batch, channels, tokens, embed_dim)``.

    Query/key are computed from one pooled summary per channel. Value is computed
    from the full token tensor, and the resulting channel attention matrix is
    applied to every token position. Output shape matches input shape.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        max_channels: int = 128,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if max_channels < 1:
            raise ValueError("max_channels must be >= 1")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.max_channels = max_channels

        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, channels, tokens, embed_dim = _check_channel_token_shape(
            token_embeddings, self.embed_dim, self.max_channels
        )

        pooled = self._pool_for_qk(token_embeddings)
        q = self.q(pooled).view(batch_size, channels, self.num_heads, self.head_dim)
        k = self.k(pooled).view(batch_size, channels, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)

        v = self.v(token_embeddings).view(
            batch_size,
            channels,
            tokens,
            self.num_heads,
            self.head_dim,
        )
        v = v.permute(0, 3, 1, 2, 4)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = torch.einsum("bhij,bhjtd->bhitd", attn, v)
        out = out.permute(0, 2, 3, 1, 4).reshape(
            batch_size,
            channels,
            tokens,
            embed_dim,
        )
        return self.proj_drop(self.proj(out))

    @staticmethod
    def _pool_for_qk(token_embeddings: torch.Tensor) -> torch.Tensor:
        if token_embeddings.shape[2] > 1:
            return token_embeddings[:, :, 1:, :].mean(dim=2)    # drop CLS token
        return token_embeddings.mean(dim=2)


class ChannelTokenBlock(nn.Module):
    """Transformer block using channel attention over full MAE token values."""

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        max_channels: int = 128,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = norm_layer(embed_dim)
        self.attn = self._make_attention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            max_channels=max_channels,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )
        self.norm2 = norm_layer(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def _make_attention(self, **kwargs) -> nn.Module:
        """Overridable so subclasses can swap the channel-attention variant."""
        return ChannelTokenAttention(**kwargs)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        token_embeddings = token_embeddings + self.attn(self.norm1(token_embeddings))
        token_embeddings = token_embeddings + self.mlp(self.norm2(token_embeddings))
        return token_embeddings


class ChannelTokenAttentionStack(nn.Module):
    """Stacked channel attention that preserves MAE token embeddings."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 2,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        max_channels: int = 128,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("global attention depth must be >= 1")
        if max_channels < 1:
            raise ValueError("max_channels must be >= 1")
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.embed_dim = embed_dim
        self.max_channels = max_channels
        self.channel_embed = nn.Parameter(torch.zeros(1, max_channels, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                self._make_block(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    max_channels=max_channels,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self._init_weights()

    def _make_block(self, **kwargs) -> nn.Module:
        """Overridable so subclasses can swap the channel-attention block variant."""
        return ChannelTokenBlock(**kwargs)

    def _init_weights(self) -> None:
        nn.init.normal_(self.channel_embed, std=0.02)
        self.apply(_init_mae_linear)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, channels, tokens, embed_dim = _check_channel_token_shape(
            token_embeddings, self.embed_dim, self.max_channels
        )

        x = token_embeddings + self.channel_embed[:, :channels, :, :]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class GlobalAttentionMAE(nn.Module):
    """MAE image encoder followed by global channel attention.

    This class accepts precomputed channel heatmap images shaped
    ``(batch, channels, 3, height, width)``. Downstream code that starts from
    raw EEG tensors can use ``MAEGlobalAttentionBackbone`` in
    ``models.backbone``.
    """

    def __init__(
        self,
        mae: nn.Module | None = None,
        embed_dim: int = 768,
        global_depth: int = 2,
        global_num_heads: int = 12,
        global_mlp_ratio: float = 4.0,
        max_channels: int = 128,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        channel_batch_size: int | None = None,
    ) -> None:
        super().__init__()
        self.mae = mae if mae is not None else mae_vit_base_patch16()
        self.embed_dim = embed_dim
        self.channel_batch_size = channel_batch_size
        self.global_attention = self._make_attention_stack(
            embed_dim=embed_dim,
            depth=global_depth,
            num_heads=global_num_heads,
            mlp_ratio=global_mlp_ratio,
            max_channels=max_channels,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

    def _make_attention_stack(self, **kwargs) -> nn.Module:
        """Overridable so subclasses can swap the cross-channel attention stack."""
        return ChannelTokenAttentionStack(**kwargs)

    def _make_noise(
        self,
        batch_size: int,
        channels: int,
        num_patches: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Per-encode masking noise, or ``None`` to mask each channel independently.

        Subclasses that need cross-channel token alignment (e.g. token-wise
        attention) return a ``(batch*channels, num_patches)`` tensor that is
        identical across the channels of each sample.
        """
        return None

    def _flatten_channel_images(
        self,
        imgs: torch.Tensor,
    ) -> tuple[int, int, torch.Tensor]:
        if imgs.ndim != 5:
            raise ValueError(
                "imgs must be shaped (batch, channels, 3, height, width), "
                f"got {tuple(imgs.shape)}"
            )
        batch_size, channels, image_channels, height, width = imgs.shape
        flat = imgs.reshape(batch_size * channels, image_channels, height, width)
        return batch_size, channels, flat

    def _flat_slices(self, total: int):
        chunk_size = self.channel_batch_size or total
        if chunk_size < 1:
            raise ValueError("channel_batch_size must be >= 1")
        for start in range(0, total, chunk_size):
            yield start, min(start + chunk_size, total)

    def forward_features(
        self,
        imgs: torch.Tensor,
        return_global: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, channels, flat = self._flatten_channel_images(imgs)
        feats = []
        for start, end in self._flat_slices(flat.shape[0]):
            feats.append(self.mae.forward_features(flat[start:end]))
        feats = torch.cat(feats, dim=0)
        token_embeddings = feats.reshape(batch_size, channels, feats.shape[1], -1)
        updated = self.global_attention(token_embeddings)
        if return_global:
            return updated, updated[:, :, 0, :].mean(dim=1)
        return updated

    def forward_reconstruction(
        self,
        imgs: torch.Tensor,
        mask_ratio: float = 0.75,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Masked reconstruction with cross-channel conditioning.

        Returns:
            ``loss`` scalar, predictions shaped
            ``(batch, channels, patches, patch_dim)``, and masks shaped
            ``(batch, channels, patches)``.
        """

        batch_size, channels, flat = self._flatten_channel_images(imgs)
        noise = self._make_noise(
            batch_size,
            channels,
            self.mae.patch_embed.num_patches,
            flat.device,
        )
        latents, masks, ids_restores = [], [], []
        for start, end in self._flat_slices(flat.shape[0]):
            latent, mask, ids_restore = self.mae.forward_encoder(
                flat[start:end],
                mask_ratio,
                noise=None if noise is None else noise[start:end],
            )
            latents.append(latent)
            masks.append(mask)
            ids_restores.append(ids_restore)

        latent = torch.cat(latents, dim=0)
        mask = torch.cat(masks, dim=0)
        ids_restore = torch.cat(ids_restores, dim=0)

        token_embeddings = latent.reshape(batch_size, channels, latent.shape[1], -1)
        conditioned_latent = self.global_attention(token_embeddings).reshape(
            batch_size * channels,
            latent.shape[1],
            -1,
        )

        preds = []
        weighted_loss = flat.new_zeros(())
        normalizer = flat.new_zeros(())
        for start, end in self._flat_slices(flat.shape[0]):
            pred = self.mae.forward_decoder(
                conditioned_latent[start:end],
                ids_restore[start:end],
            )
            chunk_mask = mask[start:end]
            chunk_loss = self.mae.forward_loss(flat[start:end], pred, chunk_mask)
            chunk_weight = chunk_mask.sum()
            weighted_loss = weighted_loss + chunk_loss * chunk_weight
            normalizer = normalizer + chunk_weight
            preds.append(pred)

        loss = weighted_loss / normalizer.clamp_min(1.0)
        pred = torch.cat(preds, dim=0).reshape(batch_size, channels, *preds[0].shape[1:])
        mask = mask.reshape(batch_size, channels, -1)
        return loss, pred, mask

    def forward(
        self,
        imgs: torch.Tensor,
        mask_ratio: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask_ratio is not None:
            return self.forward_reconstruction(imgs, mask_ratio=mask_ratio)
        return self.forward_features(imgs)


def global_attention_mae_vit_base_patch16(**kwargs) -> GlobalAttentionMAE:
    return GlobalAttentionMAE(mae=mae_vit_base_patch16(), **kwargs)
