"""TUEG heatmap datasets for channel-independent and global-attention MAE pretraining.

Reads one of three LMDB layouts (auto-detected):

* **Full shards** (``preprocessors/tueg_parallel.py``): sharded dirs, flat ``__keys__``
  list, each value a ``(19, 30, 200)`` float32 raw-µV array.
* **Pilot** (``preprocessors/pilot_tueg.py``): one LMDB, ``__keys__`` is a
  ``{"train": [...], "val": [...]}`` dict, each value ``{"sample": (19,30,200),
  "recording": str}``. Pass ``mode="train"`` / ``"val"``.
* **Heatmap cache** (``preprocessors/heatmap_cache.py``): one LMDB, same split dict,
  each value a pre-rendered ``(19, 224, 224)`` float16 array. Use the ``*Cache*``
  dataset classes. Pass ``mode=``.

On-the-fly classes render per channel:
    (6000,) float32  ->  /100 scaling (CBraMod 'unit 100 µV' recipe)
                      ->  heatmaps.render.signal_to_image(patch_size=100) -> (3, H, W)
The cache classes skip rendering and just RGB-replicate the stored single-channel image.
Channel-independent classes yield ``(3, H, W)`` per channel; multi-channel classes yield
``(19, 3, H, W)`` per record — identical shapes for the cache and on-the-fly variants.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

from heatmaps.render import signal_to_image, signals_to_images

N_CHANNELS = 19
SIGNAL_LEN = 6000  # 30 * 200
_LMDB_ENV_CACHE: dict[str, lmdb.Environment] = {}


class _ShardedRecordDataset(Dataset):
    """Shared shard discovery, split-aware key loading, and lazy env handling."""

    def __init__(self, lmdb_path: str, mode: str | None = None) -> None:
        super().__init__()
        self.lmdb_path = lmdb_path
        self.mode = mode
        self.lmdb_paths = discover_lmdb_paths(lmdb_path)

        self.samples: list[tuple[int, str]] = []
        for shard_idx, path in enumerate(self.lmdb_paths):
            keys = read_lmdb_keys(path)
            if isinstance(keys, dict):
                if mode is None:
                    raise ValueError(
                        f"LMDB {path} has a train/val split; pass mode='train' or 'val'"
                    )
                if mode not in keys:
                    raise KeyError(f"mode {mode!r} not in split keys {list(keys)}")
                keys = keys[mode]
            elif mode is not None:
                raise ValueError(
                    f"mode={mode!r} given but LMDB {path} has a flat key list (no split)"
                )
            self.samples.extend((shard_idx, key) for key in keys)

        self._envs: list[lmdb.Environment | None] = [None] * len(self.lmdb_paths)

    def _ensure_env(self, shard_idx: int) -> lmdb.Environment:
        env = self._envs[shard_idx]
        if env is None:
            env = open_cached_lmdb(self.lmdb_paths[shard_idx])
            self._envs[shard_idx] = env
        return env

    def _raw(self, sample_idx: int):
        shard_idx, key = self.samples[sample_idx]
        env = self._ensure_env(shard_idx)
        with env.begin() as txn:
            buf = txn.get(key.encode())
        if buf is None:
            raise KeyError(f"missing sample key {key!r} in shard {self.lmdb_paths[shard_idx]}")
        return pickle.loads(buf)


def _unwrap_sample(raw):
    """Pilot records wrap the array in a dict; full-shard records are bare arrays."""
    return raw["sample"] if isinstance(raw, dict) else raw


class TUEGHeatmapDataset(_ShardedRecordDataset):
    """Channel-independent: one record -> N_CHANNELS heatmap images, rendered on the fly."""

    def __init__(
        self,
        lmdb_path: str,
        mode: str | None = None,
        image_size: int = 224,
        patch_size: int = 100,
    ) -> None:
        super().__init__(lmdb_path, mode)
        self.image_size = image_size
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.samples) * N_CHANNELS

    def __getitem__(self, idx: int) -> torch.Tensor:
        sample_idx, ch_idx = divmod(idx, N_CHANNELS)
        arr = _unwrap_sample(self._raw(sample_idx))
        signal = arr[ch_idx].reshape(-1).astype(np.float32)
        return signal_to_image_tensor(signal, self.image_size, self.patch_size)


class TUEGMultiChannelHeatmapDataset(TUEGHeatmapDataset):
    """TUEG heatmaps grouped by record for global channel-attention pretraining.

    Each item is shaped ``(19, 3, image_size, image_size)``. This keeps all
    channel images from one EEG sample together so the global-attention MAE can
    learn cross-channel structure during reconstruction pretraining.
    """

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = _unwrap_sample(self._raw(idx))
        imgs = [
            signal_to_image_tensor(
                arr[ch_idx].reshape(-1).astype(np.float32),
                self.image_size,
                self.patch_size,
            )
            for ch_idx in range(N_CHANNELS)
        ]
        return torch.stack(imgs, dim=0)


class TUEGMultiChannelRawDataset(_ShardedRecordDataset):
    """Record-grouped raw signal reader for the pilot dataset (no heatmap rendering).

    GPU-side rendering (reshape + bilinear upsample to 224²) happens in the
    training loop after H2D transfer — identical to the downstream fine-tuning
    path in ``models/backbone.py``. Yielded tensors are shaped ``(19, 6000)``
    float32, pre-scaled ``/100`` (CBraMod recipe). Pass ``mode="train"/"val"``
    for the split-keyed pilot LMDB.

    Use with ``pretrain.py --dataset-kind pilot_raw --mae-backbone global_attn``.
    """

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = _unwrap_sample(self._raw(idx))  # (19, 30, 200) float32 µV
        # Flatten segments: (19, 30*200) = (19, 6000); scale to '100 µV unit'.
        return torch.from_numpy(
            arr.reshape(N_CHANNELS, -1).astype(np.float32) / 100.0
        )


class TUEGHeatmapCacheDataset(_ShardedRecordDataset):
    """Channel-independent reader for the offline heatmap cache (no on-the-fly render).

    Each record holds a ``(19, 224, 224)`` float16 array (single-channel heatmaps,
    ``/100`` already applied at cache-build time). One record yields N_CHANNELS RGB
    images, shapes identical to :class:`TUEGHeatmapDataset`.
    """

    def __init__(
        self,
        lmdb_path: str,
        mode: str | None = None,
        image_size: int = 224,
        patch_size: int = 100,
    ) -> None:
        # image_size/patch_size kept for constructor parity; the cache is pre-rendered.
        super().__init__(lmdb_path, mode)

    def __len__(self) -> int:
        return len(self.samples) * N_CHANNELS

    def __getitem__(self, idx: int) -> torch.Tensor:
        sample_idx, ch_idx = divmod(idx, N_CHANNELS)
        arr = self._raw(sample_idx)  # (19, 224, 224) float16
        img = torch.from_numpy(np.asarray(arr[ch_idx], dtype=np.float32))  # (224, 224)
        return img.unsqueeze(0).expand(3, -1, -1).contiguous()


class TUEGMultiChannelHeatmapCacheDataset(TUEGHeatmapCacheDataset):
    """Record-grouped reader for the offline heatmap cache. Items are ``(19, 3, H, W)``."""

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = np.asarray(self._raw(idx), dtype=np.float32)  # (19, 224, 224)
        return torch.from_numpy(arr).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()


def discover_lmdb_paths(lmdb_path: str) -> list[str]:
    path = Path(lmdb_path)
    if (path / "data.mdb").exists():
        return [str(path)]

    shard_paths = sorted(
        str(child)
        for child in path.iterdir()
        if child.is_dir() and (child / "data.mdb").exists()
    )
    if not shard_paths:
        raise FileNotFoundError(f"no LMDB data.mdb found at {path} or its shard directories")
    return shard_paths


def read_lmdb_keys(path: str):
    """Return the unpickled ``__keys__`` object (a flat list or a {split: [...]} dict)."""
    cached = _LMDB_ENV_CACHE.get(path)
    env = cached
    if env is None:
        env = lmdb.open(path, readonly=True, lock=False, readahead=False,
                        meminit=False)
    try:
        with env.begin() as txn:
            raw_keys = txn.get(b"__keys__")
            if raw_keys is None:
                raise KeyError(f"missing __keys__ in LMDB shard {path}")
            return pickle.loads(raw_keys)
    finally:
        if cached is None:
            env.close()


def open_cached_lmdb(path: str) -> lmdb.Environment:
    env = _LMDB_ENV_CACHE.get(path)
    if env is None:
        env = lmdb.open(path, readonly=True, lock=False, readahead=False,
                        meminit=False)
        _LMDB_ENV_CACHE[path] = env
    return env


def signal_to_image_tensor(signal: np.ndarray, image_size: int,
                           patch_size: int) -> torch.Tensor:
    """1D signal (raw µV from LMDB) -> (3, image_size, image_size) float32 tensor.

    Scales by /100 (CBraMod 'unit 100 µV' recipe) then renders via shared helper.
    No z-score — amplitude carries class-relevant information.
    """
    signal = np.asarray(signal, dtype=np.float32) / 100.0
    return signal_to_image(signal, patch_size=patch_size, image_size=image_size)
