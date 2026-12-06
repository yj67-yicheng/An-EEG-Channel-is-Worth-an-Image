from __future__ import annotations

import math
import os
import pickle
import re
from pathlib import Path
from typing import Iterable, Sequence

import lmdb
import numpy as np
from scipy import signal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)
DOWNSTREAM_ROOT = Path(
    os.environ.get(
        "BRAIN_VISION_RAW_DOWNSTREAM_ROOT",
        DATASETS_ROOT / "downstream_datasets",
    )
)
PREPROCESSED_ROOT = Path(
    os.environ.get(
        "BRAIN_VISION_DOWNSTREAM_ROOT",
        DATASETS_ROOT / "preprocessed" / "downstream",
    )
)
DST_FS = 200


class LMDBDatasetWriter:
    """Write downstream samples with a shared CBraMod-compatible contract."""

    def __init__(
        self,
        path: str | Path,
        map_size: int,
        meta: dict | None = None,
        commit_every: int = 512,
    ) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.env = lmdb.open(str(self.path), map_size=map_size)
        self.txn = self.env.begin(write=True)
        self.keys: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        self.meta = meta or {}
        self.commit_every = commit_every
        self._pending = 0

    def put(
        self,
        split: str,
        key: str,
        sample: np.ndarray,
        label: int | float,
        **extra: object,
    ) -> None:
        if split not in self.keys:
            raise ValueError(f"unknown split {split!r}")
        sample = np.asarray(sample, dtype=np.float32)
        record = {"sample": sample, "label": label}
        record.update(extra)
        key = sanitize_key(key)
        self.txn.put(key.encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        self.keys[split].append(key)
        self._pending += 1
        if self._pending >= self.commit_every:
            self.txn.commit()
            self.txn = self.env.begin(write=True)
            self._pending = 0

    def close(self) -> None:
        self.txn.put(
            b"__keys__",
            pickle.dumps(self.keys, protocol=pickle.HIGHEST_PROTOCOL),
        )
        self.txn.put(
            b"__meta__",
            pickle.dumps(self.meta, protocol=pickle.HIGHEST_PROTOCOL),
        )
        self.txn.commit()
        self.env.sync()
        self.env.close()

    def __enter__(self) -> "LMDBDatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.txn.abort()
            self.env.close()
            return
        self.close()


def sanitize_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", value)


def list_files(root: str | Path, suffixes: str | tuple[str, ...]) -> list[Path]:
    root = Path(root)
    if isinstance(suffixes, str):
        suffixes = (suffixes,)
    suffixes = tuple(s.lower() for s in suffixes)
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith(suffixes)
    )


def split_by_counts(
    items: Sequence[Path | str],
    train_count: int,
    val_count: int,
) -> dict[str, list[Path | str]]:
    return {
        "train": list(items[:train_count]),
        "val": list(items[train_count : train_count + val_count]),
        "test": list(items[train_count + val_count :]),
    }


def split_by_ratio(
    items: Sequence[Path | str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[str, list[Path | str]]:
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return split_by_counts(items, n_train, n_val)


def trim_and_patch(
    data: np.ndarray,
    segment_seconds: int,
    fs: int = DST_FS,
) -> np.ndarray:
    """Convert C x T data into N x C x segment_seconds x fs samples."""

    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"expected C x T data, got shape {data.shape}")
    segment_points = int(segment_seconds * fs)
    usable = data.shape[1] // segment_points * segment_points
    if usable <= 0:
        return np.empty((0, data.shape[0], segment_seconds, fs), dtype=np.float32)
    data = data[:, :usable]
    return data.reshape(data.shape[0], -1, segment_seconds, fs).transpose(1, 0, 2, 3)


def fixed_length_patch(
    data: np.ndarray,
    segment_seconds: int,
    fs: int = DST_FS,
) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    expected = segment_seconds * fs
    if data.ndim != 2:
        raise ValueError(f"expected C x T data, got shape {data.shape}")
    if data.shape[1] != expected:
        raise ValueError(f"expected {expected} points, got {data.shape[1]}")
    return data.reshape(data.shape[0], segment_seconds, fs)


def ensure_points(data: np.ndarray, points: int, axis: int = -1) -> np.ndarray:
    """Trim, pad, or resample an array to a fixed length along one axis."""

    data = np.asarray(data, dtype=np.float32)
    current = data.shape[axis]
    if current == points:
        return data
    if current > points:
        slc = [slice(None)] * data.ndim
        slc[axis] = slice(0, points)
        return data[tuple(slc)]
    pad_width = [(0, 0)] * data.ndim
    pad_width[axis] = (0, points - current)
    return np.pad(data, pad_width, mode="constant")


def resample_array(
    data: np.ndarray,
    src_fs: float,
    dst_fs: int = DST_FS,
    axis: int = -1,
) -> np.ndarray:
    if abs(float(src_fs) - dst_fs) < 1e-6:
        return np.asarray(data, dtype=np.float32)
    rounded = int(round(float(src_fs)))
    if abs(float(src_fs) - rounded) < 1e-6:
        gcd = math.gcd(rounded, dst_fs)
        return signal.resample_poly(data, dst_fs // gcd, rounded // gcd, axis=axis).astype(
            np.float32
        )
    out_len = int(round(data.shape[axis] * dst_fs / float(src_fs)))
    return signal.resample(data, out_len, axis=axis).astype(np.float32)


def require_channels(ch_names: Sequence[str], channels: Sequence[str]) -> None:
    missing = [ch for ch in channels if ch not in ch_names]
    if missing:
        raise KeyError(f"missing channels: {missing}")


def channel_index(ch_names: Sequence[str], name: str) -> int:
    if name in ch_names:
        return ch_names.index(name)
    candidates = [f"{name}-0", f"{name}-1", f"{name}-2"]
    for candidate in candidates:
        if candidate in ch_names:
            return ch_names.index(candidate)
    raise KeyError(name)


def bipolar_reference(
    raw_data: np.ndarray,
    ch_names: Sequence[str],
    pairs: Sequence[tuple[str, str]],
) -> np.ndarray:
    out = []
    for left, right in pairs:
        out.append(raw_data[channel_index(ch_names, left)] - raw_data[channel_index(ch_names, right)])
    return np.asarray(out, dtype=np.float32)


def write_segmented_recording(
    writer: LMDBDatasetWriter,
    split: str,
    key_prefix: str,
    data: np.ndarray,
    label: int | float,
    segment_seconds: int,
    max_segments: int = -1,
    **extra: object,
) -> int:
    samples = trim_and_patch(data, segment_seconds=segment_seconds)
    if max_segments > 0:
        samples = samples[:max_segments]
    for idx, sample in enumerate(samples):
        writer.put(split, f"{key_prefix}-{idx}", sample, label, **extra)
    return int(samples.shape[0])


def summarize_counts(keys: dict[str, list[str]]) -> str:
    return " ".join(f"{split}={len(values)}" for split, values in keys.items())


def file_stem(path: Path) -> str:
    return path.name.rsplit(".", 1)[0]


def cap_items(items: Iterable[Path], limit: int) -> list[Path]:
    items = list(items)
    return items if limit <= 0 else items[:limit]
