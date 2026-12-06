"""Pre-render the pilot TUEG dataset into a heatmap-image LMDB (offline cache).

Reads ``pilot_tueg_dataset/`` and, for every record, renders all 19 channels to
heatmap images so pretraining can load images directly instead of computing the
bilinear resize on the fly. Each cache value is a ``(19, 224, 224)`` float16 array
(single-channel; RGB is replicated at load time to save 3x storage). Keys and the
``__keys__ = {"train": [...], "val": [...]}`` split are copied verbatim from the
pilot, so the two LMDBs stay key-aligned.

Rendering (CPU-bound) runs in a worker ``Pool``; the main process is the single
LMDB writer. Keys are consumed in sorted order with ``MDB_APPEND`` so the cache
keeps the pilot's contiguous train/val layout.

Usage:
    python preprocessors/heatmap_cache.py --workers 24
    python preprocessors/heatmap_cache.py --pilot /tmp/pilot --out /tmp/cache --workers 4 --overwrite
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import lmdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from heatmaps.render import signals_to_heatmaps_1ch  # noqa: E402

DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)
DEFAULT_PILOT = DATASETS_ROOT / "preprocessed" / "pilot_tueg_dataset"
DEFAULT_OUT = DATASETS_ROOT / "preprocessed" / "heatmap_cache"

N_CHANNELS = 19
IMAGE_SIZE = 224
PATCH_SIZE = 100

# Per-worker LMDB read handle, opened once in the pool initializer.
_PILOT_ENV: lmdb.Environment | None = None
_PILOT_PATH: str | None = None


def _init_worker(pilot_path: str) -> None:
    global _PILOT_PATH
    _PILOT_PATH = pilot_path


def _pilot_env() -> lmdb.Environment:
    global _PILOT_ENV
    if _PILOT_ENV is None:
        _PILOT_ENV = lmdb.open(_PILOT_PATH, readonly=True, lock=False,
                               readahead=False, meminit=False)
    return _PILOT_ENV


def render_record(key: str) -> tuple[str, bytes]:
    """Load one pilot record, render 19 channel heatmaps -> (19, 224, 224) float16 bytes."""
    import torch  # local import keeps the parent process light before forking

    with _pilot_env().begin() as txn:
        buf = txn.get(key.encode())
    if buf is None:
        raise KeyError(f"missing pilot key {key!r}")
    sample = pickle.loads(buf)["sample"]  # (19, 30, 200) float32 raw µV
    signals = sample.reshape(N_CHANNELS, -1).astype(np.float32) / 100.0
    imgs = signals_to_heatmaps_1ch(
        torch.from_numpy(signals), patch_size=PATCH_SIZE, image_size=IMAGE_SIZE
    )  # (19, 224, 224) float32
    arr = imgs.numpy().astype(np.float16)
    return key, pickle.dumps(arr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the pilot TUEG heatmap cache LMDB.")
    parser.add_argument("--pilot", default=str(DEFAULT_PILOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--map-size", type=int, default=536870912000,  # ~500 GiB
                        help="LMDB map size in bytes")
    parser.add_argument("--chunksize", type=int, default=8,
                        help="Pool.imap chunksize")
    parser.add_argument("--commit-every", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=20000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    pilot_path = str(Path(args.pilot))
    pilot_env = lmdb.open(pilot_path, readonly=True, lock=False, readahead=False, meminit=False)
    with pilot_env.begin() as txn:
        split_keys = pickle.loads(txn.get(b"__keys__"))
    pilot_env.close()

    # Consume keys in sorted order so MDB_APPEND keeps the contiguous train/val layout.
    ordered_keys = sorted(split_keys["train"]) + sorted(split_keys["val"])
    total = len(ordered_keys)
    print(
        f"[heatmap_cache] pilot={pilot_path} train={len(split_keys['train'])} "
        f"val={len(split_keys['val'])} total={total} workers={args.workers}",
        flush=True,
    )

    out_dir = Path(args.out)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keys arrive in sorted order (append=True -> sequential writes). Default durable
    # sync (sync=True) — MDB_NOSYNC raises EIO on this Lustre during the deferred flush.
    out_env = lmdb.open(str(out_dir), map_size=args.map_size)
    started = time.time()
    written = 0

    txn = out_env.begin(write=True)
    try:
        with Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(pilot_path,),
        ) as pool:
            # imap (ordered) preserves sorted-key order -> append=True valid.
            for key, value in pool.imap(render_record, ordered_keys, chunksize=args.chunksize):
                txn.put(key.encode(), value, append=True)
                written += 1
                if written % args.commit_every == 0:
                    txn.commit()
                    txn = out_env.begin(write=True)
                if args.log_every > 0 and written % args.log_every == 0:
                    rate = written / max(time.time() - started, 1e-6)
                    print(f"[heatmap_cache] wrote {written}/{total} ({rate:.0f}/s)", flush=True)
        txn.commit()
    except Exception:
        txn.abort()
        raise

    with out_env.begin(write=True) as txn:
        txn.put(b"__keys__", pickle.dumps(split_keys))
    out_env.close()

    print(
        f"[heatmap_cache] done wrote={written} out={out_dir} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
