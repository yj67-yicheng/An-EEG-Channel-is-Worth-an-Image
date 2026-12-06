from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import random
import shutil
import time
import warnings
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import lmdb
import mne
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)


SELECTED_CHANNELS = {
    "01_tcp_ar": [
        "EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF",
        "EEG C3-REF", "EEG C4-REF", "EEG P3-REF", "EEG P4-REF",
        "EEG O1-REF", "EEG O2-REF", "EEG F7-REF", "EEG F8-REF",
        "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF",
        "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF",
    ],
    "02_tcp_le": [
        "EEG FP1-LE", "EEG FP2-LE", "EEG F3-LE", "EEG F4-LE",
        "EEG C3-LE", "EEG C4-LE", "EEG P3-LE", "EEG P4-LE",
        "EEG O1-LE", "EEG O2-LE", "EEG F7-LE", "EEG F8-LE",
        "EEG T3-LE", "EEG T4-LE", "EEG T5-LE", "EEG T6-LE",
        "EEG FZ-LE", "EEG CZ-LE", "EEG PZ-LE",
    ],
    "03_tcp_ar_a": [
        "EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF",
        "EEG C3-REF", "EEG C4-REF", "EEG P3-REF", "EEG P4-REF",
        "EEG O1-REF", "EEG O2-REF", "EEG F7-REF", "EEG F8-REF",
        "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF",
        "EEG FZ-REF", "EEG CZ-REF", "EEG PZ-REF",
    ],
}

TARGET_SFREQ = 200
WINDOW_SECONDS = 30
TRIM_SECONDS = 60
MIN_SECONDS = 300
AMPLITUDE_UV_LIMIT = 100


@dataclass(frozen=True)
class ShardTask:
    shard_id: int
    paths: list[str]
    out_dir: str
    map_size: int
    log_every: int


def iter_edf_files(root: Path) -> list[str]:
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith(".edf"):
                paths.append(str(Path(dirpath) / filename))
    return paths


def selected_channels_for(file_path: str) -> list[str] | None:
    for montage, channels in SELECTED_CHANNELS.items():
        if montage in file_path:
            return channels
    return None


def preprocess_recording(file_path: str, db: lmdb.Environment, keys: list[str]) -> int:
    channels = selected_channels_for(file_path)
    if channels is None:
        return 0

    raw = mne.io.read_raw_edf(file_path, preload=False, verbose="ERROR")
    if any(ch not in raw.info["ch_names"] for ch in channels):
        raw.close()
        return 0
    if raw.n_times / raw.info["sfreq"] < MIN_SECONDS:
        raw.close()
        return 0

    raw.pick_channels(channels, ordered=True)
    raw.load_data(verbose="ERROR")
    raw.resample(TARGET_SFREQ, verbose="ERROR")
    raw.filter(l_freq=0.3, h_freq=75, verbose="ERROR")
    raw.notch_filter(60, verbose="ERROR")

    data = raw.get_data(units="uV", verbose="ERROR").astype(np.float32, copy=False)
    raw.close()

    points = data.shape[1]
    window_points = WINDOW_SECONDS * TARGET_SFREQ
    trim_points = TRIM_SECONDS * TARGET_SFREQ
    if points < MIN_SECONDS * TARGET_SFREQ:
        return 0

    remainder = points % window_points
    end = points - (remainder + trim_points)
    if end <= trim_points:
        return 0

    data = data[:, trim_points:end]
    n_windows = data.shape[1] // window_points
    if n_windows <= 0:
        return 0

    windows = data[:, : n_windows * window_points].reshape(
        len(channels),
        n_windows,
        WINDOW_SECONDS,
        TARGET_SFREQ,
    )
    windows = windows.transpose(1, 0, 2, 3)

    stem = Path(file_path).stem
    short_hash = hashlib.sha1(file_path.encode("utf-8")).hexdigest()[:10]
    written = 0
    txn = db.begin(write=True)
    try:
        for idx, sample in enumerate(windows):
            if np.max(np.abs(sample)) >= AMPLITUDE_UV_LIMIT:
                continue
            key = f"{stem}_{short_hash}_{idx}"
            txn.put(key.encode(), pickle.dumps(np.ascontiguousarray(sample)))
            keys.append(key)
            written += 1
            if written % 128 == 0:
                txn.commit()
                txn = db.begin(write=True)
        txn.commit()
    except Exception:
        txn.abort()
        raise
    return written


def run_shard(task: ShardTask) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    mne.set_log_level("ERROR")

    shard_dir = Path(task.out_dir) / f"shard_{task.shard_id:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    db = lmdb.open(str(shard_dir), map_size=task.map_size)
    keys: list[str] = []
    stats = {
        "shard": task.shard_id,
        "files": len(task.paths),
        "processed": 0,
        "samples": 0,
        "errors": 0,
        "started_at": time.time(),
        "finished_at": None,
    }

    for idx, file_path in enumerate(task.paths, start=1):
        try:
            stats["samples"] += preprocess_recording(file_path, db, keys)
        except Exception as exc:
            stats["errors"] += 1
            print(f"[shard {task.shard_id:03d}] skip {file_path}: {exc}", flush=True)
        stats["processed"] = idx
        if task.log_every > 0 and idx % task.log_every == 0:
            elapsed = time.time() - stats["started_at"]
            rate = idx / max(elapsed, 1.0)
            print(
                f"[shard {task.shard_id:03d}] files={idx}/{len(task.paths)} "
                f"samples={stats['samples']} errors={stats['errors']} "
                f"rate={rate:.3f} files/s",
                flush=True,
            )

    with db.begin(write=True) as txn:
        txn.put(b"__keys__", pickle.dumps(keys))
    db.close()

    stats["finished_at"] = time.time()
    elapsed = stats["finished_at"] - stats["started_at"]
    print(
        f"[shard {task.shard_id:03d}] done files={stats['processed']} "
        f"samples={stats['samples']} errors={stats['errors']} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel sharded TUEG LMDB preprocessing.")
    parser.add_argument("--root", default=str(DATASETS_ROOT / "tuh_eeg" / "v2.0.1" / "edf"))
    parser.add_argument("--out", default=str(DATASETS_ROOT / "preprocessed" / "tueg_lmdb_shards"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--shards", type=int, default=24)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--map-size-per-shard", type=int, default=549755813888)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.shards < 1:
        raise ValueError("--workers and --shards must be >= 1")

    root = Path(args.root)
    out_dir = Path(args.out)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    file_paths = sorted(iter_edf_files(root))
    rng = random.Random(args.seed)
    rng.shuffle(file_paths)
    if args.limit > 0:
        file_paths = file_paths[: args.limit]

    shard_paths = [[] for _ in range(args.shards)]
    for idx, file_path in enumerate(file_paths):
        shard_paths[idx % args.shards].append(file_path)

    tasks = [
        ShardTask(
            shard_id=shard_id,
            paths=paths,
            out_dir=str(out_dir),
            map_size=args.map_size_per_shard,
            log_every=args.log_every,
        )
        for shard_id, paths in enumerate(shard_paths)
    ]

    started = time.time()
    print(
        f"[preprocess_tueg_parallel] files={len(file_paths)} shards={args.shards} "
        f"workers={args.workers} out={out_dir}",
        flush=True,
    )
    with Pool(processes=args.workers) as pool:
        results = pool.map(run_shard, tasks)

    total_samples = sum(item["samples"] for item in results)
    total_errors = sum(item["errors"] for item in results)
    summary = {
        "files": len(file_paths),
        "shards": args.shards,
        "workers": args.workers,
        "samples": total_samples,
        "errors": total_errors,
        "elapsed_seconds": round(time.time() - started, 2),
        "results": results,
    }
    (out_dir / "_summary.pkl").write_bytes(pickle.dumps(summary))
    print(
        f"[preprocess_tueg_parallel] done samples={total_samples} "
        f"errors={total_errors} elapsed={summary['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
