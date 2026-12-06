"""Build the offline pilot TUEG dataset from the existing full-TUEG LMDB shards.

Takes the first ``--pilot-frac`` (default 20%) of the full TUEG windows and splits
them into a contiguous train block (first ``--train-frac``, default 15% of total)
and a contiguous val block (the remainder of the pilot, default 5% of total).

The split is **recording-grouped**: every 30 s window of one EEG recording shares
the key prefix ``{stem}_{hash}`` (full key ``{stem}_{hash}_{idx}``), and whole
recordings are kept together, so no recording appears in both train and val
(leakage-free). The two cut points round to the nearest recording boundary.

Records are **re-keyed** with a zero-padded sequential index in pilot order (train
range, then val range). Because LMDB iterates in key-sort order, this makes train
and val each a contiguous physical key range (sequential reads); writes use
``MDB_APPEND``. Each value is ``{"sample": (19, 30, 200) float32, "recording":
"{stem}_{hash}"}`` so the source recording is recoverable for the disjointness audit.

Output layout (one LMDB):
    pilot_tueg_dataset/
        data.mdb / lock.mdb
        __keys__  ->  {"train": [...], "val": [...]}   (pickled)

Usage:
    python preprocessors/pilot_tueg.py --overwrite
    python preprocessors/pilot_tueg.py --shards-limit 2 --out /tmp/pilot_smoke --overwrite
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import lmdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.tueg import discover_lmdb_paths, read_lmdb_keys  # noqa: E402

DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)
DEFAULT_SHARDS_ROOT = DATASETS_ROOT / "preprocessed" / "tueg_lmdb_shards"
DEFAULT_OUT = DATASETS_ROOT / "preprocessed" / "pilot_tueg_dataset"

KEY_WIDTH = 9  # zero-padded sequential key width; 9 digits covers >1e9 records


def recording_prefix(key: str) -> str:
    """Strip the trailing ``_{window_idx}`` -> ``{stem}_{hash}`` recording id."""
    return key.rsplit("_", 1)[0]


def group_into_recordings(keys: list[tuple[int, str]]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Group (shard_idx, key) entries into recordings, preserving first-appearance order.

    Returns a list of (recording_prefix, [members]) in encounter order.
    """
    order: list[str] = []
    groups: dict[str, list[tuple[int, str]]] = {}
    for shard_idx, key in keys:
        prefix = recording_prefix(key)
        if prefix not in groups:
            groups[prefix] = []
            order.append(prefix)
        groups[prefix].append((shard_idx, key))
    return [(prefix, groups[prefix]) for prefix in order]


def assign_splits(
    recordings: list[tuple[str, list[tuple[int, str]]]],
    train_frac: float,
    pilot_frac: float,
) -> tuple[list[tuple[str, list[tuple[int, str]]]], list[tuple[str, list[tuple[int, str]]]]]:
    """Walk recordings in order, cutting at recording boundaries near the window targets."""
    total = sum(len(members) for _, members in recordings)
    target_train = train_frac * total
    target_pilot = pilot_frac * total

    train: list[tuple[str, list[tuple[int, str]]]] = []
    val: list[tuple[str, list[tuple[int, str]]]] = []
    cum = 0
    for rec in recordings:
        members = rec[1]
        if cum < target_train:
            train.append(rec)
        elif cum < target_pilot:
            val.append(rec)
        else:
            break
        cum += len(members)
    return train, val


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the offline pilot TUEG LMDB.")
    parser.add_argument("--shards-root", default=str(DEFAULT_SHARDS_ROOT),
                        help="root of the full TUEG LMDB shards")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--train-frac", type=float, default=0.15,
                        help="fraction of ALL windows assigned to train")
    parser.add_argument("--pilot-frac", type=float, default=0.20,
                        help="fraction of ALL windows in the pilot (train + val)")
    parser.add_argument("--shards-limit", type=int, default=-1,
                        help="use only the first N shards (smoke testing)")
    parser.add_argument("--map-size", type=int, default=161061273600,  # ~150 GiB
                        help="LMDB map size in bytes")
    parser.add_argument("--commit-every", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=20000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0 < args.train_frac < args.pilot_frac <= 1):
        raise ValueError("require 0 < --train-frac < --pilot-frac <= 1")

    shard_paths = discover_lmdb_paths(args.shards_root)
    if args.shards_limit > 0:
        shard_paths = shard_paths[: args.shards_limit]
    print(f"[pilot] {len(shard_paths)} shards under {args.shards_root}", flush=True)

    # Concatenate per-shard keys in shard order -> deterministic global order.
    all_keys: list[tuple[int, str]] = []
    for shard_idx, path in enumerate(shard_paths):
        keys = read_lmdb_keys(path)
        all_keys.extend((shard_idx, key) for key in keys)
    print(f"[pilot] total windows = {len(all_keys)}", flush=True)

    recordings = group_into_recordings(all_keys)
    print(f"[pilot] total recordings = {len(recordings)}", flush=True)

    train_recs, val_recs = assign_splits(recordings, args.train_frac, args.pilot_frac)
    n_train = sum(len(m) for _, m in train_recs)
    n_val = sum(len(m) for _, m in val_recs)
    print(
        f"[pilot] train: {len(train_recs)} recordings / {n_train} windows | "
        f"val: {len(val_recs)} recordings / {n_val} windows | "
        f"pilot total {n_train + n_val} (~{(n_train + n_val) / len(all_keys):.1%})",
        flush=True,
    )

    out_dir = Path(args.out)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Open shard read handles lazily.
    src_envs: dict[int, lmdb.Environment] = {}

    def src_env(shard_idx: int) -> lmdb.Environment:
        env = src_envs.get(shard_idx)
        if env is None:
            # readahead=True: we read each shard in sorted key order (sequential scan).
            env = lmdb.open(shard_paths[shard_idx], readonly=True, lock=False,
                            readahead=True, meminit=False)
            src_envs[shard_idx] = env
        return env

    # Bucket the wanted source keys per (split, shard). We then process them in
    # split -> shard -> sorted-src-key order and assign output keys sequentially in
    # that same order. This makes BOTH sides sequential: reads scan each shard's
    # B-tree in sorted key order, and writes are strictly-ascending output keys
    # (append=True, no page splits). The recording-grouped split (which recordings
    # are train vs val) is unchanged; only the order within each block differs, which
    # is irrelevant (train is shuffled at load; val only needs to be contiguous).
    train_by_shard: dict[int, list[str]] = {}
    val_by_shard: dict[int, list[str]] = {}
    prefix_of: dict[tuple[int, str], str] = {}
    for rec_list, bucket in ((train_recs, train_by_shard), (val_recs, val_by_shard)):
        for prefix, members in rec_list:
            for shard_idx, src_key in members:
                bucket.setdefault(shard_idx, []).append(src_key)
                prefix_of[(shard_idx, src_key)] = prefix

    # Default durable sync (sync=True) — matches the proven tueg_parallel.py writer.
    # MDB_NOSYNC (sync=False) raises EIO on this Lustre during the deferred flush.
    out_env = lmdb.open(str(out_dir), map_size=args.map_size)
    split_keys: dict[str, list[str]] = {"train": [], "val": []}
    started = time.time()
    seq = 0
    written = 0

    txn = out_env.begin(write=True)
    try:
        for split, bucket in (("train", train_by_shard), ("val", val_by_shard)):
            for shard_idx in sorted(bucket):
                wanted = sorted(bucket[shard_idx])
                with src_env(shard_idx).begin() as rtxn:
                    cursor = rtxn.cursor()
                    for src_key in wanted:
                        if not cursor.set_key(src_key.encode()):
                            raise KeyError(
                                f"missing {src_key!r} in shard {shard_paths[shard_idx]}"
                            )
                        sample = pickle.loads(cursor.value())
                        out_key = f"{seq:0{KEY_WIDTH}d}"
                        value = {"sample": sample, "recording": prefix_of[(shard_idx, src_key)]}
                        txn.put(out_key.encode(), pickle.dumps(value), append=True)
                        split_keys[split].append(out_key)
                        seq += 1
                        written += 1
                        if written % args.commit_every == 0:
                            txn.commit()
                            txn = out_env.begin(write=True)
                        if args.log_every > 0 and written % args.log_every == 0:
                            rate = written / max(time.time() - started, 1e-6)
                            print(f"[pilot] wrote {written}/{n_train + n_val} "
                                  f"({rate:.0f}/s)", flush=True)
        txn.commit()
    except Exception:
        txn.abort()
        raise

    with out_env.begin(write=True) as txn:
        txn.put(b"__keys__", pickle.dumps(split_keys))
    out_env.close()
    for env in src_envs.values():
        env.close()

    print(
        f"[pilot] done train={len(split_keys['train'])} val={len(split_keys['val'])} "
        f"out={out_dir} elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
