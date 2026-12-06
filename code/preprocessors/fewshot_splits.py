"""Build class-stratified few-shot split sidecars for all downstream datasets.

For each dataset LMDB, reads train keys, groups by label, and takes the first
ceil(N × count_per_class) keys per class for N ∈ {1%, 5%, 10%}.  Regression
tasks (task_type="regression", e.g. SEED-VIG) take the first N% of train keys
overall — no class stratification is possible.

Output written to ``<dataset_lmdb_dir>/fewshot_splits.json``:
    {
      "train_1pct":  [key, ...],
      "train_5pct":  [key, ...],
      "train_10pct": [key, ...],
      "info": {"total_train": N, "classes": {"0": n0, "1": n1, ...}}
    }

Non-destructive: the LMDB is opened read-only and never modified.

Usage
-----
    python preprocessors/fewshot_splits.py                        # all datasets
    python preprocessors/fewshot_splits.py --datasets TUAB TUEV   # subset
    python preprocessors/fewshot_splits.py --overwrite            # re-build existing
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from collections import defaultdict
from pathlib import Path

import lmdb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import TASK_CONFIGS, preprocessed_dir


FRACTIONS: list[tuple[float, str]] = [
    (0.01, "train_1pct"),
    (0.05, "train_5pct"),
    (0.10, "train_10pct"),
]
SIDECAR_NAME = "fewshot_splits.json"


def build_splits(data_dir: Path, task_type: str, seed: int) -> dict:
    env = lmdb.open(str(data_dir), readonly=True, lock=False, readahead=True, meminit=False)
    try:
        with env.begin() as txn:
            train_keys: list[str] = pickle.loads(txn.get(b"__keys__"))["train"]

            if task_type == "regression":
                shuffled = list(train_keys)
                random.Random(seed).shuffle(shuffled)
                splits = {}
                for frac, key in FRACTIONS:
                    n = max(1, math.ceil(len(shuffled) * frac))
                    splits[key] = shuffled[:n]
                splits["info"] = {"total_train": len(train_keys), "task_type": "regression", "seed": seed}
                return splits

            # Sort the train keys into LMDB B-tree (= on-disk) order, then walk
            # only those records with a cursor.  Sorted keys make each set_key
            # land monotonically forward in the B-tree, so readahead=True streams
            # pages sequentially instead of seeking — and we touch only train
            # records, never val/test.
            by_class: dict[int, list[str]] = defaultdict(list)
            cursor = txn.cursor()
            for key in sorted(train_keys):
                if not cursor.set_key(key.encode()):
                    raise KeyError(f"train key {key!r} missing from {data_dir}")
                record = pickle.loads(cursor.value())
                by_class[int(record["label"])].append(key)
    finally:
        env.close()

    # Seeded shuffle within each class so the first-N% slice is a representative
    # random draw across recordings/subjects (not the alphabetically-first ones),
    # while staying reproducible, class-stratified, and nested (1% ⊂ 5% ⊂ 10%).
    rng = random.Random(seed)
    for label in sorted(by_class):
        rng.shuffle(by_class[label])

    splits = {}
    for frac, split_key in FRACTIONS:
        selected: list[str] = []
        for label in sorted(by_class):
            n = max(1, math.ceil(len(by_class[label]) * frac))
            selected.extend(by_class[label][:n])
        splits[split_key] = selected

    class_counts = {str(c): len(v) for c, v in sorted(by_class.items())}
    splits["info"] = {"total_train": len(train_keys), "classes": class_counts, "seed": seed}
    return splits


def run(datasets: list[str] | None, overwrite: bool, seed: int) -> None:
    names = datasets or [n for n in TASK_CONFIGS]
    for name in names:
        cfg = TASK_CONFIGS[name]
        data_dir = preprocessed_dir(name)
        sidecar = data_dir / SIDECAR_NAME

        if not (data_dir / "data.mdb").exists():
            print(f"[skip] {name}: LMDB not found at {data_dir}")
            continue

        if sidecar.exists() and not overwrite:
            print(f"[skip] {name}: {sidecar} already exists (--overwrite to rebuild)")
            continue

        print(f"[build] {name} ({cfg['task_type']}) ...", end=" ", flush=True)
        splits = build_splits(data_dir, cfg["task_type"], seed)
        sidecar.write_text(json.dumps(splits, indent=2))

        info = splits["info"]
        counts = " ".join(
            f"{k}={len(splits[k])}"
            for _, k in FRACTIONS
        )
        print(f"done. total_train={info['total_train']} → {counts}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="*", default=None, choices=sorted(TASK_CONFIGS),
                    help="Datasets to process. Default: all.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-build sidecar even if it already exists.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for the within-class shuffle (default: 42).")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.datasets, args.overwrite, args.seed)
