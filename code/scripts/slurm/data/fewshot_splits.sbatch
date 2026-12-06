#!/usr/bin/env bash
#SBATCH --job-name=fewshot-splits
#SBATCH --account=bgby-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# Regenerate the per-dataset fewshot_splits.json sidecars after switching the
# 1/5/10% selection to a seeded within-class shuffle (preprocessors/fewshot_splits.py).
# CPU/IO-only work (scans every train record's label, ~700k records total), but the
# user only has a GPU account, so we grab 1 (unused) GPU on the cheapest GPU partition
# — these full LMDB scans must NOT run on the login node.

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
export BRAIN_VISION_DOWNSTREAM_ROOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/downstream"
PY="${PROJECT_ROOT}/.venv-delta/bin/python"

echo "[fewshot] host=$(hostname) start=$(date -Is)"

echo "[fewshot] === backup existing sidecars (pre-shuffle, idempotent) ==="
for f in "${BRAIN_VISION_DOWNSTREAM_ROOT}"/*/fewshot_splits.json; do
    [ -e "$f" ] || continue
    # only back up once, so a re-run never clobbers the original pre-sort backup
    [ -e "${f}.presort.bak" ] || cp -v "$f" "${f}.presort.bak"
done

echo "[fewshot] === regenerate with seeded within-class shuffle (seed=42) ==="
"${PY}" -u preprocessors/fewshot_splits.py --overwrite --seed 42 "$@"

echo "[fewshot] done=$(date -Is)"
