#!/usr/bin/env bash
#SBATCH --job-name=build-pilot-cache
#SBATCH --account=bgby-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# Builds the offline pilot_tueg_dataset, then the heatmap_cache, on a compute node.
# CPU-only work, but the user only has a GPU account, so we request 1 (unused) GPU
# on the cheapest GPU partition. (Heavy LMDB writes must NOT run on the login node —
# its memory cgroup kills the process around ~40 GB with an mdb_txn_commit EIO.)

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
PY="${PROJECT_ROOT}/.venv-delta/bin/python"

echo "[build] host=$(hostname) start=$(date -Is)"

echo "[build] === stage 1: pilot_tueg ==="
"${PY}" -u preprocessors/pilot_tueg.py --overwrite

echo "[build] === stage 2: heatmap_cache ==="
"${PY}" -u preprocessors/heatmap_cache.py --workers "${SLURM_CPUS_PER_TASK:-24}"

echo "[build] done=$(date -Is)"
