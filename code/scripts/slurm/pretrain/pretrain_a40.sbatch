#!/usr/bin/env bash
#SBATCH --job-name=pretrain-a40
#SBATCH --account=bgby-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# Real MAE pretraining on 4×A40 with pilot_raw (GPU-side heatmap rendering).
#
# Recipe (MAE paper aligned, LR re-tuned for this setup):
#   effective batch = 32 × 4 GPUs × 4 accum = 512  → lr = blr×512/256 = 3e-4
#   blr=1.5e-4, weight-decay=0.05, warmup=5 epochs (~10%), mask-ratio=0.75
#   epochs=50, early-stop-patience=10, save-every-epochs=5
#
# LR FIX (2026-06-06): the original grad-accum=32 gave effective batch 4096 and
#   lr=2.4e-3, which a single-batch GPU overfit test (scripts/diag/debug_overfit.py)
#   proved was ~10-25× too high: at lr=2.4e-3 the MAE could not overfit a fixed
#   batch (min loss 0.34, stuck near the predict-mean floor), while lr=3e-4 and
#   lr=1e-4 overfit cleanly to ~0.02. Dropping accum 32→4 lands lr at 3e-4 AND
#   gives 8× more optimizer steps/epoch (~336 vs ~42). norm_pix_loss + mask 0.75
#   kept (both proven fine at the correct LR).
#
# IO: pilot_raw reads 0.23 MB/record from pilot_tueg_dataset (95 GB),
#     renders (19, 6000) → (19, 3, 224, 224) on GPU inside autocast.
#     Profiling showed data_load ~0.008s/step (compute-bound, 27s/step total).
#
# Cost: 4 × A40 × 0.5 SU/GPU-h = 2 SU/h.
#   Measured: ~18.8 min train/epoch + ~8.85 min val/epoch = ~27.6 min/epoch total.
#   → 0.92 SU/epoch. Realistic (early-stop ~ep15–30): ~15–28 SU.
#   Hard ceiling at --time=24:00:00 (~50 epochs) = ~46 SU / 92 GPU-h.

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm logs/pretrain checkpoints

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
PILOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/pilot_tueg_dataset"
PY="${PROJECT_ROOT}/.venv-delta/bin/python"

OUT="checkpoints/pretrain_a40_pilot_raw.pth"
BEST_OUT="checkpoints/pretrain_a40_pilot_raw_best.pth"

echo "[pretrain] host=$(hostname) start=$(date -Is)"
echo "[pretrain] out=${OUT}"

"${PY}" -m torch.distributed.run --standalone --nproc_per_node 4 pretrain.py \
    --dataset-kind pilot_raw \
    --lmdb "${PILOT}" \
    --mae-backbone global_attn \
    --batch-size 32 \
    --grad-accum-steps 4 \
    --mae-channel-batch-size 0 \
    --workers 16 \
    --epochs 50 \
    --warmup-epochs 5 \
    --blr 1.5e-4 \
    --weight-decay 0.05 \
    --mask-ratio 0.75 \
    --early-stop-patience 10 \
    --early-stop-min-delta 0.001 \
    --save-every-epochs 5 \
    --out "${OUT}" \
    --best-out "${BEST_OUT}" \
    --amp \
    --seed 42

echo "[pretrain] done=$(date -Is)"
