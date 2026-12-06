#!/usr/bin/env bash
#SBATCH --job-name=pretrain-a40-lora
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

# global_attn pretraining on 4×A40 with pilot_raw (GPU-side heatmap rendering) — LoRA-MLP variant.
#
# Re-run of scripts/slurm/pretrain/pretrain_a40.sbatch with the encoder MLP replaced by LoRA adapters
# (--mae-mlp-lora): encoder attn/patch_embed/MLP-base are frozen at FAIR init; only the MLP
# LoRA(A,B), block norm1/norm2, final encoder norm, decoder, and cross-channel attention train.
# Everything else (data, batch, LR schedule, epochs, seed) is byte-identical to the baseline
# so the two runs are directly comparable (LoRA vs full-MLP), against:
#   checkpoints/pretrain_a40_pilot_raw.pth (val 0.16107 @ ep49, best ep44)
#
# Recipe (MAE paper aligned, LR re-tuned for this setup):
#   effective batch = 32 × 4 GPUs × 4 accum = 512  → lr = blr×512/256 = 3e-4
#   blr=1.5e-4, weight-decay=0.05, warmup=5 epochs (~10%), mask-ratio=0.75
#   epochs=50, early-stop-patience=10, save-every-epochs=5
#   LoRA: rank=8, alpha=16, dropout=0.0
#
# Cost: 4 × A40 × 0.5 SU/GPU-h = 2 SU/h. LoRA adds negligible FLOPs vs the full-MLP baseline,
#   so wall-clock ≈ baseline (~27.6 min/epoch) → ~0.92 SU/epoch, ~46 SU ceiling at 50 epochs.

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm logs/pretrain checkpoints

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
PILOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/pilot_tueg_dataset"
PY="${PROJECT_ROOT}/.venv-delta/bin/python"

OUT="checkpoints/pretrain_a40_pilot_raw_lora.pth"
BEST_OUT="checkpoints/pretrain_a40_pilot_raw_lora_best.pth"

echo "[pretrain] host=$(hostname) start=$(date -Is)"
echo "[pretrain] out=${OUT}"

"${PY}" -m torch.distributed.run --standalone --nproc_per_node 4 pretrain.py \
    --dataset-kind pilot_raw \
    --lmdb "${PILOT}" \
    --mae-backbone global_attn \
    --mae-mlp-lora \
    --lora-rank 8 \
    --lora-alpha 16 \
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
