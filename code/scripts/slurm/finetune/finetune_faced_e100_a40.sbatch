#!/usr/bin/env bash
#SBATCH --job-name=finetune-faced-e100
#SBATCH --account=bgby-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# FACED-only re-run at epochs=100. In the full-data run (finetune_full_a40, job
# 18995570) FACED was the ONLY dataset that never triggered early stopping: it
# ran all 50 epochs and best_epoch was 44 -- i.e. still improving at the end,
# not converged (kappa 0.2704 vs CBraMod 0.5041). This run extends the budget
# to 100 epochs to see how much of that gap is just under-training.
#
# Recipe is otherwise byte-identical to finetune_full_a40.sbatch (= eval_best_v2):
# full data (no --train-fraction), batch 8, accum 4 (eff 128 -> lr 2.5e-4),
# blr 5e-4, layer-decay 0.65, warmup 5, ES patience 10 / min-delta 0.001,
# mae-channel-batch-size 0, num-workers 6, amp, partial_mlp_norm, global_attn.
# NOTE: the cosine LR schedule is computed over total epochs, so epochs=100
# stretches the decay -- that is part of "more epochs", not a recipe change.
#
# Fresh output namespace (finetune_faced_e100) so nothing in finetune_full_a40
# is overwritten; the 50-epoch FACED result stays intact for comparison.
#
# Time: FACED took 1.79 h for 50 epochs on this exact setup -> ~3.6 h for 100
# (less if ES fires). Walltime 8 h. Cost: 2 SU/h -> ~7-16 SU.
#
# Launch (login node only):
#   sbatch scripts/slurm/finetune/finetune_faced_e100_a40.sbatch

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm logs/finetune_faced_e100 checkpoints/finetune_faced_e100 reports

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
export BRAIN_VISION_DOWNSTREAM_ROOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/downstream"
export MPLCONFIGDIR="/tmp/matplotlib-${USER}"
mkdir -p "${MPLCONFIGDIR}"

PY="${PROJECT_ROOT}/.venv-delta/bin/python"
FOUNDATION="checkpoints/pretrain_a40_pilot_raw_best.pth"

echo "[finetune-faced-e100] host=$(hostname) start=$(date -Is)"
echo "[finetune-faced-e100] foundation=${FOUNDATION}"

"${PY}" run_finetunes.py \
    --datasets FACED \
    --foundation-dir "${FOUNDATION}" \
    --mae-backbone global_attn \
    --mae-train-mode partial_mlp_norm \
    --nproc-per-node 4 \
    --epochs 100 \
    --early-stop-patience 10 \
    --early-stop-min-delta 0.001 \
    --batch-size 8 \
    --accum-iter 4 \
    --mae-channel-batch-size 0 \
    --num-workers 6 \
    --blr 5e-4 \
    --layer-decay 0.65 \
    --warmup-epochs 5 \
    --amp True \
    --skip-finished \
    --model-dir checkpoints/finetune_faced_e100 \
    --log-dir logs/finetune_faced_e100 \
    --report-json reports/finetune_faced_e100.json \
    --report-txt reports/finetune_faced_e100.txt

echo "[finetune-faced-e100] done=$(date -Is)"
