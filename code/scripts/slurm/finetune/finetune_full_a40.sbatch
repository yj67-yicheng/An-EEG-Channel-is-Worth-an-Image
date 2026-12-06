#!/usr/bin/env bash
#SBATCH --job-name=finetune-full-a40
#SBATCH --account=bgby-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

# FULL-DATA (train_fraction=1.0) downstream fine-tuning of the pilot_raw MAE
# (global_attn) across all prepared downstream datasets, sequentially, on one
# 4xA40 node. Recipe is byte-identical to the eval_best_v2 few-shot run EXCEPT
# train_fraction (here: full data, no --train-fraction flag, no fewshot_splits
# sidecar needed). This makes full-data vs few-shot apples-to-apples and lets us
# compare against CBraMod (which fine-tunes on full data).
#
#   Foundation: checkpoints/pretrain_a40_pilot_raw_best.pth (val recon ~0.161)
#   Regime:     --mae-train-mode partial_mlp_norm (trains backbone MLP+norm + head)
#   Backbone:   global_attn (depth 2 / heads 12 / mlp 4 / max_ch 128 — matches pretrain)
#
# Recipe (matches eval_best_v2): batch-size=8, accum-iter=4 (eff 8*4*4=128 -> lr 2.5e-4),
# mae-channel-batch-size=0, blr=5e-4, layer-decay=0.65, warmup=5, epochs=50,
# early-stop-patience=10 / min-delta=0.001, num-workers=6, amp on,
# head=patch_meanpool (token GAP, current default in models/task.py).
#
# batch-size 8 (NOT 32) is deliberate: the 64-channel datasets (BCIC2020-3,
# PhysioNet-MI) OOM a 44 GB A40 at batch >= 16, and it keeps the recipe identical
# to the few-shot eval.
#
# run_finetunes.py iterates DEFAULT_TASK_ORDER small->large. 9 datasets have
# prepared LMDBs and run: MentalArithmetic, BCIC2020-3, Mumtaz2016, FACED,
# PhysioNet-MI, ISRUC, TUEV, CHB-MIT, TUAB. SEED-V / SHU-MI / SEED-VIG have no LMDB
# and auto-skip. Reports are written incrementally after each task, so partial
# results survive a timeout. --skip-finished resumes at the first dataset without a
# result JSON on requeue (NOTE: finetune.py has no intra-dataset resume; a dataset
# interrupted mid-run restarts from scratch). A crashing dataset is logged [failed]
# and the run continues (run_finetunes.py uses check=False).
#
# Time (extrapolated from eval_best_v2 elapsed_seconds at batch 8): ~32 h wall
# realistic (early stop ~ best+10 epochs), ~107 h worst case (all 50 epochs).
# CHB-MIT (~14 h) and TUAB (~9 h) dominate; the other 7 are <4 h each.
# Cost: 4 x A40 x 0.5 SU/GPU-h = 2 SU/h -> ~64 SU realistic.
#
# Launch (login node only):
#   sbatch scripts/slurm/finetune/finetune_full_a40.sbatch
#   # if TIMEOUT, resubmit; --skip-finished resumes at the first unfinished dataset.

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm logs/finetune_full_a40 checkpoints/finetune_full_a40 reports

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
export BRAIN_VISION_DOWNSTREAM_ROOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/downstream"
export MPLCONFIGDIR="/tmp/matplotlib-${USER}"
mkdir -p "${MPLCONFIGDIR}"

PY="${PROJECT_ROOT}/.venv-delta/bin/python"
FOUNDATION="checkpoints/pretrain_a40_pilot_raw_best.pth"

echo "[finetune-full] host=$(hostname) start=$(date -Is)"
echo "[finetune-full] foundation=${FOUNDATION}"

"${PY}" run_finetunes.py \
    --foundation-dir "${FOUNDATION}" \
    --mae-backbone global_attn \
    --mae-train-mode partial_mlp_norm \
    --nproc-per-node 4 \
    --epochs 50 \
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
    --model-dir checkpoints/finetune_full_a40 \
    --log-dir logs/finetune_full_a40 \
    --report-json reports/finetune_full_a40.json \
    --report-txt reports/finetune_full_a40.txt

echo "[finetune-full] done=$(date -Is)"
