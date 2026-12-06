#!/usr/bin/env bash
#SBATCH --job-name=finetune-full-a40-lora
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

# FULL-DATA downstream fine-tuning of the LoRA-MLP pretrained MAE (global_attn)
# across all prepared downstream datasets, sequentially, on one 4xA40 node.
# BYTE-IDENTICAL to scripts/slurm/finetune/finetune_full_a40.sbatch EXCEPT: foundation ckpt
# is the LoRA-pretrained one, --mae-mlp-lora True is added, and output paths carry
# a _lora suffix so nothing collides with the non-LoRA run. This makes LoRA vs
# full-MLP fine-tuning apples-to-apples.
#
#   Foundation: checkpoints/pretrain_a40_pilot_raw_lora_best.pth
#               (global_attn, 50-epoch LoRA pretrain, val recon 0.17856 @ ep49)
#   Regime:     --mae-mlp-lora True auto-switches --mae-train-mode partial_mlp_norm
#               -> lora_mlp_norm (trains encoder MLP-LoRA + norms + head; encoder
#               attn/patch_embed/MLP-base stay frozen, matching the pretrain regime)
#   Backbone:   global_attn (depth 2 / heads 12 / mlp 4 / max_ch 128 — matches pretrain)
#
# LoRA hparams (rank 8 / alpha 16 / dropout 0) match both the pretrained ckpt's
# args and run_finetunes.py defaults, so only --mae-mlp-lora True need be passed;
# the injected LoRA(A,B) adapters from the ckpt load correctly (inject-before-load
# ordering in models/backbone.py).
#
# Recipe (matches finetune_full_a40): batch-size=8, accum-iter=4 (eff 8*4*4=128 -> lr 2.5e-4),
# mae-channel-batch-size=0, blr=5e-4, layer-decay=0.65, warmup=5, epochs=50,
# early-stop-patience=10 / min-delta=0.001, num-workers=6, amp on,
# head=patch_meanpool (token GAP, current default in models/task.py).
#
# run_finetunes.py iterates DEFAULT_TASK_ORDER small->large. 9 datasets have
# prepared LMDBs and run: MentalArithmetic, BCIC2020-3, Mumtaz2016, FACED,
# PhysioNet-MI, ISRUC, TUEV, CHB-MIT, TUAB. SEED-V / SHU-MI / SEED-VIG have no LMDB
# and auto-skip. Reports are written incrementally after each task, so partial
# results survive a timeout. --skip-finished resumes at the first dataset without a
# result JSON on requeue. A crashing dataset is logged [failed] and the run continues.
#
# Time (extrapolated from the global_attn full run): ~32 h realistic, ~107 h worst
# case. CHB-MIT (~14 h) and TUAB (~9 h) dominate. Cost ~64 SU realistic.
#
# Launch (login node only):
#   sbatch scripts/slurm/finetune/finetune_full_a40_lora.sbatch
#   # if TIMEOUT, resubmit; --skip-finished resumes at the first unfinished dataset.

set -euo pipefail

PROJECT_ROOT="/work/hdd/bgby/ykim18/projects/experiments"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm logs/finetune_full_a40_lora checkpoints/finetune_full_a40_lora reports

export BRAIN_VISION_DATASETS_ROOT=/work/hdd/bgby/ykim18/projects/datasets
export BRAIN_VISION_DOWNSTREAM_ROOT="${BRAIN_VISION_DATASETS_ROOT}/preprocessed/downstream"
export MPLCONFIGDIR="/tmp/matplotlib-${USER}"
mkdir -p "${MPLCONFIGDIR}"

PY="${PROJECT_ROOT}/.venv-delta/bin/python"
FOUNDATION="checkpoints/pretrain_a40_pilot_raw_lora_best.pth"

echo "[finetune-full] host=$(hostname) start=$(date -Is)"
echo "[finetune-full] foundation=${FOUNDATION}"

"${PY}" run_finetunes.py \
    --foundation-dir "${FOUNDATION}" \
    --mae-backbone global_attn \
    --mae-mlp-lora True \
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
    --model-dir checkpoints/finetune_full_a40_lora \
    --log-dir logs/finetune_full_a40_lora \
    --report-json reports/finetune_full_a40_lora.json \
    --report-txt reports/finetune_full_a40_lora.txt

echo "[finetune-full] done=$(date -Is)"
