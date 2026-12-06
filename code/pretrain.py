"""MAE reconstruction pretraining on TUEG heatmaps.

Usage (single GPU smoke test):
    python pretrain.py --lmdb /work/hdd/bgby/ykim18/projects/datasets/preprocessed/tueg_lmdb_smoke \
        --epochs 1 --batch-size 1 --grad-accum-steps 1 --max-steps 20

Usage (aligned multi-GPU with torchrun):
    torchrun --nproc_per_node 8 pretrain.py \
        --init-ckpt /work/hdd/bgby/ykim18/projects/datasets/original_checkpoints/mae_pretrain_vit_base.pth
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader.tueg import (
    N_CHANNELS,
    TUEGMultiChannelHeatmapCacheDataset,
    TUEGMultiChannelHeatmapDataset,
    TUEGMultiChannelRawDataset,
)
from heatmaps.render import signals_to_images
from mae.basic import load_encoder_checkpoint
from mae.global_attn import global_attention_mae_vit_base_patch16
from mae.lora import inject_mlp_lora
from training_utils import cosine_lr, seed_everything, seed_worker


PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = Path(
    os.environ.get("BRAIN_VISION_DATASETS_ROOT", PROJECT_ROOT.parent / "datasets")
)
DEFAULT_TUEG_LMDB = DATASETS_ROOT / "preprocessed" / "tueg_lmdb_shards"
DEFAULT_MAE_CKPT = DATASETS_ROOT / "original_checkpoints" / "mae_pretrain_vit_base.pth"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", default=str(DEFAULT_TUEG_LMDB))
    ap.add_argument("--out", default="checkpoints/20pct_aligned.pth")
    ap.add_argument("--init-ckpt", default=str(DEFAULT_MAE_CKPT))
    ap.add_argument("--resume-ckpt", default="",
                    help="full MAE checkpoint to load before training; "
                         "takes precedence over --init-ckpt")
    ap.add_argument("--start-epoch", type=int, default=-1,
                    help="epoch index to start from when resuming; "
                         "negative infers from checkpoint metadata or starts at 0")
    ap.add_argument("--start-global-step", type=int, default=-1,
                    help="optimizer step to start the LR schedule from when resuming; "
                         "negative infers from checkpoint metadata or starts at 0")
    ap.add_argument("--mae-backbone", default="global_attn", choices=["global_attn"],
                    help="shared per-channel MAE encoder + global cross-channel attention")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="per-GPU batch size (counts EEG records)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-fraction", type=float, default=0.2,
                    help="fraction of the TUEG dataset to use, sampled deterministically")
    ap.add_argument("--data-seed", type=int, default=3407,
                    help="seed used when --data-fraction is below 1")
    ap.add_argument("--val-fraction", type=float, default=0.05,
                    help="fraction of the selected dataset to reserve for validation; "
                         "0 disables validation")
    ap.add_argument("--val-seed", type=int, default=None,
                    help="seed used for the train/validation split; "
                         "defaults to --data-seed")
    ap.add_argument("--early-stop-patience", type=int, default=100,
                    help="stop after this many non-improving validation epochs; "
                         "0 disables early stopping")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0,
                    help="minimum validation-loss decrease required to count "
                         "as an improvement")
    ap.add_argument("--best-out", default="",
                    help="path for the best validation checkpoint; when unset "
                         "and early stopping is enabled, derived from --out")
    ap.add_argument("--lr", type=float, default=None,
                    help="actual learning rate; if unset, computed as blr * effective_batch / 256")
    ap.add_argument("--blr", type=float, default=1.5e-4,
                    help="MAE base learning rate before effective-batch scaling")
    ap.add_argument("--min-lr", type=float, default=0.0,
                    help="cosine schedule floor learning rate")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--adam-beta1", type=float, default=0.9)
    ap.add_argument("--adam-beta2", type=float, default=0.95)
    ap.add_argument("--adam-eps", type=float, default=1.0e-8)
    ap.add_argument("--clip-grad-norm", type=float, default=0.0,
                    help="clip gradient norm before optimizer step; <=0 disables")
    ap.add_argument("--grad-accum-steps", type=int, default=32,
                    help="number of microbatches per optimizer update")
    ap.add_argument("--warmup-epochs", type=int, default=40)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--patch-size-heat", type=int, default=100)
    ap.add_argument("--mae-channel-batch-size", type=int, default=0,
                    help="chunk size for flattened channel images through ViT-B; "
                         "0 (default) = process all channels in one pass (no chunking, "
                         "best on high-memory GPUs such as H200); set >0 only to bound "
                         "activation memory on smaller GPUs")
    ap.add_argument("--global-attn-depth", type=int, default=2)
    ap.add_argument("--global-attn-num-heads", type=int, default=12)
    ap.add_argument("--global-attn-mlp-ratio", type=float, default=4.0)
    ap.add_argument("--global-attn-dropout", type=float, default=0.0)
    ap.add_argument("--global-attn-attn-dropout", type=float, default=0.0)
    ap.add_argument("--global-attn-max-channels", type=int, default=128)
    ap.add_argument("--mae-mlp-lora", action="store_true", default=False,
                    help="LoRA-adapt the MAE encoder MLP: freeze encoder attn/patch_embed "
                         "and MLP base weights, train only LoRA(mlp) + norms + decoder + "
                         "cross-channel attention (parameter-efficient continued pretraining)")
    ap.add_argument("--lora-rank", type=int, default=8,
                    help="LoRA rank r for the encoder MLP adapters")
    ap.add_argument("--lora-alpha", type=float, default=16.0,
                    help="LoRA alpha (scaling = alpha / r) for the encoder MLP adapters")
    ap.add_argument("--lora-dropout", type=float, default=0.0,
                    help="dropout applied to the LoRA input path")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="stop after this many steps (for smoke tests)")
    ap.add_argument("--no-save-on-max-steps", action="store_true",
                    help="skip writing a checkpoint when --max-steps stops early")
    ap.add_argument("--profile-jsonl", default="",
                    help="write per-optimizer-step timing and CUDA memory metrics")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42,
                    help="global RNG seed (CBraMod-style determinism); same on all ranks")
    ap.add_argument("--dataset-kind", default="shards",
                    choices=["shards", "pilot", "heatmap_cache", "pilot_raw"],
                    help="shards: full TUEG LMDB with random --data-fraction/--val-fraction; "
                         "pilot: offline pilot_tueg_dataset, heatmap rendered on CPU per item; "
                         "heatmap_cache: offline pre-rendered (19,224,224) float16 cache; "
                         "pilot_raw: offline pilot raw signals (19,6000) float32, heatmap "
                         "rendered on GPU in the forward pass (layer-3, IO-light path)")
    # --- Phase B: periodic weights-only checkpoints ---
    ap.add_argument("--save-every-epochs", type=int, default=5,
                    help="save a weights-only checkpoint every N epochs "
                         "(named <out_stem>_epNNN.pth); 0 disables")
    # --- Phase B: always-on per-epoch loss history ---
    ap.add_argument("--metrics-jsonl", default="",
                    help="path for the per-epoch metrics JSONL (epoch, train_loss, "
                         "val_loss, lr); empty = auto-derived from --out as "
                         "logs/pretrain/<stem>_metrics.jsonl")
    return ap.parse_args()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_dist() -> tuple[int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        return rank, local_rank
    return 0, 0


def build_datasets(args: argparse.Namespace):

    if args.dataset_kind in ("pilot", "heatmap_cache", "pilot_raw"):
        # Offline fixed split: read the materialised train/val key lists directly;
        # no random subset/split.
        if args.dataset_kind == "heatmap_cache":
            cls = TUEGMultiChannelHeatmapCacheDataset
        elif args.dataset_kind == "pilot_raw":
            cls = TUEGMultiChannelRawDataset
        else:  # pilot
            cls = TUEGMultiChannelHeatmapDataset
        if args.dataset_kind == "pilot_raw":
            # Raw dataset constructor only takes lmdb_path + mode (no image_size/patch_size).
            train_ds = cls(args.lmdb, mode="train")
            val_ds = cls(args.lmdb, mode="val")
        else:
            train_ds = cls(args.lmdb, mode="train",
                           image_size=args.image_size, patch_size=args.patch_size_heat)
            val_ds = cls(args.lmdb, mode="val",
                         image_size=args.image_size, patch_size=args.patch_size_heat)
        return train_ds, val_ds

    ds = TUEGMultiChannelHeatmapDataset(
        args.lmdb,
        image_size=args.image_size,
        patch_size=args.patch_size_heat,
    )
    if not (0 < args.data_fraction <= 1):
        raise ValueError("--data-fraction must be in (0, 1]")
    if args.data_fraction < 1:
        subset_len = max(1, int(len(ds) * args.data_fraction))
        generator = torch.Generator().manual_seed(args.data_seed)
        indices = torch.randperm(len(ds), generator=generator)[:subset_len].tolist()
        ds = Subset(ds, indices)

    if not (0 <= args.val_fraction < 1):
        raise ValueError("--val-fraction must be in [0, 1)")
    if args.val_fraction <= 0:
        return ds, None

    val_len = max(1, int(len(ds) * args.val_fraction))
    train_len = len(ds) - val_len
    if train_len < 1:
        raise ValueError("--val-fraction leaves no training samples")
    val_seed = args.data_seed if args.val_seed is None else args.val_seed
    generator = torch.Generator().manual_seed(val_seed)
    indices = torch.randperm(len(ds), generator=generator).tolist()
    val_indices = indices[:val_len]
    train_indices = indices[val_len:]
    return Subset(ds, train_indices), Subset(ds, val_indices)


def build_model(args: argparse.Namespace) -> tuple[nn.Module, dict]:
    channel_batch_size = (
        args.mae_channel_batch_size if args.mae_channel_batch_size > 0 else None
    )
    model = global_attention_mae_vit_base_patch16(
        global_depth=args.global_attn_depth,
        global_num_heads=args.global_attn_num_heads,
        global_mlp_ratio=args.global_attn_mlp_ratio,
        max_channels=args.global_attn_max_channels,
        dropout=args.global_attn_dropout,
        attn_dropout=args.global_attn_attn_dropout,
        channel_batch_size=channel_batch_size,
    )
    if args.mae_mlp_lora:
        inject_mlp_lora(model.mae, args.lora_rank, args.lora_alpha, args.lora_dropout)
    info = (
        {}
        if args.resume_ckpt
        else load_encoder_checkpoint(model.mae, args.init_ckpt) if args.init_ckpt else {}
    )
    return model, info


def load_resume_checkpoint(model: nn.Module, ckpt_path: str) -> dict:
    """Load a resume checkpoint: restores model weights and returns the full ckpt dict.

    Optimizer, scaler, and RNG state must be restored by the caller after those
    objects are created (see the resume block in train()).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    if all(key.startswith("module.") for key in sd):
        sd = {key.removeprefix("module."): value for key, value in sd.items()}
    model.load_state_dict(sd, strict=True)
    return ckpt


def resolve_resume_position(args: argparse.Namespace, ckpt: dict | None) -> tuple[int, int]:
    start_epoch = args.start_epoch
    start_global_step = args.start_global_step

    if ckpt is not None:
        if start_epoch < 0:
            if "next_epoch" in ckpt:
                start_epoch = int(ckpt["next_epoch"])
            elif "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
            else:
                start_epoch = 0
        if start_global_step < 0:
            start_global_step = int(ckpt.get("global_step", 0))

    if start_epoch < 0:
        start_epoch = 0
    if start_global_step < 0:
        start_global_step = 0
    if start_epoch > args.epochs:
        raise ValueError("--start-epoch must be <= --epochs")
    return start_epoch, start_global_step


def resolve_best_out(args: argparse.Namespace) -> str:
    if args.best_out:
        return args.best_out
    if args.early_stop_patience <= 0:
        return ""
    out_path = Path(args.out)
    if out_path.suffix:
        return str(out_path.with_name(f"{out_path.stem}_best{out_path.suffix}"))
    return str(out_path.with_name(f"{out_path.name}_best"))


def load_early_stop_state(
    args: argparse.Namespace,
    ckpt: dict | None,
    best_out: str,
) -> dict:
    state = {
        "best_val_loss": math.inf,
        "best_epoch": -1,
        "early_stop_bad_epochs": 0,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "best_out": best_out,
    }
    if ckpt is None:
        return state

    best_val_loss = ckpt.get("best_val_loss")
    if best_val_loss is not None:
        state["best_val_loss"] = float(best_val_loss)
    state["best_epoch"] = int(ckpt.get("best_epoch", -1))
    state["early_stop_bad_epochs"] = int(ckpt.get("early_stop_bad_epochs", 0))
    return state


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    model.eval()
    loss_sum = torch.tensor(0.0, device=device)
    item_count = torch.tensor(0.0, device=device)
    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            with autocast("cuda", enabled=args.amp, dtype=torch.float16):
                if args.dataset_kind == "pilot_raw":
                    imgs = _render_raw_batch(imgs, args.patch_size_heat, args.image_size)
                loss, _, _ = model(imgs, mask_ratio=args.mask_ratio)
            batch_items = imgs.shape[0]
            loss_sum += loss.detach().float() * batch_items
            item_count += batch_items

    totals = torch.stack([loss_sum, item_count])
    if is_dist():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    model.train()
    if totals[1].item() <= 0:
        raise RuntimeError("validation loader produced no batches")
    return (totals[0] / totals[1]).item()


MEMORY_KEYS = (
    "allocated",
    "reserved",
    "max_allocated",
    "max_reserved",
)


def sync_profile_device(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_profile_memory(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def collect_cuda_memory_mb(device: torch.device) -> list[dict[str, float]]:
    if device.type == "cuda":
        values = [
            torch.cuda.memory_allocated(device) / (1024 ** 2),
            torch.cuda.memory_reserved(device) / (1024 ** 2),
            torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            torch.cuda.max_memory_reserved(device) / (1024 ** 2),
        ]
        tensor_device = device
    else:
        values = [0.0, 0.0, 0.0, 0.0]
        tensor_device = torch.device("cpu")

    local = torch.tensor(values, dtype=torch.float64, device=tensor_device)
    if is_dist():
        gathered = [torch.zeros_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, local)
    else:
        gathered = [local]

    rows = []
    for row in gathered:
        rows.append(
            {
                key: round(float(value), 3)
                for key, value in zip(MEMORY_KEYS, row.detach().cpu().tolist())
            }
        )
    return rows


def _render_raw_batch(
    signals: torch.Tensor,
    patch_size: int,
    image_size: int,
) -> torch.Tensor:
    """Convert a batch of raw signals to heatmap images on the GPU.

    Input:  ``(batch, channels, signal_len)`` float32, pre-scaled ``/100``.
    Output: ``(batch, channels, 3, image_size, image_size)`` float16 (inside autocast).

    This is the layer-3 GPU-side rendering path: identical semantics to the
    CPU per-item path in ``TUEGMultiChannelHeatmapDataset.__getitem__``, but
    batched and executed on GPU. The bilinear upsample is trivially cheap on
    H200/A40 and removes 8× the Lustre IO compared to reading the pre-rendered
    heatmap cache.
    """
    bz, ch, siglen = signals.shape
    flat = signals.view(bz * ch, siglen)  # (B*19, 6000)
    rendered = signals_to_images(flat, patch_size=patch_size, image_size=image_size)
    # rendered: (B*19, 3, H, W)
    return rendered.view(bz, ch, 3, image_size, image_size)  # (B, 19, 3, H, W)


def resolve_metrics_jsonl(args: argparse.Namespace) -> str:
    if args.metrics_jsonl:
        return args.metrics_jsonl
    out_path = Path(args.out)
    return str(Path("logs/pretrain") / (out_path.stem + "_metrics.jsonl"))


def _save_weights_only(
    model: nn.Module,
    out: str,
    rank: int,
) -> None:
    """Save model weights only — small, self-contained, safe to load mid-run.

    This is the periodic per-N-epoch checkpoint used for downstream eval sweeps.
    It does NOT include optimizer/scaler/RNG state — use the rolling ``--out``
    checkpoint for full resume.
    """
    if rank != 0:
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, out)
    print(f"[pretrain] saved weights-only {out}", flush=True)


def main() -> None:
    args = parse_args()
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1")
    if args.start_epoch < -1:
        raise ValueError("--start-epoch must be >= -1")
    if args.start_global_step < -1:
        raise ValueError("--start-global-step must be >= -1")
    if args.early_stop_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be >= 0")
    # Offline kinds (pilot / heatmap_cache / pilot_raw) always carry a materialised
    # val split; --val-fraction guards apply only to the random "shards" path.
    needs_val_fraction = args.dataset_kind == "shards"
    if args.early_stop_patience > 0 and args.val_fraction <= 0 and needs_val_fraction:
        raise ValueError("--early-stop-patience requires --val-fraction > 0")
    if args.best_out and args.val_fraction <= 0 and needs_val_fraction:
        raise ValueError("--best-out requires --val-fraction > 0")
    rank, local_rank = setup_dist()
    world = dist.get_world_size() if is_dist() else 1
    device = (
        torch.device(f"cuda:{local_rank}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    # CBraMod-style determinism: same seed on every rank so DDP replicas init
    # identically. Seed before model/data construction. On resume, the saved RNG
    # states are restored later (after optimizer creation), overriding this.
    seed_everything(args.seed)

    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    profile_enabled = bool(args.profile_jsonl)
    profile_fh = None
    if profile_enabled and rank == 0:
        profile_path = Path(args.profile_jsonl)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_fh = profile_path.open("w", buffering=1)

    def profile_log(payload: dict) -> None:
        if profile_fh is None:
            return
        payload.setdefault("event_time", time.time())
        print(json.dumps(payload, sort_keys=True), file=profile_fh, flush=True)

    def close_profile() -> None:
        if profile_fh is not None:
            profile_fh.close()

    # Phase B: always-on per-epoch metrics JSONL (rank-0 only).
    metrics_path_str = resolve_metrics_jsonl(args)
    metrics_fh = None
    if rank == 0:
        metrics_path = Path(metrics_path_str)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_fh = metrics_path.open("a", buffering=1)
        log(f"[pretrain] metrics log -> {metrics_path_str}")

    def metrics_log(payload: dict) -> None:
        if metrics_fh is None:
            return
        payload.setdefault("event_time", time.time())
        print(json.dumps(payload, sort_keys=True), file=metrics_fh, flush=True)

    def close_metrics() -> None:
        if metrics_fh is not None:
            metrics_fh.close()

    train_ds, val_ds = build_datasets(args)
    total_items = len(train_ds) + (len(val_ds) if val_ds is not None else 0)
    log(f"[pretrain] dataset size = {total_items} records x {N_CHANNELS} channels")
    frac_note = (
        f"data_fraction={args.data_fraction}"
        if args.dataset_kind == "shards"
        else f"dataset_kind={args.dataset_kind}"
    )
    log(
        f"[pretrain] world_size={world} {frac_note} "
        f"train={len(train_ds)} val={len(val_ds) if val_ds is not None else 0}"
    )

    sampler = (
        DistributedSampler(train_ds, shuffle=True, seed=args.seed) if is_dist() else None
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=seed_worker,
    )
    val_sampler = (
        DistributedSampler(val_ds, shuffle=False, drop_last=False)
        if is_dist() and val_ds is not None
        else None
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=args.workers > 0,
            worker_init_fn=seed_worker,
        )
        if val_ds is not None
        else None
    )

    model, info = build_model(args)
    log(f"[pretrain] backbone={args.mae_backbone}")
    if info:
        log(f"[pretrain] loaded {len(info['loaded'])} encoder tensors from {args.init_ckpt}")
    resume_ckpt = None
    if args.resume_ckpt:
        resume_ckpt = load_resume_checkpoint(model, args.resume_ckpt)
        log(f"[pretrain] resumed full model from {args.resume_ckpt}")
    if args.mae_mlp_lora:
        configure_lora_mlp_trainability(model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        log(
            f"[pretrain] mae_mlp_lora rank={args.lora_rank} alpha={args.lora_alpha:g} "
            f"trainable_params={trainable:,}/{total:,}"
        )
    model.to(device)
    if is_dist():
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if is_dist() else model

    effective_batch = args.batch_size * world * args.grad_accum_steps
    if args.lr is None:
        args.lr = args.blr * effective_batch / 256
    optimizer = torch.optim.AdamW(
        add_weight_decay_param_groups(raw_model, args.weight_decay),
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
    )
    scaler = GradScaler("cuda", enabled=args.amp)

    # Restore optimizer / scaler / RNG from checkpoint now that all objects exist.
    # Guarded for backward compat with older checkpoints that lack these keys.
    if resume_ckpt is not None:
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            log("[pretrain] restored optimizer state from checkpoint")
        if "scaler" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler"])
            log("[pretrain] restored GradScaler state from checkpoint")
        if "rng_cpu" in resume_ckpt:
            torch.set_rng_state(resume_ckpt["rng_cpu"])
        if "rng_cuda" in resume_ckpt and resume_ckpt["rng_cuda"] is not None and torch.cuda.is_available():
            saved_states = resume_ckpt["rng_cuda"]
            if len(saved_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved_states)
            else:
                log(
                    f"[pretrain] WARNING: checkpoint has {len(saved_states)} CUDA RNG states "
                    f"but current run has {torch.cuda.device_count()} device(s); "
                    "skipping CUDA RNG restore"
                )
        if "rng_numpy" in resume_ckpt:
            np.random.set_state(resume_ckpt["rng_numpy"])
        if "rng_python" in resume_ckpt:
            random.setstate(resume_ckpt["rng_python"])

    steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum_steps))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    start_epoch, global_step = resolve_resume_position(args, resume_ckpt)
    stop_global_step = global_step + args.max_steps if args.max_steps > 0 else -1
    best_out = resolve_best_out(args)
    early_stop_state = load_early_stop_state(args, resume_ckpt, best_out)
    t0 = time.time()
    log(
        "[pretrain] optimizer=AdamW "
        f"blr={args.blr:g} lr={args.lr:g} min_lr={args.min_lr:g} "
        f"betas=({args.adam_beta1:g}, {args.adam_beta2:g}) "
        f"eps={args.adam_eps:g} weight_decay={args.weight_decay:g} "
        f"clip_grad_norm={args.clip_grad_norm:g}"
    )
    log(
        f"[pretrain] per_gpu_batch={args.batch_size} "
        f"grad_accum_steps={args.grad_accum_steps} "
        f"effective_record_batch={effective_batch}"
    )
    if args.resume_ckpt:
        log(
            f"[pretrain] resume position start_epoch={start_epoch} "
            f"global_step={global_step}"
        )
    if val_loader is not None:
        log(
            f"[pretrain] validation enabled val_fraction={args.val_fraction:g} "
            f"patience={args.early_stop_patience} "
            f"min_delta={args.early_stop_min_delta:g} "
            f"best_out={best_out or '<disabled>'}"
        )
    reset_profile_memory(device, profile_enabled)
    profile_log(
        {
            "event": "start",
            "world_size": world,
            "rank_count": world,
            "device": str(device),
            "mae_backbone": args.mae_backbone,
            "per_gpu_batch": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_record_batch": effective_batch,
            "train_records": len(train_ds),
            "val_records": len(val_ds) if val_ds is not None else 0,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "lr": args.lr,
            "blr": args.blr,
            "workers": args.workers,
            "max_steps": args.max_steps,
            "amp": args.amp,
        }
    )

    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_items = 0
        # Phase B: epoch-level train loss (mean of per-optimizer-step avg losses).
        epoch_loss_sum = 0.0
        epoch_step_count = 0
        profile_next_batch_start = time.perf_counter()
        profile_accum_start = profile_next_batch_start
        profile_accum_data_seconds = 0.0
        profile_accum_h2d_seconds = 0.0
        profile_accum_compute_seconds = 0.0
        profile_accum_records = 0
        profile_accum_microbatches = 0
        for micro_step, imgs in enumerate(loader):
            if profile_enabled:
                data_seconds = time.perf_counter() - profile_next_batch_start
                if micro_step % args.grad_accum_steps == 0:
                    profile_accum_start = profile_next_batch_start
                    profile_accum_data_seconds = 0.0
                    profile_accum_h2d_seconds = 0.0
                    profile_accum_compute_seconds = 0.0
                    profile_accum_records = 0
                    profile_accum_microbatches = 0
                h2d_start = time.perf_counter()
            imgs = imgs.to(device, non_blocking=True)
            if profile_enabled:
                sync_profile_device(device, True)
                h2d_seconds = time.perf_counter() - h2d_start
            if micro_step % args.grad_accum_steps == 0:
                lr = cosine_lr(
                    global_step,
                    total_steps,
                    warmup_steps,
                    args.lr,
                    args.min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

            accum_group_start = (micro_step // args.grad_accum_steps) * args.grad_accum_steps
            accum_group_end = min(
                accum_group_start + args.grad_accum_steps,
                len(loader),
            )
            current_accum = accum_group_end - accum_group_start
            should_step = (
                (micro_step + 1) % args.grad_accum_steps == 0
                or (micro_step + 1) == len(loader)
            )
            sync_context = (
                model.no_sync()
                if is_dist() and not should_step
                else nullcontext()
            )
            if profile_enabled:
                compute_start = time.perf_counter()
            with sync_context:
                with autocast("cuda", enabled=args.amp, dtype=torch.float16):
                    if args.dataset_kind == "pilot_raw":
                        imgs = _render_raw_batch(imgs, args.patch_size_heat, args.image_size)
                    loss, _, _ = model(imgs, mask_ratio=args.mask_ratio)
                    scaled_loss = loss / current_accum
                scaler.scale(scaled_loss).backward()
            if profile_enabled:
                sync_profile_device(device, True)
                compute_seconds = time.perf_counter() - compute_start
                profile_accum_data_seconds += data_seconds
                profile_accum_h2d_seconds += h2d_seconds
                profile_accum_compute_seconds += compute_seconds
                profile_accum_records += int(imgs.shape[0]) * world
                profile_accum_microbatches += 1

            running_loss += loss.item()
            running_items += 1

            if should_step:
                optimizer_seconds = 0.0
                if profile_enabled:
                    optimizer_start = time.perf_counter()
                if args.clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(),
                        args.clip_grad_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if profile_enabled:
                    sync_profile_device(device, True)
                    optimizer_seconds = time.perf_counter() - optimizer_start

                avg_loss = running_loss / max(1, running_items)
                epoch_loss_sum += avg_loss
                epoch_step_count += 1
                if global_step % args.log_every == 0:
                    elapsed = time.time() - t0
                    log(f"ep {epoch} step {global_step}/{total_steps} "
                        f"loss {avg_loss:.4f} lr {lr:.2e} t {elapsed:.1f}s")
                if profile_enabled:
                    group_seconds = time.perf_counter() - profile_accum_start
                    memory_by_rank = collect_cuda_memory_mb(device)
                    profile_log(
                        {
                            "event": "optimizer_step",
                            "epoch": epoch,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "micro_step": micro_step,
                            "microbatches": profile_accum_microbatches,
                            "records": profile_accum_records,
                            "per_gpu_batch": args.batch_size,
                            "grad_accum_steps": args.grad_accum_steps,
                            "effective_record_batch": effective_batch,
                            "loss": avg_loss,
                            "lr": lr,
                            "seconds": group_seconds,
                            "data_seconds": profile_accum_data_seconds,
                            "h2d_seconds": profile_accum_h2d_seconds,
                            "forward_backward_seconds": profile_accum_compute_seconds,
                            "optimizer_seconds": optimizer_seconds,
                            "records_per_second": (
                                profile_accum_records / group_seconds
                                if group_seconds > 0
                                else 0.0
                            ),
                            "cuda_memory_mb_by_rank": memory_by_rank,
                        }
                    )
                    reset_profile_memory(device, True)
                running_loss = 0.0
                running_items = 0

                global_step += 1
                if 0 < stop_global_step <= global_step:
                    log("[pretrain] max-steps reached, stopping")
                    if args.no_save_on_max_steps:
                        log("[pretrain] max-steps checkpoint disabled")
                    else:
                        save_start = time.perf_counter()
                        _save(
                            raw_model,
                            args.out,
                            rank,
                            args,
                            epoch,
                            global_step,
                            optimizer,
                            scaler,
                            early_stop_state,
                        )
                        sync_profile_device(device, profile_enabled)
                        profile_log(
                            {
                                "event": "checkpoint",
                                "epoch": epoch,
                                "global_step": global_step,
                                "path": args.out,
                                "seconds": time.perf_counter() - save_start,
                            }
                        )
                    close_profile()
                    close_metrics()
                    cleanup_dist()
                    return
            if profile_enabled:
                profile_next_batch_start = time.perf_counter()

        val_loss = None
        improved = False
        if val_loader is not None:
            val_start = time.perf_counter()
            val_loss = evaluate_loss(
                model, val_loader, device, args
            )
            sync_profile_device(device, profile_enabled)
            profile_log(
                {
                    "event": "validation",
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_records": len(val_ds) if val_ds is not None else 0,
                    "val_loss": val_loss,
                    "seconds": time.perf_counter() - val_start,
                }
            )
            best_val_loss = early_stop_state["best_val_loss"]
            improved = val_loss < best_val_loss - args.early_stop_min_delta
            if improved:
                early_stop_state["best_val_loss"] = val_loss
                early_stop_state["best_epoch"] = epoch
                early_stop_state["early_stop_bad_epochs"] = 0
            elif args.early_stop_patience > 0:
                early_stop_state["early_stop_bad_epochs"] += 1
            best_display = early_stop_state["best_val_loss"]
            early_stop_progress = (
                f"bad_epochs {early_stop_state['early_stop_bad_epochs']}/"
                f"{args.early_stop_patience}"
                if args.early_stop_patience > 0
                else "early_stop disabled"
            )
            log(
                f"[pretrain] ep {epoch} val_loss {val_loss:.4f} "
                f"best_val_loss {best_display:.4f} "
                f"{early_stop_progress}"
            )

        save_start = time.perf_counter()
        _save(
            raw_model,
            args.out,
            rank,
            args,
            epoch,
            global_step,
            optimizer,
            scaler,
            early_stop_state,
            val_loss,
        )
        sync_profile_device(device, profile_enabled)
        profile_log(
            {
                "event": "checkpoint",
                "epoch": epoch,
                "global_step": global_step,
                "path": args.out,
                "seconds": time.perf_counter() - save_start,
            }
        )
        if improved and best_out:
            save_start = time.perf_counter()
            _save(
                raw_model,
                best_out,
                rank,
                args,
                epoch,
                global_step,
                optimizer,
                scaler,
                early_stop_state,
                val_loss,
            )
            sync_profile_device(device, profile_enabled)
            profile_log(
                {
                    "event": "checkpoint",
                    "epoch": epoch,
                    "global_step": global_step,
                    "path": best_out,
                    "seconds": time.perf_counter() - save_start,
                }
            )
        # Phase B: write per-epoch metrics to the always-on JSONL log.
        epoch_train_loss = epoch_loss_sum / max(1, epoch_step_count)
        metrics_entry = {
            "event": "epoch",
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 6),
            "val_loss": round(val_loss, 6) if val_loss is not None else None,
            "lr": round(lr, 8),
        }
        metrics_log(metrics_entry)

        # Phase B: save weights-only periodic checkpoint every N epochs.
        if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
            out_path = Path(args.out)
            periodic_path = out_path.parent / f"{out_path.stem}_ep{epoch + 1:03d}.pth"
            save_start = time.perf_counter()
            _save_weights_only(raw_model, str(periodic_path), rank)
            sync_profile_device(device, profile_enabled)
            profile_log(
                {
                    "event": "checkpoint",
                    "epoch": epoch,
                    "global_step": global_step,
                    "path": str(periodic_path),
                    "seconds": time.perf_counter() - save_start,
                    "weights_only": True,
                }
            )

        if (
            val_loader is not None
            and args.early_stop_patience > 0
            and early_stop_state["early_stop_bad_epochs"] >= args.early_stop_patience
        ):
            log(
                "[pretrain] early stopping triggered "
                f"at epoch {epoch}; best_epoch={early_stop_state['best_epoch']} "
                f"best_val_loss={early_stop_state['best_val_loss']:.4f}"
            )
            close_profile()
            close_metrics()
            cleanup_dist()
            return

    log(f"[pretrain] done. total {global_step} steps, {time.time() - t0:.1f}s")
    profile_log(
        {
            "event": "done",
            "global_step": global_step,
            "seconds": time.time() - t0,
        }
    )
    close_profile()
    close_metrics()
    cleanup_dist()


def _save(
    model: nn.Module,
    out: str,
    rank: int,
    args: argparse.Namespace,
    epoch: int,
    global_step: int,
    optimizer,
    scaler,
    early_stop_state: dict | None = None,
    val_loss: float | None = None,
) -> None:
    if rank != 0:
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "args": vars(args),
        "epoch": epoch,
        "next_epoch": epoch + 1,
        "global_step": global_step,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    if val_loss is not None:
        payload["val_loss"] = val_loss
    if early_stop_state is not None:
        best_val_loss = early_stop_state["best_val_loss"]
        payload.update(
            {
                "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                "best_epoch": early_stop_state["best_epoch"],
                "early_stop_bad_epochs": early_stop_state["early_stop_bad_epochs"],
                "early_stop_patience": early_stop_state["early_stop_patience"],
                "early_stop_min_delta": early_stop_state["early_stop_min_delta"],
                "best_out": early_stop_state["best_out"],
            }
        )
    torch.save(payload, out)
    print(f"[pretrain] saved {out}", flush=True)


def configure_lora_mlp_trainability(model: nn.Module) -> None:
    """Freeze the MAE encoder except LoRA(mlp) + norms; keep decoder + cross-channel trainable.

    Encoder trainable: block ``norm1``/``norm2``, the MLP LoRA adapters, and the final
    encoder ``norm``. Encoder frozen: ``patch_embed``, ``cls_token``, ``attn``, and the MLP
    base ``fc1``/``fc2`` weights. The MAE decoder (random-init, needed for reconstruction)
    and the cross-channel attention stack (outside ``mae``) stay trainable — build_model does
    not freeze them, and this function does not touch them.
    """
    mae = model.mae
    mae.patch_embed.requires_grad_(False)
    mae.cls_token.requires_grad_(False)
    for block in mae.blocks:
        block.attn.requires_grad_(False)
        for name, param in block.mlp.named_parameters():
            param.requires_grad = "lora_" in name  # train LoRA, freeze base fc1/fc2
        block.norm1.requires_grad_(True)
        block.norm2.requires_grad_(True)
    mae.norm.requires_grad_(True)


def add_weight_decay_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict]:
    decay, no_decay = [], []
    no_decay_tokens = ("pos_embed", "decoder_pos_embed", "cls_token", "mask_token", "lora_")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or any(token in name for token in no_decay_tokens):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    ]


def cleanup_dist() -> None:
    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
