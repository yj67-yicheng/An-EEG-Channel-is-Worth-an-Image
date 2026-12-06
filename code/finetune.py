# single downstream task fine-tuning script

from __future__ import annotations

import argparse
import json
import math
import os
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from dataloader.lmdb_dataset import make_dataset_loader
from metrics.downstream import autocast_context, evaluate_logits
from models.task import make_task_model
from tasks import CBRAMOD_PAPER_METRICS, safe_name
from tasks import TASK_CONFIGS, preprocessed_dir
from training_utils import cosine_lr, seed_everything, seed_worker


DEFAULT_ALIGNED_MAE_CKPT = Path("checkpoints/20pct_aligned.pth")


MAE_TRAIN_MODES = (
    "auto",
    "full",
    "freeze_mae",
    "freeze_backbone",
    "partial_mlp_norm",
    "lora_mlp_norm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune MAE downstream models.")
    parser.add_argument("--downstream-dataset", "--downstream_dataset",
                        default="MentalArithmetic", choices=sorted(TASK_CONFIGS))
    parser.add_argument("--datasets-dir", "--datasets_dir", default="",
                        help="Override prepared downstream LMDB path.")
    parser.add_argument("--foundation-dir", "--foundation_dir", default=str(DEFAULT_ALIGNED_MAE_CKPT))
    parser.add_argument("--model-dir", "--model_dir", default="checkpoints/finetune_aligned")
    parser.add_argument("--result-json", default="")
    parser.add_argument("--mae-backbone", default="global_attn", choices=["global_attn"])

    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop-patience", type=int, default=5,
                        help="Stop after this many non-improving validation epochs; "
                             "0 disables early stopping.")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0,
                        help="Minimum validation metric increase required to count "
                             "as an improvement.")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=32,
                        help="per-GPU batch size under DDP; global batch when using DataParallel")
    parser.add_argument("--num-workers", "--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None,
                        help="Actual LR. If unset, use MAE linear scaling: blr * effective_batch / 256.")
    parser.add_argument("--blr", type=float, default=5e-4,
                        help="MAE fine-tuning base LR before effective-batch scaling.")
    parser.add_argument("--head-lr", type=float, default=0.0,
                        help="Legacy head LR when --layer-decay <= 0 and --multi-lr is true.")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=5e-2)
    parser.add_argument("--optimizer", choices=["AdamW", "SGD"], default="AdamW")
    parser.add_argument("--multi-lr", "--multi_lr", type=str2bool, nargs="?",
                        const=True, default=False,
                        help="Legacy two-LR mode used only when --layer-decay <= 0.")
    parser.add_argument("--accum-iter", type=int, default=4,
                        help="MAE gradient accumulation steps for effective batch size.")
    parser.add_argument("--layer-decay", type=float, default=0.65,
                        help="MAE layer-wise LR decay. Set <=0 to use legacy optimizer grouping.")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--clip-value", "--clip_value", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", "--label_smoothing", type=float, default=0.1)
    parser.add_argument("--frozen", type=str2bool, nargs="?", const=True, default=False,
                        help="Freeze the full backbone and train only the classifier head.")
    parser.add_argument("--freeze-mae-encoder", type=str2bool, nargs="?",
                        const=True, default=False,
                        help="Freeze only backbone.mae; useful for training global_attn + head.")
    parser.add_argument("--mae-train-mode", choices=MAE_TRAIN_MODES, default="partial_mlp_norm",
                        help=(
                            "Explicit MAE downstream trainability policy. 'auto' keeps "
                            "legacy --frozen/--freeze-mae-encoder behavior."
                        ))
    parser.add_argument("--use-pretrained-weights", "--use_pretrained_weights",
                        type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--mae-channel-batch-size", type=int, default=0)
    parser.add_argument("--amp", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--data-parallel", type=str2bool, nargs="?", const=True, default=False)

    parser.add_argument("--global-attn-depth", type=int, default=2)
    parser.add_argument("--global-attn-num-heads", type=int, default=12)
    parser.add_argument("--global-attn-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--global-attn-dropout", type=float, default=0.0)
    parser.add_argument("--global-attn-attn-dropout", type=float, default=0.0)
    parser.add_argument("--global-attn-max-channels", type=int, default=128)

    parser.add_argument("--mae-mlp-lora", type=str2bool, nargs="?", const=True, default=False,
                        help="LoRA-adapt the MAE encoder MLP: load the pretrained LoRA and "
                             "continue training LoRA(mlp) + norms (encoder attn/patch_embed/MLP "
                             "base stay frozen). Auto-selects the 'lora_mlp_norm' train mode. "
                             "Must match the pretrained checkpoint's LoRA config.")
    parser.add_argument("--lora-rank", type=int, default=8,
                        help="LoRA rank r for the encoder MLP adapters")
    parser.add_argument("--lora-alpha", type=float, default=16.0,
                        help="LoRA alpha (scaling = alpha / r) for the encoder MLP adapters")
    parser.add_argument("--lora-dropout", type=float, default=0.0,
                        help="dropout applied to the LoRA input path")

    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--train-max-steps", type=int, default=-1,
                        help="Stop after this many optimizer steps; for smoke tests.")
    parser.add_argument("--eval-max-batches", type=int, default=-1,
                        help="Evaluate only this many batches; for smoke tests.")
    parser.add_argument("--train-fraction", type=float, default=None,
                        help="Use a pre-built few-shot fraction from fewshot_splits.json "
                             "(0.01, 0.05, 0.10). Requires preprocessors/fewshot_splits.py "
                             "to have been run on the dataset first.")
    return parser.parse_args()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_dist(args: argparse.Namespace) -> tuple[int, int, int, torch.device]:
    requested = torch.device(args.device)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        use_cuda = requested.type == "cuda" and torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        if use_cuda:
            torch.cuda.set_device(local_rank)
            return rank, local_rank, world, torch.device(f"cuda:{local_rank}")
        return rank, local_rank, world, torch.device("cpu")

    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but CUDA is not available")
    return 0, 0, 1, requested


def cleanup_dist() -> None:
    if is_dist():
        dist.destroy_process_group()


def barrier() -> None:
    if is_dist():
        dist.barrier()


def rank_logger(rank: int):
    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    return log


def broadcast_object(value, src: int = 0):
    if not is_dist():
        return value
    objects = [value]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]


class NonPaddedDistributedSampler(Sampler[int]):
    def __init__(self, dataset, num_replicas: int, rank: int) -> None:
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        if len(self.dataset) <= self.rank:
            return 0
        return (len(self.dataset) - 1 - self.rank) // self.num_replicas + 1


def maybe_distribute_loaders(
    data_loader: dict,
    args: argparse.Namespace,
    rank: int,
    world: int,
) -> tuple[dict, dict]:
    if world == 1:
        return data_loader, {}

    loaders, samplers = {}, {}
    for split, loader in data_loader.items():
        if split == "train":
            sampler = DistributedSampler(
                loader.dataset,
                num_replicas=world,
                rank=rank,
                shuffle=True,
                seed=args.seed,
                drop_last=False,
            )
        else:
            sampler = NonPaddedDistributedSampler(loader.dataset, world, rank)
        samplers[split] = sampler
        loaders[split] = DataLoader(
            loader.dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=loader.collate_fn,
            num_workers=args.num_workers,
            pin_memory=str(args.device).startswith("cuda"),
            drop_last=False,
            persistent_workers=args.num_workers > 0,
            worker_init_fn=seed_worker,
        )
    return loaders, samplers


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, (DDP, torch.nn.DataParallel)):
        return model.module
    return model


def reduce_mean(value: float, count: int, device: torch.device) -> float:
    if not is_dist():
        return value
    stats = torch.tensor([value * count, float(count)], device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total_count = max(float(stats[1].item()), 1.0)
    return float((stats[0] / total_count).item())


def predict_model_logits_local(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    amp: bool = False,
    max_batches: int = -1,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    model.eval()
    outputs, targets = [], []
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader):
            if 0 <= max_batches <= batch_idx:
                break
            x = x.to(device, non_blocking=True)
            with autocast_context(device, amp):
                outputs.append(model(x).detach().cpu())
            targets.append(y.detach().cpu().reshape(-1))
    if not outputs:
        return None, None
    return torch.cat(outputs, dim=0), torch.cat(targets, dim=0)


def evaluate_model_distributed(
    model: torch.nn.Module,
    loader,
    task_type: str,
    device: torch.device,
    amp: bool,
    max_batches: int,
    rank: int,
    world: int,
) -> dict | None:
    logits, targets = predict_model_logits_local(model, loader, device, amp, max_batches)
    payload = None if logits is None or targets is None else (logits, targets)
    if world == 1:
        if payload is None:
            raise ValueError("evaluation loader produced no batches")
        return evaluate_logits(payload[0], payload[1], task_type)

    gathered = [None for _ in range(world)]
    dist.all_gather_object(gathered, payload)
    if rank != 0:
        return None
    parts = [item for item in gathered if item is not None]
    if not parts:
        raise ValueError("evaluation loader produced no batches across all ranks")
    return evaluate_logits(
        torch.cat([item[0] for item in parts], dim=0),
        torch.cat([item[1] for item in parts], dim=0),
        task_type,
    )


def main() -> None:
    args = parse_args()
    if args.accum_iter < 1:
        raise ValueError("--accum-iter must be >= 1")
    if args.early_stop_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be >= 0")
    rank, local_rank, world, device = setup_dist(args)
    args.device = str(device)
    try:
        seed_everything(args.seed)
        task_name = args.downstream_dataset
        cfg = TASK_CONFIGS[task_name]
        data_dir = Path(args.datasets_dir) if args.datasets_dir else preprocessed_dir(task_name)
        if not (data_dir / "data.mdb").exists():
            raise FileNotFoundError(f"prepared LMDB not found: {data_dir}")

        log = rank_logger(rank)
        log(
            f"[finetune] task={task_name} backbone={args.mae_backbone} "
            f"device={device} world_size={world} epochs={args.epochs} "
            f"per_gpu_batch={args.batch_size} dataset_dir={data_dir}"
        )

        data_loader, model = build_data_and_model(task_name, cfg, data_dir, args)
        data_loader, samplers = maybe_distribute_loaders(data_loader, args, rank, world)
        trainability = configure_trainability(model, args, log)
        model.to(device)
        if is_dist():
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )
        elif args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        raw_model = unwrap_model(model)

        effective_batch = args.batch_size * world * args.accum_iter
        if args.lr is None:
            args.lr = args.blr * effective_batch / 256
        optimizer = build_optimizer(raw_model, args)
        train_steps_per_epoch = max(1, math.ceil(len(data_loader["train"]) / args.accum_iter))
        total_scheduler_steps = args.epochs * train_steps_per_epoch
        if args.train_max_steps > 0:
            total_scheduler_steps = min(total_scheduler_steps, args.train_max_steps)
        warmup_steps = min(total_scheduler_steps, train_steps_per_epoch * args.warmup_epochs)
        scheduler_state = {
            "type": "warmup_cosine",
            "total_steps": total_scheduler_steps,
            "warmup_steps": warmup_steps,
            "min_lr": args.min_lr,
        }
        log(
            "[finetune] optimizer="
            f"{args.optimizer} blr={args.blr:g} lr={args.lr:g} "
            f"effective_batch={effective_batch} accum_iter={args.accum_iter} "
            f"layer_decay={args.layer_decay:g} warmup_epochs={args.warmup_epochs} "
            f"warmup_steps={warmup_steps} total_steps={total_scheduler_steps}"
        )
        scaler = GradScaler(device.type, enabled=args.amp and device.type == "cuda")

        out_dir = Path(args.model_dir)
        best_ckpt_path = checkpoint_path(args, task_name)
        result_path = Path(args.result_json) if args.result_json else finetune_result_path(args, task_name)
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            result_path.parent.mkdir(parents=True, exist_ok=True)
        barrier()

        best = {"epoch": -1, "metric": -float("inf"), "path": str(best_ckpt_path)}
        early_stop_bad_epochs = 0
        early_stopped = False
        stop_epoch = None
        history = []
        global_step = 0
        start_time = time.time()

        for epoch in range(1, args.epochs + 1):
            train_sampler = samplers.get("train")
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)

            (
                epoch_loss,
                loss_count,
                steps,
                global_step,
                stop_training,
            ) = train_one_epoch(
                model=model,
                loader=data_loader["train"],
                cfg=cfg,
                args=args,
                device=device,
                optimizer=optimizer,
                total_steps=total_scheduler_steps,
                warmup_steps=warmup_steps,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                rank=rank,
            )
            epoch_loss = reduce_mean(epoch_loss, loss_count, device)
            val_metrics = evaluate_model_distributed(
                raw_model,
                data_loader["val"],
                cfg["task_type"],
                device,
                args.amp,
                args.eval_max_batches,
                rank,
                world,
            )

            control = {
                "stop": bool(stop_training),
                "early_stopped": False,
                "stop_epoch": None,
            }
            if rank == 0:
                assert val_metrics is not None
                current_metric = float(val_metrics[cfg["metric"]])
                lrs = [group["lr"] for group in optimizer.param_groups]
                improved = is_better(
                    current_metric,
                    best["metric"],
                    best["epoch"],
                    args.early_stop_min_delta,
                )
                if improved:
                    early_stop_bad_epochs = 0
                elif args.early_stop_patience > 0:
                    early_stop_bad_epochs += 1

                history_entry = {
                    "epoch": epoch,
                    "train_loss": epoch_loss,
                    "steps": steps,
                    "val": val_metrics,
                    "lr": lrs,
                    "improved": improved,
                    "early_stop_bad_epochs": early_stop_bad_epochs,
                    "elapsed_seconds": round(time.time() - start_time, 2),
                }
                history.append(history_entry)
                early_stop_progress = (
                    f" early_stop_bad_epochs={early_stop_bad_epochs}/{args.early_stop_patience}"
                    if args.early_stop_patience > 0
                    else ""
                )
                log(
                    f"epoch {epoch:03d} train_loss={epoch_loss:.5f} "
                    f"val_{cfg['metric']}={current_metric:.5f} "
                    f"lr={','.join(f'{lr:.2e}' for lr in lrs)} "
                    f"steps={global_step}{early_stop_progress}"
                )

                if improved:
                    best = {"epoch": epoch, "metric": current_metric, "path": str(best_ckpt_path)}
                    save_checkpoint(
                        best_ckpt_path,
                        raw_model,
                        args,
                        epoch,
                        val_metrics,
                        best,
                    )
                    log(f"[finetune] saved best checkpoint: {best_ckpt_path}")

                if stop_training:
                    log("[finetune] train-max-steps reached, stopping")
                    control["stop"] = True
                elif (
                    args.early_stop_patience > 0
                    and early_stop_bad_epochs >= args.early_stop_patience
                ):
                    early_stopped = True
                    stop_epoch = epoch
                    control.update(
                        {
                            "stop": True,
                            "early_stopped": True,
                            "stop_epoch": epoch,
                        }
                    )
                    log(
                        "[finetune] early stopping triggered "
                        f"at epoch {epoch}; best_epoch={best['epoch']} "
                        f"best_{cfg['metric']}={best['metric']:.5f}"
                    )

            control = broadcast_object(control)
            if control["early_stopped"]:
                early_stopped = True
                stop_epoch = control["stop_epoch"]
            if control["stop"]:
                break

        if rank == 0 and best["epoch"] < 0:
            best = {"epoch": epoch, "metric": current_metric, "path": str(best_ckpt_path)}
            save_checkpoint(
                best_ckpt_path,
                raw_model,
                args,
                epoch,
                val_metrics,
                best,
            )
        barrier()

        state = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(state["model"])
        final_val = evaluate_model_distributed(
            raw_model,
            data_loader["val"],
            cfg["task_type"],
            device,
            args.amp,
            args.eval_max_batches,
            rank,
            world,
        )
        test_metrics = evaluate_model_distributed(
            raw_model,
            data_loader["test"],
            cfg["task_type"],
            device,
            args.amp,
            args.eval_max_batches,
            rank,
            world,
        )

        if rank == 0:
            assert final_val is not None and test_metrics is not None
            result = {
                "task": task_name,
                "task_type": cfg["task_type"],
                "target_metric": cfg["metric"],
                "mae_backbone": args.mae_backbone,
                "head": "patch_meanpool_concat_linear",
                "receipt": {
                    "family": "mae_finetune",
                    "effective_batch": effective_batch,
                    "blr": args.blr,
                    "lr": args.lr,
                    "accum_iter": args.accum_iter,
                    "world_size": world,
                    "per_gpu_batch": args.batch_size,
                    "layer_decay": args.layer_decay,
                    "warmup_epochs": args.warmup_epochs,
                    "warmup_steps": warmup_steps,
                    "total_scheduler_steps": total_scheduler_steps,
                    "drop_path": args.drop_path,
                    "weight_decay": args.weight_decay,
                    "clip_value": args.clip_value,
                    "early_stop_patience": args.early_stop_patience,
                    "early_stop_min_delta": args.early_stop_min_delta,
                    "mae_train_mode": args.mae_train_mode,
                    "resolved_mae_train_mode": trainability["mode"],
                    "trainability_description": trainability["description"],
                    "trainable_params": trainability["trainable_params"],
                    "total_params": trainability["total_params"],
                    "mae_encoder_frozen": args.freeze_mae_encoder,
                    "full_backbone_frozen": args.frozen,
                },
                "epochs_requested": args.epochs,
                "epochs_completed": len(history),
                "early_stopped": early_stopped,
                "stop_epoch": stop_epoch,
                "early_stop_bad_epochs": early_stop_bad_epochs,
                "early_stop_patience": args.early_stop_patience,
                "early_stop_min_delta": args.early_stop_min_delta,
                "seed": args.seed,
                "dataset_dir": str(data_dir),
                "best_epoch": best["epoch"],
                f"best_val_{cfg['metric']}": best["metric"],
                "final_val": final_val,
                "test": test_metrics,
                "comparison_to_cbramod_pdf": comparison_to_cbramod(task_name, test_metrics, args),
                "checkpoint": str(best_ckpt_path),
                "history": history,
                "elapsed_seconds": round(time.time() - start_time, 2),
            }
            result_path.write_text(json.dumps(json_safe(result), indent=2) + "\n")
            log("[finetune] final")
            log(json.dumps(json_safe(result), indent=2))
            log(f"[finetune] wrote {result_path}")
    finally:
        cleanup_dist()


def _fewshot_split_key(fraction: float) -> str:
    pct = round(fraction * 100)
    return f"train_{pct}pct"


def _load_fewshot_keys(data_dir: Path, fraction: float) -> list[str]:
    sidecar = data_dir / "fewshot_splits.json"
    if not sidecar.exists():
        raise FileNotFoundError(
            f"fewshot_splits.json not found at {sidecar}. "
            "Run: python preprocessors/fewshot_splits.py"
        )
    splits = json.loads(sidecar.read_text())
    key = _fewshot_split_key(fraction)
    if key not in splits:
        available = [k for k in splits if k.startswith("train_")]
        raise KeyError(
            f"fraction {fraction} maps to split key {key!r} which is not in "
            f"{sidecar}. Available: {available}"
        )
    return splits[key]


def build_data_and_model(task_name: str, cfg: dict, data_dir: Path, args: argparse.Namespace):
    train_keys = None
    if getattr(args, "train_fraction", None) is not None:
        train_keys = _load_fewshot_keys(data_dir, args.train_fraction)

    params = Namespace(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        datasets_dir=str(data_dir),
        dropout=args.dropout,
        use_pretrained_weights=args.use_pretrained_weights,
        foundation_dir=args.foundation_dir,
        mae_channel_batch_size=args.mae_channel_batch_size,
        mae_backbone=args.mae_backbone,
        drop_path=args.drop_path,
        global_attn_depth=args.global_attn_depth,
        global_attn_num_heads=args.global_attn_num_heads,
        global_attn_mlp_ratio=args.global_attn_mlp_ratio,
        global_attn_dropout=args.global_attn_dropout,
        global_attn_attn_dropout=args.global_attn_attn_dropout,
        global_attn_max_channels=args.global_attn_max_channels,
        mae_mlp_lora=args.mae_mlp_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_of_classes=cfg["num_classes"],
        downstream_dataset=task_name,
    )
    data_loader = make_dataset_loader(task_name, params).get_data_loader(train_keys=train_keys)
    model = make_task_model(task_name, params)
    return data_loader, model


def configure_trainability(model: torch.nn.Module, args: argparse.Namespace, log=print) -> dict:
    for param in model.parameters():
        param.requires_grad = True

    freeze_unused_mae_decoder(model)
    mode = resolve_mae_train_mode(args)
    if mode == "freeze_backbone":
        for param in model.backbone.parameters():
            param.requires_grad = False
    elif mode == "freeze_mae" and hasattr(model.backbone, "mae"):
        for param in model.backbone.mae.parameters():
            param.requires_grad = False
    elif mode == "partial_mlp_norm":
        configure_partial_mlp_norm_trainability(model)
    elif mode == "lora_mlp_norm":
        configure_lora_mlp_norm_trainability(model)
    elif mode != "full":
        raise ValueError(f"unknown resolved MAE train mode {mode!r}")

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    description = describe_trainability(mode)
    log(
        f"[finetune] mae_train_mode={args.mae_train_mode} resolved={mode} "
        f"trainable_params={trainable:,}/{total:,}"
    )
    log(f"[finetune] trainability={description}")
    return {
        "mode": mode,
        "description": description,
        "trainable_params": trainable,
        "total_params": total,
    }


def resolve_mae_train_mode(args: argparse.Namespace) -> str:
    mode = getattr(args, "mae_train_mode", "auto")
    if getattr(args, "mae_mlp_lora", False) and mode == "partial_mlp_norm":
        # LoRA requires the base MLP frozen; partial_mlp_norm (the default) would train
        # the full MLP. Switch to the LoRA-aware variant.
        return "lora_mlp_norm"
    if mode != "auto":
        return mode
    if args.frozen:
        return "freeze_backbone"
    if args.freeze_mae_encoder:
        return "freeze_mae"
    return "full"


def configure_partial_mlp_norm_trainability(model: torch.nn.Module) -> None:
    mae = getattr(getattr(model, "backbone", None), "mae", None)
    if mae is None:
        raise ValueError("--mae-train-mode partial_mlp_norm requires a backbone.mae module")

    for param in mae.parameters():
        param.requires_grad = False

    blocks = getattr(mae, "blocks", None)
    if blocks is None:
        raise ValueError("--mae-train-mode partial_mlp_norm requires backbone.mae.blocks")

    for block in blocks:
        for module_name in ("mlp", "norm1", "norm2"):
            module = getattr(block, module_name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True

    final_norm = getattr(mae, "norm", None)
    if final_norm is not None:
        for param in final_norm.parameters():
            param.requires_grad = True


def configure_lora_mlp_norm_trainability(model: torch.nn.Module) -> None:
    """Like partial_mlp_norm, but the encoder MLP is LoRA-adapted: freeze the MLP base
    weights and train only the LoRA adapters plus the norms.

    Requires the backbone to have been built with ``--mae-mlp-lora`` (so ``block.mlp.fc1``
    /``fc2`` are :class:`mae.lora.LoRALinear`). Trainable: per-block ``mlp`` LoRA adapters,
    ``norm1``/``norm2``, and the final encoder ``norm``. Frozen: ``attn``, ``patch_embed``,
    ``cls_token``, and the MLP base ``fc1``/``fc2`` weights. The global attention stack and
    classifier stay trainable (set outside this function); the decoder is frozen by
    ``freeze_unused_mae_decoder``.
    """
    mae = getattr(getattr(model, "backbone", None), "mae", None)
    if mae is None:
        raise ValueError("--mae-train-mode lora_mlp_norm requires a backbone.mae module")

    for param in mae.parameters():
        param.requires_grad = False

    blocks = getattr(mae, "blocks", None)
    if blocks is None:
        raise ValueError("--mae-train-mode lora_mlp_norm requires backbone.mae.blocks")

    saw_lora = False
    for block in blocks:
        for name, param in block.mlp.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
                saw_lora = True
        for module_name in ("norm1", "norm2"):
            module = getattr(block, module_name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True

    if not saw_lora:
        raise ValueError(
            "--mae-train-mode lora_mlp_norm found no LoRA adapters in backbone.mae; "
            "pass --mae-mlp-lora so the encoder MLP is LoRA-injected"
        )

    final_norm = getattr(mae, "norm", None)
    if final_norm is not None:
        for param in final_norm.parameters():
            param.requires_grad = True


def describe_trainability(mode: str) -> str:
    descriptions = {
        "full": "train MAE encoder, global attention, and classifier; keep MAE decoder frozen",
        "freeze_mae": "freeze all MAE weights; train global attention and classifier",
        "freeze_backbone": "freeze full backbone; train classifier only",
        "partial_mlp_norm": (
            "train MAE encoder block MLP/norm layers, final MAE encoder norm, "
            "all global attention, and classifier"
        ),
        "lora_mlp_norm": (
            "train MAE encoder block MLP LoRA adapters + norm layers, final MAE encoder "
            "norm, all global attention, and classifier; encoder attn and MLP base frozen"
        ),
    }
    return descriptions[mode]


def freeze_unused_mae_decoder(model: torch.nn.Module) -> None:
    """Downstream fine-tuning uses the MAE encoder features, not the MAE decoder."""

    mae = getattr(getattr(model, "backbone", None), "mae", None)
    if mae is None:
        return
    decoder_names = (
        "decoder_embed",
        "mask_token",
        "decoder_pos_embed",
        "decoder_blocks",
        "decoder_norm",
        "decoder_pred",
    )
    for name in decoder_names:
        module_or_param = getattr(mae, name, None)
        if module_or_param is None:
            continue
        if isinstance(module_or_param, torch.nn.Parameter):
            module_or_param.requires_grad = False
        else:
            for param in module_or_param.parameters():
                param.requires_grad = False


def build_optimizer(model: torch.nn.Module, args: argparse.Namespace):
    if args.optimizer == "AdamW" and args.layer_decay > 0:
        groups = build_layer_decay_param_groups(model, args)
        if not groups:
            raise ValueError("no trainable parameters; check --frozen and model configuration")
        if not is_dist() or dist.get_rank() == 0:
            print(f"[finetune] optimizer_groups={len(groups)} layer_decay={args.layer_decay:g}", flush=True)
        return torch.optim.AdamW(groups, lr=args.lr)

    backbone_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    if args.multi_lr:
        if args.optimizer == "AdamW":
            head_lr = args.head_lr if args.head_lr > 0 else 1e-3 * (args.batch_size / 256) ** 0.5
        else:
            head_lr = args.head_lr if args.head_lr > 0 else args.lr * 5.0
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": args.lr, "lr_scale": 1.0})
        if other_params:
            groups.append({
                "params": other_params,
                "lr": head_lr,
                "lr_scale": head_lr / args.lr if args.lr > 0 else 1.0,
            })
    else:
        groups = [{
            "params": [param for param in model.parameters() if param.requires_grad],
            "lr": args.lr,
            "lr_scale": 1.0,
        }]

    if not groups:
        raise ValueError("no trainable parameters; check --frozen and model configuration")
    if args.optimizer == "AdamW":
        return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(groups, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)


def build_layer_decay_param_groups(
    model: torch.nn.Module,
    args: argparse.Namespace,
) -> list[dict]:
    num_layers = mae_encoder_depth(model)
    max_layer_id = num_layers + 1
    layer_scales = [
        args.layer_decay ** (max_layer_id - layer_id)
        for layer_id in range(max_layer_id + 1)
    ]
    groups: dict[tuple[int, bool], dict] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_id = parameter_layer_id(name, num_layers)
        no_decay = is_no_weight_decay_param(name, param)
        key = (layer_id, no_decay)
        if key not in groups:
            lr_scale = layer_scales[layer_id]
            groups[key] = {
                "params": [],
                "lr": args.lr * lr_scale,
                "lr_scale": lr_scale,
                "weight_decay": 0.0 if no_decay else args.weight_decay,
                "group_name": f"layer_{layer_id}_{'no_decay' if no_decay else 'decay'}",
            }
        groups[key]["params"].append(param)
    return list(groups.values())


def mae_encoder_depth(model: torch.nn.Module) -> int:
    mae = getattr(getattr(model, "backbone", None), "mae", None)
    blocks = getattr(mae, "blocks", None)
    return len(blocks) if blocks is not None else 12


def parameter_layer_id(name: str, num_layers: int) -> int:
    name = name.removeprefix("module.")
    prefix = "backbone.mae."
    if not name.startswith(prefix):
        return num_layers + 1
    inner = name[len(prefix):]
    if inner.startswith(("cls_token", "pos_embed", "patch_embed")):
        return 0
    if inner.startswith("blocks."):
        parts = inner.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1]) + 1
    if inner.startswith("norm"):
        return num_layers
    return num_layers + 1


def is_no_weight_decay_param(name: str, param: torch.nn.Parameter) -> bool:
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    no_decay_tokens = ("pos_embed", "cls_token", "mask_token", "lora_")
    return any(token in name for token in no_decay_tokens)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    cfg: dict,
    args: argparse.Namespace,
    device: torch.device,
    optimizer,
    total_steps: int,
    warmup_steps: int,
    scaler: GradScaler,
    epoch: int,
    global_step: int,
    rank: int,
) -> tuple[float, int, int, int, bool]:
    model.train()
    losses = []
    steps = 0
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)
    for batch_idx, (x, y) in enumerate(loader):
        if 0 <= args.train_max_steps <= global_step:
            return (
                float(np.mean(losses)) if losses else 0.0,
                len(losses),
                steps,
                global_step,
                True,
            )

        if batch_idx % args.accum_iter == 0:
            lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
            set_optimizer_lr(optimizer, lr)

        accum_group_start = (batch_idx // args.accum_iter) * args.accum_iter
        accum_group_end = min(accum_group_start + args.accum_iter, num_batches)
        current_accum = accum_group_end - accum_group_start
        should_step = (
            (batch_idx + 1) % args.accum_iter == 0
            or (batch_idx + 1) == num_batches
        )

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device, args.amp):
            logits = model(x)
            loss = task_loss(logits, y, cfg["task_type"], args.label_smoothing)
            scaled_loss = loss / current_accum
        scaler.scale(scaled_loss).backward()

        losses.append(float(loss.detach().cpu().item()))
        if should_step:
            if args.clip_value > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad],
                    args.clip_value,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            global_step += 1
            if rank == 0 and args.log_every > 0 and global_step % args.log_every == 0:
                print(
                    f"epoch {epoch:03d} step {global_step} "
                    f"loss={losses[-1]:.5f} "
                    f"lr={format_optimizer_lrs(optimizer)}",
                    flush=True,
                )
    stop = 0 <= args.train_max_steps <= global_step
    return (
        float(np.mean(losses)) if losses else 0.0,
        len(losses),
        steps,
        global_step,
        stop,
    )


def set_optimizer_lr(optimizer, base_lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = base_lr * group.get("lr_scale", 1.0)


def format_optimizer_lrs(optimizer) -> str:
    return ",".join(f"{group['lr']:.2e}" for group in optimizer.param_groups)


def task_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    task_type: str,
    label_smoothing: float,
) -> torch.Tensor:
    if task_type == "multiclass":
        return F.cross_entropy(logits, target.long().reshape(-1), label_smoothing=label_smoothing)
    if task_type == "binary":
        return F.binary_cross_entropy_with_logits(logits.reshape(-1), target.float().reshape(-1))
    if task_type == "regression":
        return F.mse_loss(logits.reshape(-1), target.float().reshape(-1))
    raise ValueError(f"unknown task_type {task_type!r}")


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    args: argparse.Namespace,
    epoch: int,
    val_metrics: dict,
    best: dict,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "best": best,
        },
        path,
    )


def is_better(
    current: float,
    best: float,
    best_epoch: int,
    min_delta: float = 0.0,
) -> bool:
    if best_epoch < 0:
        return True
    if math.isnan(current):
        return False
    if math.isnan(best):
        return True
    return current > best + min_delta


def comparison_to_cbramod(task_name: str, test_metrics: dict, args: argparse.Namespace) -> dict | None:
    paper = CBRAMOD_PAPER_METRICS.get(task_name)
    if paper is None:
        return None
    ours = test_metrics.get(paper["metric"])
    diff = None if ours is None or math.isnan(float(ours)) else float(ours) - paper["value"]
    train_mode = resolve_mae_train_mode(args)
    return {
        "paper_metric": paper["metric"],
        "cbramod_paper_value": paper["value"],
        "ours_test_value": ours,
        "absolute_difference": diff,
        "note": (
            "CBraMod paper value is full downstream fine-tuning; ours uses the "
            f"{args.mae_backbone} MAE heatmap backbone where we "
            f"{describe_trainability(train_mode)}."
        ),
    }


def checkpoint_path(args: argparse.Namespace, task_name: str) -> Path:
    return Path(args.model_dir) / f"{safe_name(task_name)}_{safe_name(args.mae_backbone)}_finetune_best.pth"


def finetune_result_path(args: argparse.Namespace, task_name: str) -> Path:
    return Path(args.model_dir) / f"{safe_name(task_name)}_{safe_name(args.mae_backbone)}_finetune_result.json"


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


if __name__ == "__main__":
    main()
