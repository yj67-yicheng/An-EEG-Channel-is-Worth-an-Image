# reviewed
# multi-datasets fine-tuning runner + real-time report generator

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from finetune import (
    DEFAULT_ALIGNED_MAE_CKPT,
    MAE_TRAIN_MODES,
    describe_trainability,
    finetune_result_path,
    str2bool,
)
from tasks import safe_name
from tasks import TASK_CONFIGS, preprocessed_dir


DEFAULT_TASK_ORDER = [
    "MentalArithmetic",
    "BCIC2020-3",
    "Mumtaz2016",
    "FACED",
    "PhysioNet-MI",
    "ISRUC",
    "TUEV",
    "CHB-MIT",
    "TUAB",
    "SEED-V",
    "SHU-MI",
    "SEED-VIG",
    # "BCIC-IV-2a",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run downstream MAE fine-tuning for multiple tasks.")
    parser.add_argument("--datasets", nargs="*", default=None, choices=sorted(TASK_CONFIGS))
    parser.add_argument("--foundation-dir", default=str(DEFAULT_ALIGNED_MAE_CKPT))
    parser.add_argument("--model-dir", default="checkpoints/finetune_aligned")
    parser.add_argument("--mae-backbone", default="global_attn", choices=["global_attn"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--blr", type=float, default=5e-4)
    parser.add_argument("--head-lr", type=float, default=0.0)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--optimizer", choices=["AdamW", "SGD"], default="AdamW")
    parser.add_argument("--multi-lr", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--accum-iter", type=int, default=4)
    parser.add_argument("--layer-decay", type=float, default=0.65)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--clip-value", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--frozen", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--freeze-mae-encoder", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--mae-train-mode", choices=MAE_TRAIN_MODES, default="partial_mlp_norm")
    parser.add_argument("--use-pretrained-weights", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--mae-channel-batch-size", type=int, default=0)
    parser.add_argument("--amp", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--data-parallel", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--nproc-per-node", type=int, default=8,
                        help="Number of DDP worker processes per downstream task.")
    parser.add_argument("--global-attn-depth", type=int, default=2)
    parser.add_argument("--global-attn-num-heads", type=int, default=12)
    parser.add_argument("--global-attn-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--global-attn-dropout", type=float, default=0.0)
    parser.add_argument("--global-attn-attn-dropout", type=float, default=0.0)
    parser.add_argument("--global-attn-max-channels", type=int, default=128)
    parser.add_argument("--mae-mlp-lora", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--train-max-steps", type=int, default=-1)
    parser.add_argument("--eval-max-batches", type=int, default=-1)
    parser.add_argument("--train-fraction", type=float, default=None,
                        help="Few-shot fraction (0.01, 0.05, 0.10). Requires fewshot_splits.json.")
    parser.add_argument("--log-dir", default="logs/finetune_aligned")
    parser.add_argument("--report-json", default="reports/all_downstream_finetune_aligned.json")
    parser.add_argument("--report-txt", default="reports/all_downstream_finetune_aligned.txt")
    parser.add_argument("--skip-finished", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.early_stop_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be >= 0")
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_txt).parent.mkdir(parents=True, exist_ok=True)

    tasks = args.datasets if args.datasets else [task for task in DEFAULT_TASK_ORDER if task in TASK_CONFIGS]
    summary = {
        "started_at": now_utc(),
        "finished_at": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "python": sys.executable,
        "args": vars(args),
        "results": [],
    }
    write_reports(summary, args)

    for task_name in tasks:
        data_dir = preprocessed_dir(task_name)
        log_path = Path(args.log_dir) / f"{safe_name(task_name)}_{safe_name(args.mae_backbone)}.log"
        result_path = finetune_result_path(args, task_name)

        if not (data_dir / "data.mdb").exists():
            entry = {
                "task": task_name,
                "status": "skipped",
                "reason": f"prepared LMDB not found: {data_dir}",
                "log": str(log_path),
            }
            summary["results"].append(entry)
            print(f"[skip] {task_name}: {entry['reason']}", flush=True)
            write_reports(summary, args)
            continue

        if args.skip_finished and result_path.exists():
            result = load_json(result_path)
            entry = result_entry_from_json(task_name, result, result_path, log_path, "completed_existing")
            summary["results"].append(entry)
            print(f"[skip-finished] {task_name}: using {result_path}", flush=True)
            write_reports(summary, args)
            continue

        cmd = build_task_command(task_name, args)
        started = time.time()
        print(f"[start] {task_name}: log={log_path}", flush=True)
        with log_path.open("w") as log_file:
            log_file.write(f"$ {' '.join(cmd)}\n")
            log_file.flush()
            completed = subprocess.run(
                cmd,
                cwd=Path(__file__).resolve().parent,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )

        elapsed = round(time.time() - started, 2)
        if completed.returncode != 0:
            entry = {
                "task": task_name,
                "status": "failed",
                "returncode": completed.returncode,
                "elapsed_seconds": elapsed,
                "log": str(log_path),
            }
            summary["results"].append(entry)
            print(f"[failed] {task_name}: returncode={completed.returncode} elapsed={elapsed}s", flush=True)
            write_reports(summary, args)
            continue

        result = load_json(result_path)
        entry = result_entry_from_json(task_name, result, result_path, log_path, "completed")
        entry["elapsed_seconds"] = elapsed
        summary["results"].append(entry)
        print(
            f"[done] {task_name}: metric={entry.get('metric')} "
            f"ours={entry.get('ours_test_value')} cbramod={entry.get('cbramod_paper_value')} "
            f"diff={entry.get('absolute_difference')} elapsed={elapsed}s",
            flush=True,
        )
        write_reports(summary, args)

    summary["finished_at"] = now_utc()
    write_reports(summary, args)
    print(f"[summary] wrote {args.report_json}", flush=True)
    print(f"[summary] wrote {args.report_txt}", flush=True)
    return 0


def build_task_command(task_name: str, args: argparse.Namespace) -> list[str]:
    return [
        *torchrun_launcher(),
        "--standalone",
        "--nproc_per_node",
        str(args.nproc_per_node),
        "finetune.py",
        "--downstream-dataset",
        task_name,
        "--foundation-dir",
        args.foundation_dir,
        "--model-dir",
        args.model_dir,
        "--mae-backbone",
        args.mae_backbone,
        "--epochs",
        str(args.epochs),
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--early-stop-min-delta",
        str(args.early_stop_min_delta),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        *(["--lr", str(args.lr)] if args.lr is not None else []),
        "--blr",
        str(args.blr),
        "--head-lr",
        str(args.head_lr),
        "--min-lr",
        str(args.min_lr),
        "--weight-decay",
        str(args.weight_decay),
        "--optimizer",
        args.optimizer,
        "--multi-lr",
        str(args.multi_lr),
        "--accum-iter",
        str(args.accum_iter),
        "--layer-decay",
        str(args.layer_decay),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--drop-path",
        str(args.drop_path),
        "--clip-value",
        str(args.clip_value),
        "--dropout",
        str(args.dropout),
        "--label-smoothing",
        str(args.label_smoothing),
        "--frozen",
        str(args.frozen),
        "--freeze-mae-encoder",
        str(args.freeze_mae_encoder),
        "--mae-train-mode",
        args.mae_train_mode,
        "--use-pretrained-weights",
        str(args.use_pretrained_weights),
        "--mae-channel-batch-size",
        str(args.mae_channel_batch_size),
        "--amp",
        str(args.amp),
        "--data-parallel",
        str(args.data_parallel),
        "--device",
        args.device,
        "--global-attn-depth",
        str(args.global_attn_depth),
        "--global-attn-num-heads",
        str(args.global_attn_num_heads),
        "--global-attn-mlp-ratio",
        str(args.global_attn_mlp_ratio),
        "--global-attn-dropout",
        str(args.global_attn_dropout),
        "--global-attn-attn-dropout",
        str(args.global_attn_attn_dropout),
        "--global-attn-max-channels",
        str(args.global_attn_max_channels),
        "--mae-mlp-lora",
        str(args.mae_mlp_lora),
        "--lora-rank",
        str(args.lora_rank),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        str(args.lora_dropout),
        "--seed",
        str(args.seed),
        "--log-every",
        str(args.log_every),
        "--train-max-steps",
        str(args.train_max_steps),
        "--eval-max-batches",
        str(args.eval_max_batches),
        *(["--train-fraction", str(args.train_fraction)] if args.train_fraction is not None else []),
    ]


def torchrun_launcher() -> list[str]:
    # Prefer a torchrun binary sitting next to the active interpreter (a real
    # venv install). Otherwise fall back to `python -m torch.distributed.run`,
    # which is equivalent AND launches workers under THIS interpreter -- so a
    # --system-site-packages venv keeps its venv-only deps (e.g. lmdb), and we
    # never depend on `torchrun` being on PATH.
    candidate = Path(sys.executable).with_name("torchrun")
    if candidate.exists():
        return [str(candidate)]
    return [sys.executable, "-m", "torch.distributed.run"]


def result_entry_from_json(
    task_name: str,
    result: dict,
    result_path: Path,
    log_path: Path,
    status: str,
) -> dict:
    comparison = result.get("comparison_to_cbramod_pdf") or {}
    metric = comparison.get("paper_metric") or result.get("target_metric")
    ours = comparison.get("ours_test_value")
    if ours is None and metric:
        ours = (result.get("test") or {}).get(metric)
    return {
        "task": task_name,
        "status": status,
        "task_type": result.get("task_type"),
        "metric": metric,
        "best_epoch": result.get("best_epoch"),
        "best_val_value": result.get(f"best_val_{result.get('target_metric')}"),
        "epochs_completed": result.get("epochs_completed"),
        "early_stopped": result.get("early_stopped"),
        "stop_epoch": result.get("stop_epoch"),
        "ours_test_value": ours,
        "cbramod_paper_value": comparison.get("cbramod_paper_value"),
        "absolute_difference": comparison.get("absolute_difference"),
        "note": comparison.get("note"),
        "result_json": str(result_path),
        "log": str(log_path),
    }


def write_reports(summary: dict, args: argparse.Namespace) -> None:
    Path(args.report_json).write_text(json.dumps(summary, indent=2) + "\n")
    Path(args.report_txt).write_text(render_text_report(summary) + "\n")


def render_text_report(summary: dict) -> str:
    train_mode = report_train_mode(summary.get("args", {}))
    args = summary.get("args", {})
    early_stop_patience = int(args.get("early_stop_patience") or 0)
    early_stop_line = (
        "Early stopping: "
        f"patience={early_stop_patience}, "
        f"min_delta={float(args.get('early_stop_min_delta') or 0):g}"
        if early_stop_patience > 0
        else "Early stopping: disabled"
    )
    lines = [
        f"All Downstream Fine-Tuning ({args.get('mae_backbone', 'global_attn')})",
        f"Started: {summary.get('started_at')}",
        f"Finished: {summary.get('finished_at') or 'running'}",
        f"CUDA_VISIBLE_DEVICES: {summary.get('cuda_visible_devices') or '(not set)'}",
        early_stop_line,
        "",
        "Comparison note: CBraMod paper values are full fine-tuning results. "
        f"These runs use the MAE heatmap downstream model where we {describe_trainability(train_mode)}.",
        "",
        "| Task | Status | Metric | Ours test | CBraMod paper | Difference | Best epoch | Epochs | Log |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for entry in summary["results"]:
        if entry["status"] == "skipped":
            lines.append(
                f"| {entry['task']} | skipped |  |  |  |  |  |  | {entry.get('reason', '')} |"
            )
            continue
        if entry["status"] == "failed":
            lines.append(
                f"| {entry['task']} | failed |  |  |  |  |  |  | {entry.get('log', '')} |"
            )
            continue
        epochs = format_epochs(entry)
        lines.append(
            f"| {entry['task']} | {entry['status']} | {entry.get('metric') or ''} | "
            f"{format_value(entry.get('ours_test_value'))} | "
            f"{format_value(entry.get('cbramod_paper_value'))} | "
            f"{format_value(entry.get('absolute_difference'), signed=True)} | "
            f"{entry.get('best_epoch') if entry.get('best_epoch') is not None else ''} | "
            f"{epochs} | "
            f"{entry.get('log', '')} |"
        )
    return "\n".join(lines)


def format_epochs(entry: dict) -> str:
    completed = entry.get("epochs_completed")
    if completed is None:
        return ""
    if entry.get("early_stopped") and entry.get("stop_epoch") is not None:
        return f"{completed} (ES@{entry['stop_epoch']})"
    return str(completed)


def report_train_mode(args: dict) -> str:
    mode = args.get("mae_train_mode") or "auto"
    if args.get("mae_mlp_lora") and mode == "partial_mlp_norm":
        # Mirror finetune.resolve_mae_train_mode's LoRA auto-switch.
        return "lora_mlp_norm"
    if mode != "auto":
        return mode
    if args.get("frozen"):
        return "freeze_backbone"
    if args.get("freeze_mae_encoder"):
        return "freeze_mae"
    return "full"


def format_value(value: object, signed: bool = False) -> str:
    if value is None:
        return ""
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if signed:
        return f"{value_float:+.4f}"
    return f"{value_float:.4f}"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    raise SystemExit(main())
