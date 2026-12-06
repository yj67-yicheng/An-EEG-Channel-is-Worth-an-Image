from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


def evaluate_probe(
    probe: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    task_type: str,
    device: torch.device,
    batch_size: int,
) -> dict:
    logits = predict_logits(probe, x, device, batch_size)
    return evaluate_logits(logits, y, task_type)


def evaluate_model(
    model: torch.nn.Module,
    loader,
    task_type: str,
    device: torch.device,
    amp: bool = False,
    max_batches: int = -1,
) -> dict:
    logits, y = predict_model_logits(model, loader, device, amp, max_batches)
    return evaluate_logits(logits, y, task_type)


def evaluate_logits(logits: torch.Tensor, y: torch.Tensor, task_type: str) -> dict:
    if task_type == "binary":
        return evaluate_binary(logits, y)
    if task_type == "multiclass":
        return evaluate_multiclass(logits, y)
    if task_type == "regression":
        return evaluate_regression(logits, y)
    raise ValueError(f"unknown task_type {task_type!r}")


def predict_logits(
    probe: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    probe.eval()
    outputs = []
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            outputs.append(probe(xb.to(device)).cpu())
    return torch.cat(outputs, dim=0)


def predict_model_logits(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    amp: bool = False,
    max_batches: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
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
        raise ValueError("evaluation loader produced no batches")
    return torch.cat(outputs, dim=0), torch.cat(targets, dim=0)


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def evaluate_binary(logits: torch.Tensor, y: torch.Tensor) -> dict:
    logits = logits.reshape(-1)
    probs = torch.sigmoid(logits).numpy()
    labels = y.numpy().astype(np.int64).reshape(-1)
    pred = (probs >= 0.5).astype(np.int64)
    return {
        "auroc": safe_metric(lambda: roc_auc_score(labels, probs)),
        "auprc": safe_metric(lambda: average_precision_score(labels, probs)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "confusion_matrix": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
    }


def evaluate_multiclass(logits: torch.Tensor, y: torch.Tensor) -> dict:
    scores = torch.softmax(logits, dim=-1).numpy()
    pred = scores.argmax(axis=1)
    labels = y.numpy().astype(np.int64).reshape(-1)
    num_classes = logits.shape[-1]
    return {
        "cohen_kappa": float(cohen_kappa_score(labels, pred)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, pred, labels=list(range(num_classes))).tolist(),
    }


def evaluate_regression(logits: torch.Tensor, y: torch.Tensor) -> dict:
    pred = logits.reshape(-1).numpy().astype(np.float64)
    target = y.numpy().astype(np.float64).reshape(-1)
    corrcoef = float(np.corrcoef(target, pred)[0, 1]) if len(target) > 1 else float("nan")
    if math.isnan(corrcoef):
        corrcoef = 0.0
    return {
        "r2": float(r2_score(target, pred)),
        "rmse": float(mean_squared_error(target, pred) ** 0.5),
        "corrcoef": corrcoef,
    }


def safe_metric(fn) -> float:
    try:
        return float(fn())
    except ValueError:
        return float("nan")
