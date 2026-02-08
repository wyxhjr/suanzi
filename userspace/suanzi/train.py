"""Tiny trainer for the closed-loop demo.

We keep training simple and safe:
- Only update the final linear layer (W2, b2)
- Keep the first layer fixed
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class SampleBatch:
    x: np.ndarray  # (N, 4) float
    y: np.ndarray  # (N,) 0/1


def load_csv_samples(path: str | Path) -> SampleBatch:
    path = Path(path)
    xs = []
    ys = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append([float(row["f0"]), float(row["f1"]), float(row["f2"]), float(row["f3"])])
            ys.append(int(row["label"]))
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int32)
    return SampleBatch(x=x, y=y)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def eval_accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    pred = (logits.reshape(-1) > 0.0).astype(np.int32)
    return float((pred == labels.reshape(-1)).mean()) if labels.size else 0.0


def forward_hidden(x: np.ndarray, w1: np.ndarray, b1: np.ndarray) -> np.ndarray:
    # x: (N,4), w1: (8,4), b1: (8,)
    h = x @ w1.T + b1
    return np.maximum(h, 0.0)


def forward_logits(h: np.ndarray, w2: np.ndarray, b2: float) -> np.ndarray:
    # h: (N,8), w2: (8,)
    return h @ w2.reshape(-1, 1) + float(b2)


def train_w2_b2(batch: SampleBatch,
                w1: np.ndarray,
                b1: np.ndarray,
                w2: np.ndarray,
                b2: float,
                lr: float = 0.05,
                steps: int = 50) -> Tuple[np.ndarray, float, float, float]:
    """Returns (new_w2, new_b2, acc_before, acc_after)."""

    h = forward_hidden(batch.x, w1, b1)
    logits = forward_logits(h, w2, b2)
    acc_before = eval_accuracy(logits, batch.y)

    w2_new = w2.astype(np.float32).copy()
    b2_new = float(b2)
    y = batch.y.astype(np.float32).reshape(-1, 1)

    for _ in range(int(steps)):
        logits = forward_logits(h, w2_new, b2_new)
        p = sigmoid(logits)
        # dL/dlogits for logistic loss
        grad = (p - y) / max(1, y.shape[0])
        grad_w2 = (h * grad).sum(axis=0)
        grad_b2 = float(grad.sum())
        w2_new -= float(lr) * grad_w2
        b2_new -= float(lr) * grad_b2

    acc_after = eval_accuracy(forward_logits(h, w2_new, b2_new), batch.y)
    return w2_new, b2_new, acc_before, acc_after


def fit_w2_b2_least_squares(batch: SampleBatch,
                            w1: np.ndarray,
                            b1: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Closed-form linear regression on hidden features.

    Returns (w2, b2, accuracy).
    """

    h = forward_hidden(batch.x, w1, b1)
    if h.size == 0:
        return np.zeros((h.shape[1],), dtype=np.float32), 0.0, 0.0

    y = (batch.y.astype(np.float32) * 2.0 - 1.0).reshape(-1, 1)
    A = np.concatenate([h, np.ones((h.shape[0], 1), dtype=np.float32)], axis=1)
    coeff, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    w2 = coeff[:-1].reshape(-1)
    b2 = float(coeff[-1][0])
    acc = eval_accuracy(forward_logits(h, w2, b2), batch.y)
    return w2.astype(np.float32), b2, acc


def accuracy_from_csv(path: str | Path, column: str = "o0") -> tuple[float, int]:
    path = Path(path)
    correct = 0
    total = 0
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = int(row["label"])
            raw = row.get(column, "")
            if raw is None or raw == "" or raw.upper() == "NA":
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            pred = 1 if val > 0.0 else 0
            if pred == label:
                correct += 1
            total += 1
    if total == 0:
        return 0.0, 0
    return correct / total, total


def shadow_metrics_from_csv(path: str | Path) -> tuple[float, float, float, int]:
    """Return (acc_old, acc_new, risk, n).

    risk = P(old_correct && new_wrong).
    Only rows with valid o1 are included.
    """

    path = Path(path)
    old_correct = 0
    new_correct = 0
    risk_count = 0
    total = 0

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_old = row.get("o0", "")
            raw_new = row.get("o1", "")
            if raw_new is None or raw_new == "" or raw_new.upper() == "NA":
                continue
            try:
                o0 = float(raw_old)
                o1 = float(raw_new)
            except ValueError:
                continue
            label = int(row["label"])
            old_pred = 1 if o0 > 0.0 else 0
            new_pred = 1 if o1 > 0.0 else 0
            if old_pred == label:
                old_correct += 1
            if new_pred == label:
                new_correct += 1
            if old_pred == label and new_pred != label:
                risk_count += 1
            total += 1

    if total == 0:
        return 0.0, 0.0, 0.0, 0
    acc_old = old_correct / total
    acc_new = new_correct / total
    risk = risk_count / total
    return acc_old, acc_new, risk, total
