"""Metrics shared by training, validation and final evaluation."""

import csv
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from .data.dataset import INPUT, MEAN, PROJECT, SIZE, SPLIT_ID, STD

REFERENCE = "EXP-037"


def scores(targets, predictions, labels=range(16)):
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels,
                                   average="macro", zero_division=0)),
    }


@torch.inference_mode()
def evaluate(model, loader, criterion):
    model.eval()
    start = perf_counter()
    targets, predictions = [], []
    total = 0.0
    for images, labels in loader:
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        total += loss.item() * len(labels)
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())
    if len(targets) != len(loader.dataset):
        raise ValueError("Incomplete evaluation")
    return dict(loss=total / len(targets), **scores(targets, predictions),
                seconds=perf_counter() - start)


def top_two(logits):
    if logits.ndim != 2 or logits.shape[1] != 16:
        raise ValueError("Expected 16 logits per image")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits")
    # Stable sorting preserves the lowest class index on ties, like argmax.
    indices = logits.argsort(dim=1, descending=True, stable=True)[:, :2]
    probabilities = logits.softmax(dim=1).gather(1, indices)
    return indices.numpy(), probabilities.numpy()


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint(run_id, classes, *, require_policy=False):
    from .train import build_model

    folder = PROJECT / "models" / run_id
    meta = json.loads((folder / "metadata.json").read_text())
    path = folder / "best.pth"
    if (meta["id"] != run_id or meta["split_id"] != SPLIT_ID or meta["class_order"] != classes
            or meta["input"] != INPUT or meta["size"] != SIZE
            or meta["mean"] != list(MEAN) or meta["std"] != list(STD)
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]):
        raise ValueError(f"Checkpoint mismatch: {path.name}")
    if require_policy and (meta["preprocessing"] != "A" or meta["precision"] != "FP32"
                           or meta["policy"] != "POL1" or not 0 <= meta["threshold"] <= 1
                           or meta["reject_if"] != "max_softmax < threshold"):
        raise ValueError("Invalid frozen policy")
    model = build_model(weights=None, fine_tune=meta["variant"] == "C")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval(), meta


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    logits = torch.cat([model(images) for images, _ in loader])
    if len(logits) != len(loader.dataset):
        raise ValueError("Incomplete predictions")
    return top_two(logits)


def rejection_metrics(actual, predicted, confidence, threshold):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    confidence = np.asarray(confidence, dtype=float)
    if not 0 <= threshold <= 1 or not np.all((0 <= confidence) & (confidence <= 1)):
        raise ValueError("Invalid threshold or Softmax score")
    correct = actual == predicted
    fresh = np.char.startswith(actual, "Fresh")
    as_fresh = np.char.startswith(predicted, "Fresh")
    total = len(actual)
    accepted = confidence >= threshold
    n = int(accepted.sum())
    right = int((accepted & correct).sum())
    state_right = int((accepted & (fresh == as_fresh)).sum())
    return accepted, dict(
        threshold=float(threshold), accepted=n, coverage=n / total,
        unknown=total - n, unknown_rate=(total - n) / total,
        accepted_correct=right, accepted_errors=n - right,
        rejected_correct=int((~accepted & correct).sum()),
        rejected_errors=int((~accepted & ~correct).sum()),
        accuracy_accepted=right / n if n else None, correct_share_all=right / total,
        state_accuracy_accepted=state_right / n if n else None,
        state_correct_share_all=state_right / total,
        fresh_fresh=int((fresh & accepted & as_fresh).sum()),
        fresh_rotten=int((fresh & accepted & ~as_fresh).sum()),
        fresh_unknown=int((fresh & ~accepted).sum()),
        rotten_rotten=int((~fresh & accepted & ~as_fresh).sum()),
        rotten_fresh=int((~fresh & accepted & as_fresh).sum()),
        rotten_unknown=int((~fresh & ~accepted).sum()))
