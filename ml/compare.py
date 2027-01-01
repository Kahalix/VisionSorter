"""Reproduce the paired validation comparison from saved PyTorch checkpoints."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from .data.dataset import FruitDataset, PROJECT, SPLIT_ID
from .evaluate import load_checkpoint, predict, scores, write_csv
from .experiments import LOG, experiment
from .train import checkpoint_rank

VARIANTS = ("A", "B1", "B2", "C")
SEEDS = (42, 123, 2026)


def errors(classes, actual, predicted):
    labels = np.asarray(classes)
    fresh = np.char.startswith(labels, "Fresh")
    fruit = np.array([s.removeprefix("Fresh").removeprefix("Rotten") for s in classes])
    kind = fruit[actual] != fruit[predicted]
    state = fresh[actual] != fresh[predicted]
    return dict(errors=int((kind | state).sum()), fruit_errors=int(kind.sum()),
                state_errors=int(state.sum()), both=int((kind & state).sum()),
                rotten_as_fresh=int((state & fresh[predicted]).sum()),
                fresh_as_rotten=int((state & fresh[actual]).sum()))


def summarize(rows, output):
    paired = {(r["variant"], r["seed"]): r for r in rows}
    if len(rows) != len(paired) or set(paired) != set(product(VARIANTS, SEEDS)):
        raise ValueError("Expected one completed checkpoint per variant and seed")
    summary = []
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, variant in enumerate(VARIANTS):
        runs = [paired[variant, seed] for seed in SEEDS]
        f1 = [r["macro_f1"] for r in runs]
        acc = [r["accuracy"] for r in runs]
        middle = min(runs, key=lambda r: (abs(r["macro_f1"] - median(f1)), r["val_loss"], r["seed"]))
        summary.append(dict(variant=variant, mean_f1=mean(f1), sd_f1=stdev(f1),
                            mean_accuracy=mean(acc), sd_accuracy=stdev(acc),
                            mean_train_s=mean(r["train_s"] for r in runs),
                            mean_run_s=mean(r["run_s"] for r in runs), median_run=middle["id"]))
        ax.errorbar(i, mean(f1), yerr=stdev(f1), color="#263545", fmt="D", capsize=6,
                    label="Mean ± sample SD" if i == 0 else None)
    for offset, seed in zip((-0.15, -0.07, 0.15), SEEDS):
        ax.scatter(np.arange(4) + offset, [paired[v, seed]["macro_f1"] for v in VARIANTS],
                   label=f"Seed {seed}", s=46)
    ax.set(xticks=range(4), xticklabels=VARIANTS, ylabel="Validation macro-F1")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    write_csv(output / "strategies.csv", summary)
    differences = []
    for first, second in (("B1", "A"), ("B2", "B1"), ("C", "A")):
        for seed in SEEDS:
            a, b = paired[first, seed], paired[second, seed]
            differences.append(dict(contrast=f"{first} - {second}", seed=seed,
                                    macro_f1=a["macro_f1"] - b["macro_f1"],
                                    accuracy=a["accuracy"] - b["accuracy"]))
    write_csv(output / "paired.csv", differences)
    return min(summary, key=lambda r: (-r["mean_f1"], r["sd_f1"], r["mean_run_s"]))["median_run"]


def plot_confusion(output, run_id, classes, actual, predicted):
    state = np.array([int(name.startswith("Rotten")) for name in classes])
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), width_ratios=(2.3, 1), layout="constrained")
    for ax, labels, y, pred in [(axes[0], classes, actual, predicted),
                                (axes[1], ["Fresh", "Rotten"], state[actual], state[predicted])]:
        matrix = confusion_matrix(y, pred, labels=range(len(labels)))
        ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d",
            xticks_rotation=90 if len(labels) > 2 else 0)
    fig.suptitle(f"{run_id} · Validation · Top-1 before rejection")
    fig.savefig(output / "confusion.png", dpi=160)
    plt.close(fig)


def compare(args, run):
    output = PROJECT / "results/evaluation" / run["id"]
    output.mkdir(parents=True)
    run["artifacts"] = output.relative_to(PROJECT).as_posix()
    torch.set_num_threads(4)
    val = FruitDataset("validation", args.data_dir, cache_images=True)
    loader = DataLoader(val, batch_size=16, shuffle=False, num_workers=0)
    actual = np.array([label for _, label in val.samples])
    with LOG.open(newline="") as stream:
        records = {row["id"]: row for row in csv.DictReader(stream)}
    rows, mistakes, predictions = [], [], {}
    for run_id in args.ids:
        record = records[run_id]
        if (record["stage"], record["status"], record["split_id"]) != ("train", "COMPLETED", SPLIT_ID):
            raise ValueError(f"Invalid training run: {run_id}")
        folder = PROJECT / record["artifacts"]
        result = json.loads((folder / "summary.json").read_text())
        with (folder / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        best = max(history, key=checkpoint_rank)
        if (result["id"] != run_id or result["seed"] != int(record["seed"])
                or int(best["epoch"]) != result["best"]["epoch"] or len(history) != int(record["epochs"])):
            raise ValueError(f"Inconsistent training history: {run_id}")
        model, _ = load_checkpoint(run_id, val.classes)
        indices, probabilities = predict(model, loader)
        pred, confidence = indices[:, 0], probabilities[:, 0]
        predictions[run_id] = pred
        metrics = scores(actual, pred)
        for key, value in metrics.items():
            np.testing.assert_allclose(value, float(record["val_" + key]), rtol=0, atol=1e-10)
        info = dict(id=run_id, variant=result["variant"], seed=result["seed"])
        rows.append(dict(**info, **metrics, epoch=result["best"]["epoch"], epochs=result["epochs"],
                         val_loss=result["best"]["val_loss"], train_s=sum(float(h["train_seconds"]) for h in history),
                         run_s=float(record["duration_s"]),
                         trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), **errors(val.classes, actual, pred)))
        for i in np.flatnonzero(actual != pred):
            mistakes.append(dict(**info, relative_path=val.samples[i][0], actual=val.classes[actual[i]],
                                 predicted=val.classes[pred[i]], confidence=float(confidence[i])))
    chosen = summarize(rows, output)
    write_csv(output / "runs.csv", rows)
    if mistakes:
        write_csv(output / "errors.csv", mistakes)
    plot_confusion(output, chosen, val.classes, actual, predictions[chosen])
    run["notes"] = f"Validation only, 3 seeds per variant, median checkpoint {chosen}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("ids", nargs=12)
    args = parser.parse_args()
    with experiment(stage="validation", model="MobileNetV3 Small", device="CPU", split_id=SPLIT_ID,
                    strategy="Paired comparison of A, B1, B2 and C", batch_size=16,
                    notes="Validation only, 3 seeds per variant") as run:
        compare(args, run)
