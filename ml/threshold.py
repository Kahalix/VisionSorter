"""Measure validation coverage and selective accuracy for the selected checkpoint."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dataset import FruitDataset, PROJECT, SPLIT_ID
from .evaluate import REFERENCE, load_checkpoint, predict, rejection_metrics, scores, write_csv
from .experiments import LOG, experiment


def sweep(actual, predicted, confidence):
    # Compare unrounded scores. Equal scores always enter or leave together.
    confidence = np.asarray(confidence, dtype=float)
    return [rejection_metrics(actual, predicted, confidence, t)[1]
            for t in np.unique(np.r_[0., confidence, 1.])]


def select(rows):
    eligible = (r for r in rows if r["coverage"] >= 0.90)
    return max(eligible, key=lambda r: (r["accuracy_accepted"], r["accepted"], -r["threshold"]))


def plot(output, rows, best, confidence, correct):
    fig, (dist, trade) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for mask, label in [(correct, "Correct"), (~correct, "Incorrect")]:
        if mask.any():
            dist.ecdf(confidence[mask], label=f"{label} (n={mask.sum()})", linewidth=2)
    dist.axvline(best["threshold"], ls="--", color="black", label="Candidate")
    dist.set(xlabel="Maximum Softmax score", ylabel="Fraction at or below score",
             title="Validation score distribution")
    dist.legend()
    for key, label in [("accuracy_accepted", "16 classes"), ("state_accuracy_accepted", "Fresh / Rotten")]:
        trade.plot([100*r["coverage"] for r in rows], [100*r[key] if r[key] is not None else np.nan
                                                       for r in rows], label=label, linewidth=1.6)
    trade.scatter(100*best["coverage"], 100*best["accuracy_accepted"], color="black",
                  zorder=5, label=f'Candidate τ = {best["threshold"]:.6f}')
    trade.axvline(90, ls="--", color="gray")
    trade.set(xlim=(89.5, 100.5), xlabel="Coverage (%)", ylabel="Accuracy among accepted (%)",
              title="Operating region · minimum 90% coverage")
    trade.legend()
    for ax in (dist, trade):
        ax.grid(alpha=0.2)
    fig.savefig(output / "confidence.png", dpi=160)
    plt.close(fig)


def analyze(data_dir, checkpoint, run):
    output = PROJECT / "results/evaluation" / run["id"]
    output.mkdir(parents=True)
    run["artifacts"] = output.relative_to(PROJECT).as_posix()
    torch.set_num_threads(4)
    val = FruitDataset("validation", data_dir)
    with LOG.open(newline="") as stream:
        record = next(r for r in csv.DictReader(stream) if r["id"] == checkpoint)
    if (record["stage"], record["status"], record["split_id"]) != ("train", "COMPLETED", SPLIT_ID):
        raise ValueError("Invalid training record")
    loader = DataLoader(val, batch_size=16, shuffle=False, num_workers=0)
    model, _ = load_checkpoint(checkpoint, val.classes)
    indices, probabilities = predict(model, loader)
    pred, confidence = indices[:, 0], probabilities[:, 0]
    actual = np.array([label for _, label in val.samples])
    for key, value in scores(actual, pred).items():
        np.testing.assert_allclose(value, float(record["val_" + key]), rtol=0, atol=1e-10)
    labels = np.asarray(val.classes)
    rows = sweep(labels[actual], labels[pred], confidence)
    best = select(rows)
    write_csv(output / "thresholds.csv", rows)
    write_csv(output / "predictions.csv", [
        dict(relative_path=path, actual=labels[y], predicted=labels[p], confidence=float(c))
        for (path, y), p, c in zip(val.samples, pred, confidence, strict=True)])
    plot(output, rows, best, confidence, actual == pred)
    run["notes"] = f'{checkpoint}, validation only, candidate {best["threshold"]}, {best["accepted"]}/{len(val)} accepted'
    print(best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", default=REFERENCE, help="Completed training run ID")
    args = parser.parse_args()
    with experiment(stage="validation", model="MobileNetV3 Small", device="CPU", split_id=SPLIT_ID,
                    strategy="Maximize accepted top-1 accuracy at >=90% coverage", batch_size=16,
                    notes=f"{args.checkpoint}, validation only") as run:
        analyze(args.data_dir, args.checkpoint, run)
