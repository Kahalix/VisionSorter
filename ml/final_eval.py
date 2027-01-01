"""Evaluate the preselected FP32 checkpoints and the recorded majority baseline."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from vision.policy import decide

from .data.dataset import FruitDataset, PROJECT, SPLIT_ID
from .evaluate import REFERENCE, load_checkpoint, predict, rejection_metrics, scores, write_csv
from .experiments import experiment

MODELS = {"A": ("EXP-032", 5), "C": (REFERENCE, 7)}
STATES = ["Fresh", "Rotten"]


def check_inputs(dataset, baseline):
    rows = dataset.rows
    if (len(rows) != 479 or len({r["relative_path"] for r in rows}) != 479
            or baseline["split_id"] != SPLIT_ID or baseline["class_order"] != dataset.classes):
        raise ValueError("Invalid split or class order")
    for row in rows:
        path = row["relative_path"]
        if hashlib.sha256((dataset.root / path).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image mismatch: {path}")


def metrics(classes, actual, pred, second=None):
    fruit = np.array([s.removeprefix("Fresh").removeprefix("Rotten") for s in classes])
    state = np.array([int(s.startswith("Rotten")) for s in classes])
    correct = int((actual == pred).sum())
    result = dict(samples=len(actual), correct=correct, errors=len(actual)-correct,
                  **scores(actual, pred), top2_accuracy=None)
    if second is not None:
        result["top2_accuracy"] = float(((actual == pred) | (actual == second)).mean())
    for name, mapping, labels in [("fruit", fruit, np.unique(fruit)), ("state", state, range(2))]:
        for key, value in scores(mapping[actual], mapping[pred], labels).items():
            result[f"{name}_{key}"] = value
    return result


def choose_cases(rows):
    def rank(row):
        correct = row["actual"] == row["top1"]
        score = row["p1"]
        return correct, score if correct else -score, row["relative_path"]

    return sorted(rows, key=rank)[:10]


def plot_cases(folder, root, rows):
    folder.mkdir(parents=True)
    cases = choose_cases(rows)
    write_csv(folder / "cases.csv", cases)
    for page in range(2):
        fig, axes = plt.subplots(5, 2, figsize=(11, 13), width_ratios=(1, 2), layout="constrained")
        fig.set_layout_engine("constrained", rect=(0, .03, 1, .97))
        fig.suptitle(f"MobileNetV3 Small C   /   Test review   /   {page+1} of 2", fontsize=18)
        for i, (photo, info) in enumerate(axes):
            index = 5 * page + i
            r = cases[index]
            path = Path(r["relative_path"])
            with Image.open(root / path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                rgb.thumbnail((650, 650))
                photo.imshow(rgb)
            photo.axis("off")
            info.axis("off")
            ok = r["actual"] == r["top1"]
            info.text(0, .86, f"{index+1:02}   {path.name}    ·    {'Correct' if ok else 'Error'}",
                      fontsize=13, weight="bold", color="#006957" if ok else "#a43c20")
            info.text(0, .45, f"Reference    {r['actual']}\n"
                      f"Top 1           {r['top1']}   {r['p1']:.4%}\n"
                      f"Top 2           {r['top2']}   {r['p2']:.4%}\n"
                      f"Decision        {r['decision']}   /   bin {r['target_bin']}",
                      fontsize=12, linespacing=1.6, va="center")
        fig.text(.5, .001, "Sultana, Jahan & Uddin (2022), v1 · CC BY 4.0 · resized and annotated",
                 ha="center", fontsize=9)
        fig.savefig(folder / f"cases-{page+1}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_matrices(output, classes, matrices, policy):
    fig, axes = plt.subplots(1, 2, figsize=(19, 9), layout="constrained")
    for ax, variant in zip(axes, MODELS):
        ConfusionMatrixDisplay(np.array(matrices[variant]), display_labels=classes).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=90)
        ax.set_title(f"Test · {variant} · {MODELS[variant][0]} · before rejection", pad=12)
    fig.savefig(output / "confusion.png", dpi=160)
    plt.close(fig)

    matrix = np.array([[policy[f"{s}_{d}"] for d in ("fresh", "rotten", "unknown")]
                       for s in ("fresh", "rotten")])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, data, names, title in [
            (axes[0], matrices["state"], STATES, "C · Test state before rejection"),
            (axes[1], matrix, ["Fresh (A)", "Rotten (C)", "UNKNOWN (B)"], "C · Test decisions after confidence thresholding")]:
        ax.imshow(data, cmap="Blues", vmin=0, vmax=np.max(matrices["state"]))
        ax.set(xticks=range(len(names)), xticklabels=names, yticks=[0, 1], yticklabels=STATES,
               xlabel="Prediction" if ax == axes[0] else "Decision", ylabel="True state", title=title)
        for (i, j), count in np.ndenumerate(data):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=15,
                    color="white" if count > .6*np.max(matrices["state"]) else "black")
    fig.savefig(output / "decisions.png", dpi=170)
    plt.close(fig)


def evaluate_split(split, data_dir, run):
    output = PROJECT / "results/evaluation" / run["id"]
    output.mkdir(parents=True)
    run["artifacts"] = output.relative_to(PROJECT).as_posix()
    torch.set_num_threads(4)
    baseline = json.loads((PROJECT / "results/baseline/EXP-023.json").read_text())
    dataset = FruitDataset(split, data_dir, variant="A", cache_images=True)
    check_inputs(dataset, baseline)
    meta = {}
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    classes = np.array(dataset.classes)
    actual = np.array([label for _, label in dataset.samples])
    baseline_pred = np.full_like(actual, dataset.classes.index(baseline["prediction"]))
    base = metrics(classes, actual, baseline_pred)
    for key, value in baseline[split].items():
        np.testing.assert_allclose(base[key], value, atol=1e-12, rtol=0)
    table = [dict(split=split, model="baseline", id=baseline["id"], **base)]
    matrices = {}
    predictions = []
    for variant, (run_id, epoch) in MODELS.items():
        model, info = load_checkpoint(run_id, dataset.classes, require_policy=variant == "C")
        training = json.loads((PROJECT / "results/training" / run_id / "summary.json").read_text())
        if (info["variant"] != variant or info["best_epoch"] != epoch
                or training["seed"] != 42 or training["sha256"] != info["sha256"]):
            raise ValueError(f"Unexpected checkpoint: {run_id}")
        meta[variant] = info
        indices, probabilities = predict(model, loader)
        first, second = indices.T
        result = metrics(classes, actual, first, second)
        table.append(dict(split=split, model=variant, id=run_id, **result))
        matrices[variant] = confusion_matrix(actual, first, labels=range(16)).tolist()
        if split == "validation":
            for key in ("accuracy", "macro_f1"):
                np.testing.assert_allclose(result[key], training["best"]["val_" + key], atol=1e-12, rtol=0)
        rows = [dict(id=run_id, relative_path=path, actual=classes[y], top1=classes[first[i]],
                     p1=float(probabilities[i, 0]), top2=classes[second[i]], p2=float(probabilities[i, 1]),
                     decision="", target_bin="")
                for i, (path, y) in enumerate(dataset.samples)]
        if variant == "C":
            _, policy = rejection_metrics(classes[actual], classes[first],
                                          probabilities[:, 0], meta["C"]["threshold"])
            for row in rows:
                route = decide(row["top1"], row["p1"], meta["C"])
                row["decision"], row["target_bin"] = route["decision"], route["target_bin"]
            cases = rows
            state = np.array([int(s.startswith("Rotten")) for s in classes])
            matrices["state"] = confusion_matrix(state[actual], state[first], labels=[0, 1]).tolist()
            report = precision_recall_fscore_support(actual, first, labels=range(16), average=None, zero_division=0)
            write_csv(output / "classes.csv", [
                dict(label=label, precision=p, recall=r, f1=f, support=n)
                for label, (p, r, f, n) in zip(classes, zip(*report), strict=True)])
        predictions.extend(rows)
    expected = {(rid, path) for rid, _ in MODELS.values() for path, _ in dataset.samples}
    if len(predictions) != len(expected) or {(r["id"], r["relative_path"]) for r in predictions} != expected:
        raise ValueError("Incomplete or duplicated predictions")
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "metrics.csv", table)
    summary = dict(id=run["id"], split=split, split_id=SPLIT_ID, samples=len(dataset),
                   valid=len(dataset), faults=0, policy_C=policy, matrices=matrices,
                   models=meta, baseline=baseline["id"], torch=torch.__version__,
                   torchvision=torchvision.__version__, sklearn=sklearn.__version__,
                   threads=torch.get_num_threads(), batch_size=16, workers=0)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if split == "test":
        plot_matrices(output, classes, matrices, policy)
        plot_cases(PROJECT / "results/error_analysis" / run["id"], dataset.root, cases)
    print(table, policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    with experiment(stage=args.split, model="MobileNetV3 Small", device="CPU", split_id=SPLIT_ID,
                    strategy=f"Baseline EXP-023, A EXP-032 and C {REFERENCE}", seed=42, batch_size=16,
                    notes="FP32 top-2 and fruit/state metrics, frozen confidence threshold only for C") as run:
        evaluate_split(args.split, args.data_dir, run)
