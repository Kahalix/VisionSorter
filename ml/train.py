"""Train MobileNetV3 Small on the frozen fruit split."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .data.dataset import FruitDataset, INPUT, JITTER, MEAN, PROJECT, SIZE, SPLIT_ID, STD
from .evaluate import evaluate, scores
from .experiments import experiment

MAX_EPOCHS = 12
PATIENCE = 3
SEED = 42
LR = 0.001
FEATURE_LR = 0.0001
WEIGHT_DECAY = 0.0001
WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


def build_model(weights=WEIGHTS, *, fine_tune=False):
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 16)
    model.features.requires_grad_(False)
    if fine_tune:
        model.features[10:].requires_grad_(True)
    model.train()
    # eval freezes BN statistics, but gradients still reach trainable weights.
    model.features.eval()
    return model


def build_optimizer(model):
    groups = [dict(params=model.classifier.parameters(), lr=LR)]
    tail = [p for p in model.features.parameters() if p.requires_grad]
    if tail:
        groups.append(dict(params=tail, lr=FEATURE_LR))
    return torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY)


def train_step(model, optimizer, criterion, images, targets):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    if logits.shape != (len(targets), 16):
        raise ValueError(f"Unexpected output shape: {logits.shape}")
    loss = criterion(logits, targets)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    optimizer.step()
    return loss.item(), logits.detach().argmax(dim=1)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    model.features.eval()
    targets, predictions = [], []
    total = 0.0
    start = perf_counter()
    for images, labels in loader:
        loss, predicted = train_step(model, optimizer, criterion, images, labels)
        total += loss * len(labels)
        targets.extend(labels.tolist())
        predictions.extend(predicted.tolist())
    if len(targets) != len(loader.dataset):
        raise ValueError("Incomplete training epoch")
    return dict(loss=total / len(targets), **scores(targets, predictions),
                seconds=perf_counter() - start)


def checkpoint_rank(row):
    return float(row["val_macro_f1"]), -float(row["val_loss"]), -int(row["epoch"])


def plot_history(history, best_epoch, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, metric, title in zip(axes, ("loss", "accuracy", "macro_f1"),
                                 ("Cross-entropy", "Accuracy", "Macro-F1")):
        for split, label in (("train", "Train"), ("val", "Validation")):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], "o-", label=label)
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        ax.set(title=title, xlabel="Epoch", xticks=epochs)
    axes[0].legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def fit(args, run):
    output = PROJECT / "results/training" / run["id"]
    folder = PROJECT / "models" / run["id"]
    output.mkdir(parents=True)
    folder.mkdir(parents=True)
    run["artifacts"] = output.relative_to(PROJECT).as_posix()
    checkpoint = folder / "best.pth"
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = build_model(fine_tune=args.variant == "C")
    optimizer = build_optimizer(model)
    criterion = nn.CrossEntropyLoss()
    transform = "A" if args.variant == "C" else args.variant
    train = FruitDataset("train", args.data_dir, variant=transform, cache_images=True)
    val = FruitDataset("validation", args.data_dir, cache_images=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    history = []
    best = None
    with (output / "history.csv").open("x", newline="") as stream:
        for epoch in range(1, MAX_EPOCHS + 1):
            start = perf_counter()
            training = train_epoch(model, train_loader, optimizer, criterion)
            validation = evaluate(model, val_loader, criterion)
            row = {"epoch": epoch, **{f"train_{k}": v for k, v in training.items()},
                   **{f"val_{k}": v for k, v in validation.items()}}
            if best is None or checkpoint_rank(row) > checkpoint_rank(best):
                best = row
                temp = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temp)
                temp.replace(checkpoint)
            row["elapsed_s"] = perf_counter() - start
            if epoch == 1:
                writer = csv.DictWriter(stream, row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            history.append(row)
            print(run["id"], args.variant, epoch, validation, "best", best["epoch"], flush=True)
            if epoch >= 4 and epoch - best["epoch"] >= PATIENCE:
                break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    restored = evaluate(model, val_loader, criterion)
    for key in ("loss", "accuracy", "macro_f1"):
        if not math.isclose(restored[key], best["val_" + key], abs_tol=1e-7):
            raise ValueError(f"Checkpoint mismatch: {key}")
    run.update(epochs=len(history), val_accuracy=best["val_accuracy"], val_macro_f1=best["val_macro_f1"])
    plot_history(history, best["epoch"], output / "curves.png")
    metadata = dict(id=run["id"], variant=args.variant, split_id=SPLIT_ID, class_order=train.classes,
                    model=run["model"], weights=str(WEIGHTS), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    best_epoch=best["epoch"], input=INPUT,
                    size=SIZE, mean=MEAN, std=STD, seed=args.seed, preprocessing="A",
                    framework="PyTorch", precision="FP32", output="N x 16 logits in class_order")
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = dict(id=run["id"], variant=args.variant, best=best, epochs=len(history),
                   train_samples=len(train), validation_samples=len(val), seed=args.seed,
                   max_epochs=MAX_EPOCHS, patience=PATIENCE, optimizer="AdamW",
                   learning_rate=LR, weight_decay=WEIGHT_DECAY, threads=args.threads,
                   batch_size=args.batch_size, workers=0, cached_resized_rgb=True,
                   trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   group_lrs=[g["lr"] for g in optimizer.param_groups],
                   quarter_turns=transform in ("B1", "B2"), brightness_contrast=JITTER if args.variant == "B2" else 0,
                   torch=torch.__version__, torchvision=torchvision.__version__, sklearn=sklearn.__version__,
                   checkpoint=checkpoint.relative_to(PROJECT).as_posix(), sha256=metadata["sha256"],
                   source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (Path(__file__), PROJECT / "ml/evaluate.py", PROJECT / "ml/data/dataset.py")})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--batch-size", type=int, choices=(8, 16, 32), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 6), default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--variant", choices=("A", "B1", "B2", "C"), required=True)
    args = parser.parse_args()
    features = f"features[10:] at {FEATURE_LR}" if args.variant == "C" else "frozen features"
    with experiment(stage="train", model="MobileNetV3 Small", device="CPU", split_id=SPLIT_ID,
                    strategy=f"{args.variant}, {features}, AdamW", seed=args.seed,
                    batch_size=args.batch_size, learning_rate=LR,
                    notes=f"{args.threads} threads, 0 workers, max {MAX_EPOCHS} epochs, patience {PATIENCE}") as run:
        fit(args, run)


if __name__ == "__main__":
    main()
