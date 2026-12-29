"""Evaluate the training majority class on the frozen 16-class split."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .experiments import experiment

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "data/split.csv"


def majority(train):
    # Class indices follow lexicographic folder order.
    return min(train, key=lambda label: (-train[label], label))


def evaluate(counts, prediction, labels):
    total = sum(counts.values())
    hits = counts[prediction]
    # Only the predicted class can have nonzero F1. Other classes score zero.
    f1 = 2 * hits / (total + hits) if total else 0.0
    return {"samples": total, "correct": hits, "accuracy": hits / total if total else 0.0,
            "macro_f1": f1 / len(labels)}


def main():
    split_id = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    with experiment(stage="baseline", model="majority", device="CPU", split_id=split_id,
                    strategy="Train mode, lowest class index on ties",
                    notes="python -m ml.baseline / 16 labels / zero division scores zero") as run:
        counts = {part: Counter() for part in ("train", "validation", "test")}
        with MANIFEST.open(newline="") as stream:
            for row in csv.DictReader(stream):
                counts[row["split"]][row["class_name"]] += 1
        train = counts["train"]
        labels = sorted(train)
        prediction = majority(train)
        if len(labels) != 16 or any(sorted(c) != labels for c in counts.values()):
            raise ValueError("Expected the same 16 classes in each partition")

        result = dict(id=run["id"], split_id=split_id, prediction=prediction,
                      class_order=labels, train_counts=dict(sorted(train.items())))
        for part, prefix in [("validation", "val"), ("test", "test")]:
            scores = evaluate(counts[part], prediction, labels)
            result[part] = scores
            for metric in ("accuracy", "macro_f1"):
                run[f"{prefix}_{metric}"] = scores[metric]
            print(part, prediction, scores)

        output = PROJECT / "results/baseline" / (run["id"] + ".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        run["artifacts"] = output.relative_to(PROJECT).as_posix()


if __name__ == "__main__":
    main()
