"""Inspect and freeze photos before scoring them with the fixed FP32 model."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from vision.policy import decide

from .data.dataset import PROJECT, SPLIT_ID, build_transform, class_order, read_photo, read_split
from .evaluate import REFERENCE, load_checkpoint, top_two, write_csv
from .experiments import experiment

GROUPS = ("known", "ood")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_photos(root):
    split = read_split()
    seen = {r["sha256"] for r in split}
    classes = class_order(split)
    fruit_by_class = {name: name.removeprefix("Fresh").removeprefix("Rotten").lower() for name in classes}
    fruits = fruit_by_class.values()
    shots, labels, photos = set(), {}, []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Use original files so the session can be copied to the Pi")
        if path.is_dir() or path.name.startswith(".") or path == root / "manifest.json":
            continue
        rel = path.relative_to(root)
        match = re.fullmatch(r"([a-z][a-z_-]*)_([0-9]{2})_([0-9]{2})", path.stem)
        if len(rel.parts) != 3 or not match or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Unexpected photo path: {rel}")
        group, folder, _ = rel.parts
        item, number, shot = match.groups()
        specimen = f"{item}_{number}"
        species = re.sub(r"^(fresh|aged|rotten)_", "", item)
        if group == "ood" and folder == item and species not in fruits:
            truth = "OOD:" + item
        elif group == "known" and folder == item and item in fruits:
            truth = "known:" + item
        elif group == "known" and fruit_by_class.get(folder) == item:
            truth = folder
        else:
            raise ValueError(f"Invalid reference folder: {rel}")
        if labels.setdefault(specimen, truth) != truth or (specimen, shot) in shots:
            raise ValueError(f"Conflicting specimen or duplicate view: {rel}")
        shots.add((specimen, shot))
        checksum = digest(path)
        if checksum in seen:
            raise ValueError(f"Duplicate photo: {rel}")
        seen.add(checksum)
        read_photo(path)  # Force full decoding and EXIF correction before freezing.
        photos.append(dict(group=group, relative_path=rel.as_posix(), specimen_id=specimen,
                           view=shot, true_class=truth, sha256=checksum))
    if not photos:
        raise ValueError("No photos found")
    return photos


def freeze(root, photos, source):
    if not source.strip() or {r["group"] for r in photos} != set(GROUPS):
        raise ValueError("Provide session provenance and both known and OOD photos")
    path = root / "manifest.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(source=source, photos=photos), stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return digest(path)


def frozen_photos(root, expected_sha):
    path = root / "manifest.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("Changed photo manifest")
    photos = json.loads(data)["photos"]
    if {r["group"].removeprefix("phone_") for r in photos} != set(GROUPS):
        raise ValueError("Expected known and OOD photos")
    for photo in photos:
        if digest(root / photo["relative_path"]) != photo["sha256"]:
            raise ValueError(f"Photo differs from manifest: {photo['relative_path']}")
    return photos


@torch.inference_mode()
def predict_photo(root, photo, model, transform, meta):
    try:
        image = read_photo(root / photo["relative_path"])
        logits = model(transform(image).unsqueeze(0))
        indices, probs = top_two(logits)
    except (OSError, FloatingPointError) as error:
        return dict(photo, top1_class="", confidence="", top2_class="", p2="", decision="",
                    target_bin="", outcome="FAULT", notes=type(error).__name__)
    first, second = [meta["class_order"][i] for i in indices[0]]
    score = float(probs[0, 0])
    route = decide(first, score, meta)
    return dict(photo, top1_class=first, confidence=score, top2_class=second, p2=float(probs[0, 1]),
                decision=route["decision"], target_bin=route["target_bin"], outcome="PREDICTED", notes="")


def summarize(rows):
    results = {}
    if len({(r["group"], r["relative_path"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate observations")
    groups = defaultdict(list)
    for row in rows:
        group = row["group"]
        if (group not in (*GROUPS, "phone_known", "phone_ood", "public_known")
                or row["outcome"] not in {"FAULT", "PREDICTED"}):
            raise ValueError("Invalid group or file outcome")
        if group.endswith("ood") != row["true_class"].startswith("OOD:"):
            raise ValueError("Reference label and group disagree")
        if row["outcome"] == "PREDICTED" and (row["decision"], row["target_bin"]) not in {
                ("OK", "A"), ("UNKNOWN", "B"), ("BAD", "C")}:
            raise ValueError("Inconsistent sorting decision")
        groups[group].append(row)
    for group, samples in groups.items():
        valid = [r for r in samples if r["outcome"] == "PREDICTED"]
        counts = Counter(r["target_bin"] for r in valid)
        n = len(valid)
        stats = dict(photos=len(samples), specimens_or_groups=len({r["specimen_id"] for r in samples}),
                     valid=n, faults=len(samples) - n, accepted=n - counts["B"], rejected=counts["B"],
                     bins={b: counts[b] for b in "ABC"},
                     bin_percent={b: 100 * counts[b] / n if n else None for b in "ABC"})
        stats["URR_percent" if group.endswith("ood") else "FRR_percent"] = stats["bin_percent"]["B"]
        if group.endswith("known"):
            labelled = [r for r in valid if r["true_class"].startswith(("Fresh", "Rotten"))]
            correct = sum(r["true_class"] == r["top1_class"] for r in labelled)
            stats.update(labelled=len(labelled), correct=correct,
                         top1_percent=100 * correct / len(labelled) if labelled else None)
        results[group] = stats
    return results


def run_pc(args, run):
    photos = frozen_photos(args.data_dir, args.sha256)
    torch.set_num_threads(4)
    classes = class_order(read_split())
    model, meta = load_checkpoint(REFERENCE, classes, require_policy=True)
    transform = build_transform()
    rows = []
    for i, photo in enumerate(photos, 1):
        photo.pop("sha256")
        row = predict_photo(args.data_dir, photo, model, transform, meta)
        row.update(session_id=run["id"], attempt=i, subset="PC", model_id=meta["id"] + "-FP32",
                   threshold=meta["threshold"], actual_bin="")
        rows.append(row)
    output = PROJECT / "results/evaluation" / run["id"]
    output.mkdir(parents=True)
    run["artifacts"] = output.relative_to(PROJECT).as_posix()
    write_csv(output / "ood.csv", rows)
    stats = summarize(rows)
    summary = dict(id=run["id"], manifest_sha256=args.sha256,
                   model_id=meta["id"], threshold=meta["threshold"], groups=stats)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(stats, indent=2))
    if any(not group["valid"] for group in stats.values()):
        raise RuntimeError("No valid predictions in a group")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT.parent / "datasets" / "ood")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("inspect")
    actions.add_parser("report").add_argument("csv", type=Path)
    actions.add_parser("freeze").add_argument("--source", required=True)
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "report":
        with args.csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len({(r["subset"], r["session_id"], r["model_id"], r["threshold"]) for r in rows}) != 1:
            parser.error("Provide one session, device, model and threshold at a time")
        print(json.dumps(summarize(rows), indent=2))
    elif args.action == "run":
        with experiment(stage="ood", model="MobileNetV3 Small", device="CPU", split_id=SPLIT_ID,
                        strategy=f"{REFERENCE} FP32 on frozen known and OOD photos", batch_size=1) as run:
            run_pc(args, run)
    else:
        photos = inspect_photos(args.data_dir)
        for group in GROUPS:
            items = [r for r in photos if r["group"] == group]
            print(group, len(items), "photos,", len({r["specimen_id"] for r in items}), "specimens")
            print(Counter(r["true_class"] for r in items))
        if args.action == "freeze":
            print("Manifest SHA-256", freeze(args.data_dir, photos, args.source))
