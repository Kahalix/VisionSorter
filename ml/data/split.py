"""Build indivisible groups and stratify them without image processing dependencies."""

from itertools import groupby
from pathlib import PurePosixPath
from random import Random


def representatives(paths, hashes):
    """Keep the lowest numbered photo per file digest within a class."""
    keep = {}
    result = {}
    for i in sorted(range(len(paths)), key=lambda i: int(PurePosixPath(paths[i]).stem.rsplit("(", 1)[1][:-1])):
        j = keep.setdefault(hashes[i], i)
        if paths[i].split("/")[0] != paths[j].split("/")[0]:
            raise ValueError("Identical files across classes")
        result[i] = j
    return result


def merge(groups, a, b):
    combined = groups[a] | groups[b]
    for i in combined:
        groups[i] = combined


def confirmed(reps, decisions):
    """Map each retained image to its group, preserving references from excluded copies."""
    groups = {i: {i} for i in reps.values()}
    for (a, b), status in decisions.items():
        if status == "SAME_GROUP":
            merge(groups, reps[a], reps[b])
    for (a, b), status in decisions.items():
        if status == "DIFFERENT" and reps[b] in groups[reps[a]]:
            raise ValueError(f"Rejected link inside confirmed group: {a}, {b}")
    return groups


def allocate(groups, labels, seed=42):
    """Assign large groups first, sampling in proportion to remaining class quotas."""
    rng = Random(seed)
    units = [members for i, members in groups.items() if i == min(members)]
    units.sort(key=lambda g: (labels[min(g)], min(g)))
    result = {}
    for label, grouped in groupby(units, key=lambda g: labels[min(g)]):
        batch = list(grouped)
        n = sum(map(len, batch))
        target = round(n * 0.15)
        remaining = {"train": n - 2 * target, "validation": target, "test": target}
        rng.shuffle(batch)
        for group in sorted(batch, key=len, reverse=True):
            if any(labels[i] != label for i in group):
                raise ValueError("Mixed-class group requires joint stratification")
            options = [k for k, room in remaining.items() if room >= len(group)]
            if options:
                split = rng.choices(options, weights=[remaining[k] for k in options])[0]
            else:
                split = max(remaining, key=remaining.get)
            remaining[split] -= len(group)
            result.update(dict.fromkeys(group, split))
    return result


def verify(root, data):
    """Reconstruct both CSV tables from the originals and approved pair links."""
    import csv
    import hashlib

    paths = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    if len(paths) != 3200:
        raise ValueError(f"Expected 3200 original files, found {len(paths)}")
    hashes = []
    for path in paths:
        with (root / path).open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())

    labels = [PurePosixPath(path).parent.name for path in paths]
    index = {path: i for i, path in enumerate(paths)}
    reps = representatives(paths, hashes)
    if len(set(reps.values())) != 3193 or len(set(labels)) != 16:
        raise ValueError("Unexpected number of representatives or classes")
    with (data / "group_links.csv").open(newline="") as stream:
        links = {(index[r["path_a"]], index[r["path_b"]]): "SAME_GROUP"
                 for r in csv.DictReader(stream)}
    groups = confirmed(reps, links)
    split = allocate(groups, labels, seed=42)
    expected = [(paths[i], labels[i], hashes[min(groups[i])], split[i], hashes[i])
                for i in sorted(split)]
    excluded = [(paths[i], paths[j], "identical_file", hashes[i])
                for i, j in reps.items() if i != j]
    for name, header, rows in [
        ("split.csv", "relative_path,class_name,group_id,split,sha256", expected),
        ("exclusions.csv", "relative_path,representative_path,reason,sha256", excluded),
    ]:
        with (data / name).open(newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != header.split(",") or list(map(tuple, reader)) != rows:
                raise ValueError(f"Reconstruction differs from {name}")


if __name__ == "__main__":
    import argparse
    import os
    from pathlib import Path

    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Verify the frozen split without modifying it.")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    default = project.parent / "datasets/sultana-2022/raw/Original Image"
    verify(args.data_dir or Path(os.getenv("DATASET_ROOT") or default), project / "data")
    print("Verified 3,193 assignments and 7 exclusions.")
