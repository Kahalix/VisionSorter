"""Screen pairs for human review using the private inventory from ml.prepare."""

import argparse
import csv
import hashlib
import json
import os
import resource
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image

from ..experiments import experiment

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT = PROJECT.parent / "datasets/sultana-2022/raw/Original Image"
CONTROLS = {
    "FreshApple": [(66, 67), (85, 86), (37, 42), (56, 57), (67, 68),
                   *[(i, i + 1) for i in range(57, 66)]],
    "RottenPomegranate": [(125, 126)],
    "FreshBanana": [(21, 26)],
    "FreshOrange": [(i, i - 105) for i in range(163, 167)],
    "RottenStrawberry": [(126, 128)],
}


def features(root, row):
    path = root / row["path"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("Stale inventory. Regenerate with ml.prepare.")
        stream.seek(0)
        with Image.open(stream) as image:
            image.draft("L", (640, 640))
            image.thumbnail((640, 640))
            gray = np.asarray(image.convert("L"))
    points, descriptors = cv.SIFT_create(nfeatures=160, contrastThreshold=0.025).detectAndCompute(
        gray, None
    )
    xy = np.array([p.pt for p in points], np.float32)
    return xy, descriptors, np.array(gray.shape[::-1], np.float32)


def compare(first, second, *, inliers=None):
    a, left, size_a = first
    b, right, size_b = second
    if min(len(a), len(b)) < 4:
        return None
    matches = cv.BFMatcher(cv.NORM_L2).knnMatch(left, right, k=2)
    good = [m for m, n in matches if m.distance < 0.78 * n.distance]
    if len(good) < 4:
        return None
    # Multiple SIFT orientations at the same point must not inflate support.
    used_a, used_b, links = set(), set(), []
    for m in sorted(good, key=lambda match: match.distance):
        x, y = a[m.queryIdx], b[m.trainIdx]
        u, v = tuple(x), tuple(y)
        if u not in used_a and v not in used_b:
            used_a.add(u)
            used_b.add(v)
            links.append((x, y))
    if len(links) < 4:
        return None
    x, y = np.array(links).transpose(1, 0, 2).copy()
    model, mask = cv.estimateAffinePartial2D(
        x, y, method=cv.RANSAC, ransacReprojThreshold=4, maxIters=300
    )
    if model is None or mask.sum() < 4:
        return None
    keep = mask.ravel().astype(bool)
    if inliers is not None:
        inliers.extend(zip(x[keep] / size_a, y[keep] / size_b))
    # A local cluster may cover one fruit. Check both images for spread.
    areas = []
    for points in (x[keep] / size_a, y[keep] / size_b):
        areas.append(cv.contourArea(cv.convexHull(points)))
    return int(keep.sum()), len(links), round(min(areas), 5)


def context(rows):
    hashes = np.array([int(r["phash"]) for r in rows], dtype=np.uint64)
    nearest, mutual, timed = [], set(), set()
    sessions = defaultdict(list)
    for i, row in enumerate(rows):
        distances = np.bitwise_count(hashes ^ hashes[i])
        distances[i] = 65
        nearest.append(np.argsort(distances, kind="stable")[:10].tolist())
        if row["taken"]:
            sessions[row["label"], row["model"]].append((datetime.fromisoformat(row["taken"]), i))
    for i, neighbors in enumerate(nearest):
        j = neighbors[0]
        if nearest[j][0] == i:
            mutual.add(tuple(sorted((i, j))))
    for sequence in sessions.values():
        sequence.sort()
        for (start, i), (end, j) in zip(sequence, sequence[1:]):
            if (end - start).total_seconds() <= 10:
                timed.add(tuple(sorted((i, j))))
    return nearest, mutual, timed


def inventory(directory):
    with (directory / "photos.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = Path(row["path"])
        if path.is_absolute() or len(path.parts) != 2 or ".." in path.parts:
            raise ValueError("Invalid relative image path")
        row["label"] = path.parent.name
        row["fruit"] = row["label"].removeprefix("Fresh").removeprefix("Rotten")
    index = {r["path"]: i for i, r in enumerate(rows)}
    if len(index) != 3200:
        raise ValueError("Expected the complete Sultana v1 inventory")
    old = {}
    with (directory / "pairs.csv").open(newline="") as stream:
        for pair in csv.DictReader(stream):
            old[index[pair["first"]], index[pair["second"]]] = pair["kind"]
    controls = {}
    for label, numbers in CONTROLS.items():
        for a, b in numbers:
            key = tuple(sorted(index[f"{label}/{label} ({n}).jpg"] for n in (a, b)))
            controls[key] = f"{label} {a}/{b}"
    return rows, old, controls


def local_matches(root, rows, controls, pilot, directory):
    batches = defaultdict(list)
    for i, row in enumerate(rows):
        if not pilot or row["label"] == "FreshApple":
            batches[row["fruit"]].append(i)
    if pilot:
        batches["controls"] = sorted({i for pair in controls for i in pair
                                      if rows[i]["label"] != "FreshApple"})
    timings = Counter()
    scores = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for fruit, indices in sorted(batches.items()):
            # Keep completed fruit batches recoverable across interrupted runs.
            fingerprint = hashlib.sha256(Path(__file__).read_bytes() + cv.__version__.encode())
            for i in indices:
                fingerprint.update(str((i, rows[i]["path"], rows[i]["sha256"])).encode())
            checkpoint = directory / f"sift-{fingerprint.hexdigest()}.json"
            if not pilot and checkpoint.exists():
                for i in indices:
                    with (root / rows[i]["path"]).open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != rows[i]["sha256"]:
                            raise ValueError("Stale inventory. Regenerate with ml.prepare.")
                saved = json.loads(checkpoint.read_text())
                scores.update({(a, b): v for a, b, v in saved["scores"]})
                timings.update(saved["timings"])
                timings["reused_batches"] += 1
                continue
            before = timings.copy()
            start = perf_counter()
            cache = dict(zip(indices, pool.map(lambda i: features(root, rows[i]), indices)))
            timings["extraction_s"] += perf_counter() - start
            timings["images"] += len(indices)
            start = perf_counter()

            def batch(offset):
                i = indices[offset]
                result = {}
                for j in indices[offset + 1:]:
                    if fruit == "controls" and (i, j) not in controls:
                        continue
                    score = compare(cache[i], cache[j])
                    if score:
                        result[i, j] = score
                return result

            for result in pool.map(batch, range(len(indices))):
                scores.update(result)
            timings["matching_s"] += perf_counter() - start
            n = len(indices)
            timings["comparisons"] += (sum(i in cache for i, _ in controls)
                                       if fruit == "controls" else n * (n - 1) // 2)
            if not pilot:
                content = dict(timings=timings - before,
                               scores=[[a, b, v] for (a, b), v in scores.items() if a in cache])
                temp = checkpoint.with_suffix(".tmp")
                temp.write_text(json.dumps(content))
                temp.replace(checkpoint)
            del cache
            print(fruit, dict(timings), flush=True)
    return scores, timings


def analyze(directory, root, pilot, run):
    rows, old, controls = inventory(directory)
    nearest, mutual, timed = context(rows)
    scores, timings = local_matches(root, rows, controls, pilot, directory)
    labels = defaultdict(list)
    for pair, kind in old.items():
        labels[pair].append(kind)
    for pair in sorted(mutual):
        i, j = pair
        if rows[i]["fruit"] == rows[j]["fruit"]:
            labels[pair].append("mutual")
    for pair in sorted(timed):
        labels[pair].append("time")
    for (i, j), (count, total, area) in scores.items():
        supported = (i, j) in timed or i in nearest[j] or j in nearest[i]
        if count >= (4 if supported else 6) and count / total >= 0.35 and area >= 0.003:
            labels[i, j].append("SIFT")
    if pilot:
        labels = {p: v for p, v in labels.items() if p in controls or
                  all(rows[i]["label"] == "FreshApple" for i in p)}
    counts = Counter(tag for tags in labels.values() for tag in tags)
    report = dict(id=run["id"], pilot=pilot, timings=timings, candidates=len(labels),
                  new=len(labels.keys() - old.keys()), methods=counts, controls={})
    for (i, j), name in controls.items():
        distance = (int(rows[i]["phash"]) ^ int(rows[j]["phash"])).bit_count()
        report["controls"][name] = dict(distance=distance, methods=labels.get((i, j), []),
                                        sift=scores.get((i, j)))
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not pilot:
        payload = dict(
            photos=[[r["path"], r["taken"], r["phash"], r["sha256"]] for r in rows],
            nearest=nearest,
            candidates=[[i, j, tags] for (i, j), tags in sorted(labels.items())],
            scores=[[i, j, *values] for (i, j), values in sorted(scores.items())],
        )
        (directory / "similarity.json").write_text(json.dumps(payload))
    target = Path("results/eda") / f"{run['id']}.json"
    (PROJECT / target).write_text(json.dumps(report, indent=2) + "\n")
    run["artifacts"] = str(target)
    run["notes"] += f" / {len(labels)} candidates"
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = (args.data_dir or Path(os.getenv("DATASET_ROOT") or DEFAULT)).resolve()
    if args.review_dir.resolve().is_relative_to(root):
        parser.error("Keep review files outside the dataset.")
    cv.setNumThreads(1)
    with experiment(stage="similarity", strategy="SIFT160 640px ratio .78 RANSAC 4px",
                    device="CPU", notes="python -m ml.similarity --review-dir <inventory>"
                    + (" --pilot" if args.pilot else "")) as run:
        analyze(args.review_dir, root, args.pilot, run)


if __name__ == "__main__":
    main()
