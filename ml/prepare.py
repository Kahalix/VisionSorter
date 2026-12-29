"""Inspect Sultana v1 originals and generate reproducible EDA figures."""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .experiments import experiment
from .data.inspection import LIMIT, inspect, screen
from .data.figures import report

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT = PROJECT.parent / "datasets/sultana-2022/raw/Original Image"
OUTPUT = PROJECT / "results/eda"


def scan(root, paths):
    def read(path):
        try:
            return inspect(root, path)
        except (OSError, ValueError, SyntaxError) as error:
            print(f"Unreadable: {path.relative_to(root)} ({type(error).__name__})")
            return None

    photos = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, photo in enumerate(pool.map(read, paths), 1):
            if photo:
                photos.append(photo)
            if index % 400 == 0:
                print(f"Checked {index}/{len(paths)}", flush=True)
    return photos


def review_tables(directory, photos, pairs):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "photos.csv").open("w") as stream:
        writer = csv.DictWriter(stream, asdict(photos[0]).keys())
        writer.writeheader()
        writer.writerows(map(asdict, photos))
    with (directory / "pairs.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["distance", "kind", "first", "second"])
        for distance, kind, a, b in pairs:
            writer.writerow([distance, kind, a.path, b.path])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Original Image directory")
    parser.add_argument("--review-dir", type=Path, help="Optional private CSV output")
    args = parser.parse_args()
    root = (args.data_dir or Path(os.getenv("DATASET_ROOT") or DEFAULT)).resolve()
    if not root.is_dir():
        parser.error("Originals not found. Set --data-dir or DATASET_ROOT.")
    if OUTPUT.resolve().is_relative_to(root) or (
        args.review_dir and args.review_dir.resolve().is_relative_to(root)
    ):
        parser.error("Keep review files outside the dataset.")
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    fruits = "Apple Banana Grape Guava Jujube Orange Pomegranate Strawberry".split()
    classes = {quality + fruit for quality in ("Fresh", "Rotten") for fruit in fruits}
    if {p.parent.name for p in paths} != classes or any(p.parent.parent != root for p in paths):
        parser.error("Expected files in all 16 original class folders.")

    with experiment(
        stage="eda",
        strategy=f"SHA-256 + RGB + pHash64 <= {LIMIT} + EXIF ID",
        device="CPU",
        notes="python -m ml.prepare / Sultana v1 originals",
    ) as run:
        photos = scan(root, paths)
        run["notes"] += f" / decoded {len(photos)} of {len(paths)}"
        if len(photos) != len(paths):
            raise ValueError("Decode failures. Check the reported files before review.")
        pairs = screen(photos)
        if args.review_dir:
            review_tables(args.review_dir, photos, pairs)

        report(root, OUTPUT, photos, pairs)
        run["artifacts"] = "results/eda/"
    print(f"{run['id']} completed in {run['duration_s']} s")


if __name__ == "__main__":
    main()
