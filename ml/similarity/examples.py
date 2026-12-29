"""Reproduce the three SIFT inlier overlays from the frozen inventory."""

import argparse
import csv
import os
from pathlib import Path

from matplotlib.figure import Figure
from PIL import Image

from .sift import DEFAULT, PROJECT, compare, features

EXAMPLES = [
    ("RottenJujube", 121, 130, "Background stains"),
    ("RottenJujube", 127, 139, "Repeated paper texture"),
    ("RottenBanana", 151, 155, "Skin markings after rotation"),
]


def render(root):
    with (PROJECT / "data/split.csv").open(newline="") as stream:
        hashes = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream)}
    fig = Figure(figsize=(10, 11), facecolor="#f4f6f5")
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=.03, right=.97, top=.92, bottom=.07, wspace=.02, hspace=.24)
    fig.suptitle("Where do the SIFT matches fall?", fontsize=20, weight="bold")
    for row, (label, a, b, description) in zip(axes, EXAMPLES):
        paths = [f"{label}/{label} ({i}).jpg" for i in (a, b)]
        points = []
        n, total, _ = compare(*(features(root, dict(path=p, sha256=hashes[p])) for p in paths),
                              inliers=points)
        for side, (ax, path) in enumerate(zip(row, paths)):
            with Image.open(root / path) as image:
                image.thumbnail((750, 540))
                ax.imshow(image)
                x, y = zip(*(pair[side] for pair in points))
                ax.scatter([u * image.width for u in x], [v * image.height for v in y],
                           c=range(n), cmap="cool", s=32, edgecolors="black", linewidths=.7)
            ax.set_axis_off()
            ax.set_title(f"{label} {a}   ·   {n}/{total} inliers" if side == 0
                         else f"{label} {b}   ·   {description}", fontsize=11)
    fig.text(.5, .033, "Photos © Sultana, Jahan & Uddin (2022)  ·  CC BY 4.0  ·  doi:10.17632/bdd69gyhv8.1",
             ha="center", fontsize=9)
    fig.text(.5, .016, "Resized and annotated. Matching colors mark corresponding points in each row.",
             ha="center", fontsize=9)
    fig.savefig(PROJECT / "results/eda/inliers.jpg", dpi=150, pil_kwargs={"quality": 92})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    render(args.data_dir or Path(os.getenv("DATASET_ROOT") or DEFAULT))
