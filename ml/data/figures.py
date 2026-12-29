"""Generate compact summaries and contact sheets without source metadata."""

import json
from collections import Counter
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure
from PIL import Image, ImageOps

from .inspection import LIMIT, pair_counts

CREDIT = "Photos by N. Sultana, M. Jahan & M. S. Uddin (2022)  ·  doi:10.17632/bdd69gyhv8.1  ·  CC BY 4.0  ·  Resized and arranged"


def sheet(root, target, items, columns, title):
    rows = (len(items) + columns - 1) // columns
    fig = Figure(figsize=(12, 2.5 * rows + 1))
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (photo, caption) in zip(axes.flat, items):
        with Image.open(root / photo.path) as image:
            image.thumbnail((600, 500))
            ax.imshow(ImageOps.exif_transpose(image))
        ax.set_title(caption, fontsize=10)
    fig.suptitle(title, fontsize=16)
    fig.text(0.5, 0.02, CREDIT, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(target, dpi=170)
    fig.clear()


def dimensions(photos, target):
    fig = Figure(figsize=(11, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    axes[0].scatter([p.width for p in photos], [p.height for p in photos],
                    s=9, alpha=0.35, color="#126c73")
    axes[0].set(xlabel="Width (px)", ylabel="Height (px)", title="Stored dimensions")
    axes[1].hist([p.width / p.height for p in photos], bins=40, color="#126c73")
    axes[1].set(xlabel="Width / height", ylabel="Images", title="Aspect ratio")
    axes[1].axvline(1, color="#b84a28", linestyle="--", label="Square")
    axes[1].legend()
    fig.savefig(target, dpi=180)
    fig.clear()


def summary(photos, pairs):
    def stats(values):
        return dict(min=min(values), median=median(values), max=max(values))

    return dict(
        capture=capture_stats(photos), decoded=len(photos), classes=Counter(p.label for p in photos),
        fruits=Counter(p.fruit for p in photos), quality=Counter(p.quality for p in photos),
        suffix=Counter(p.path.suffix for p in photos),
        formats=Counter(p.format for p in photos), modes=Counter(p.mode for p in photos),
        resolutions=len({(p.width, p.height) for p in photos}),
        width=stats([p.width for p in photos]), height=stats([p.height for p in photos]),
        ratio=stats([p.width / p.height for p in photos]),
        bytes=stats([p.size for p in photos]), total_bytes=sum(p.size for p in photos),
        exif=sum(p.exif for p in photos), timestamps=sum(bool(p.taken) for p in photos),
        orientations=Counter(str(p.orientation) for p in photos),
        distinct_files=len({p.sha256 for p in photos}),
        distinct_pixels=len({p.pixels for p in photos}),
        distance_limit=LIMIT, pairs=pair_counts(pairs),
        distances=Counter(str(d) for d, kind, a, b in pairs if kind == "candidate"),
    )


def examples(pairs):
    seen = set()
    for distance, kind, a, b in pairs:
        if kind == "candidate" and a.quality != b.quality:
            key = "quality", a.fruit == b.fruit
        elif kind == "candidate" and a.label == b.label:
            key = kind, a.label
        else:
            key = kind
        if key in seen:
            continue
        seen.add(key)
        yield key, [(a, a.path.stem), (b, f"{b.path.stem}  ·  d = {distance}")]


def report(root, output, photos, pairs):
    output.mkdir(parents=True, exist_ok=True)
    data = summary(photos, pairs)
    print("Pair counts:", data["pairs"])
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    dimensions(photos, output / "dimensions.png")
    labels = sorted(data["classes"])
    samples = [(next(p for p in photos if p.label == label), label) for label in labels]
    sheet(root, output / "classes.jpg", samples, 4, "Original images by class")
    series(root, output, photos)
    if pairs:
        choices = dict(examples(pairs))
        priority = ["file", ("quality", True), ("quality", False), "exif_only"]
        keys = [key for key in priority if key in choices]
        keys.extend(key for key in choices if key not in priority)
        items = [item for key in keys[:8] for item in choices[key]]
        sheet(root, output / "pairs.jpg", items, 4, "Pairs for review   /   pHash Hamming distance")


def capture_stats(photos):
    times = sorted((p.label, p.model, p.taken) for p in photos if p.taken)
    gaps = [(t2 - t1).total_seconds()
            for (l1, m1, t1), (l2, m2, t2) in zip(times, times[1:])
            if (l1, m1) == (l2, m2)]
    ids = [p.image_id for p in photos if p.image_id]
    expected = {Path(label) / f"{label} ({i}).jpg"
                for label in {p.label for p in photos} for i in range(1, 201)}
    return dict(
        expected_names=len(expected.intersection(p.path for p in photos)),
        models=Counter(p.model or "missing" for p in photos),
        image_ids=len(ids), distinct_image_ids=len(set(ids)),
        dates=Counter(str(t.date()) for _, _, t in times),
        adjacent_timestamps=len(gaps),
        within_five_seconds=sum(gap <= 5 for gap in gaps),
        same_second=gaps.count(0),
    )


def series(root, output, photos):
    # Curated examples of matching EXIF IDs, including a counterexample.
    selected = [
        ("FreshOrange", (163, 164, 165, 166)),
        ("FreshOrange", (58, 59, 60, 61)),
        ("RottenStrawberry", (126, 128)),
        ("FreshApple", (37, 42)),
    ]
    by_name = {p.path.stem: p for p in photos}
    items = []
    for label, numbers in selected:
        for number in numbers:
            name = f"{label} ({number})"
            photo = by_name.get(name)
            if not photo or not photo.taken:
                return
            items.append((photo, f"{name}  ·  {photo.taken:%H:%M:%S}"))
    sheet(root, output / "series.jpg", items, 4, "Repeated EXIF image IDs   /   local times as stored")
