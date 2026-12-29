"""Frozen DINOv2 retrieval on CPU. Keep weights and feature files private."""

import argparse
import hashlib
import json
import os
import resource
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import BitImageProcessor, Dinov2Model

from .experiments import experiment
from .similarity.sift import CONTROLS, DEFAULT, PROJECT

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
WEIGHTS = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
BATCH = 4
THREADS = 4


def controls(photos):
    index = {Path(p[0]).stem: i for i, p in enumerate(photos)}
    pairs = {}

    def add(label, i, j, kind, other=None):
        a, b = index[f"{label} ({i})"], index[f"{other or label} ({j})"]
        pairs[tuple(sorted((a, b)))] = kind

    for label, numbers in CONTROLS.items():
        for i, j in numbers:
            add(label, i, j, "positive")
    for i, j in [(37, 42), (56, 57), (67, 68)]:
        add("FreshApple", i, j, "negative")
    for start in [57, 76]:
        for i in range(start, start + 9):
            add("FreshApple", i, i + 1, "series")
    add("FreshOrange", 196, 23, "positive")
    add("FreshStrawberry", 1, 48, "positive")
    add("RottenBanana", 134, 75, "positive")
    add("FreshJujube", 18, 41, "negative", "RottenPomegranate")
    add("FreshBanana", 6, 105, "negative", "RottenBanana")
    for i, j in [(107, 48), (14, 103), (3, 98), (33, 91)]:
        add("FreshJujube", i, j, "negative", "RottenJujube")
    return pairs


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path.name}")


def preprocess(path, processor, variant):
    with Image.open(path) as image:
        if variant == "crop":
            return processor(images=image, return_tensors="pt").pixel_values[0]
        # Fit inside the input square. Pad with the rounded ImageNet RGB mean.
        image.draft("RGB", (224, 224))
        image.thumbnail((224, 224), Image.Resampling.BICUBIC)
        padded = ImageOps.pad(image.convert("RGB"), (224, 224), color=(124, 116, 104))
        return processor(images=padded, do_resize=False, do_center_crop=False,
                         return_tensors="pt").pixel_values[0]


@torch.inference_mode()
def extract(model, processor, photos, root, cache, variant):
    start = perf_counter()
    reused = 0
    vectors = []
    for offset in range(0, len(photos), BATCH):
        batch = photos[offset:offset + BATCH]
        pending = {}
        for path, _, _, digest in batch:
            target = cache / f"{variant}-{digest}.npy"
            if target.exists():
                reused += 1
            elif target not in pending:
                pending[target] = preprocess(root / path, processor, variant)
        if pending:
            values = model(pixel_values=torch.stack(list(pending.values()))).last_hidden_state[:, 0]
            values = torch.nn.functional.normalize(values, dim=1).numpy()
            for target, vector in zip(pending, values):
                with target.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream, vector)
                target.with_suffix(".tmp").replace(target)
        for _, _, _, digest in batch:
            vectors.append(np.load(cache / f"{variant}-{digest}.npy", allow_pickle=False))
        if (offset + BATCH) % 200 == 0:
            print(variant, len(vectors), round(perf_counter() - start, 2), flush=True)
    matrix = np.stack(vectors)
    if matrix.shape != (len(photos), 768) or not np.allclose(np.linalg.norm(matrix, axis=1), 1):
        raise ValueError("Invalid cached embeddings")
    elapsed = perf_counter() - start
    start = perf_counter()
    cosine = (torch.from_numpy(matrix) @ torch.from_numpy(matrix).T).numpy()
    np.fill_diagonal(cosine, -np.inf)
    return cosine, dict(extract_s=elapsed, cached=reused, cosine_s=perf_counter() - start)


def evaluate(photos, pairs, indices, cosine):
    pos = {i: k for k, i in enumerate(indices)}
    order = np.argsort(-cosine, axis=1, kind="stable")[:, :10]
    result = []
    for (i, j), kind in pairs.items():
        a, b = pos[i], pos[j]
        ranks = [1 + int((cosine[x] > cosine[x, y]).sum()) for x, y in ((a, b), (b, a))]
        result.append(dict(pair=[Path(photos[x][0]).stem for x in (i, j)], kind=kind,
                           cosine=round(float(cosine[a, b]), 6), ranks=ranks,
                           top10=bool(b in order[a] or a in order[b])))
    return result


def run(args, log):
    torch.set_num_threads(THREADS)
    directory = args.review_dir.resolve()
    root = (args.data_dir or Path(os.getenv("DATASET_ROOT") or DEFAULT)).resolve()
    if directory.is_relative_to(root) or directory.is_relative_to(PROJECT):
        raise ValueError("Store the private review directory outside the dataset and project")
    data = json.loads((directory / "similarity.json").read_text())
    photos = data["photos"]
    pairs = controls(photos)
    indices = list(range(len(photos)))
    if args.pilot:
        sample = set(chain.from_iterable(pairs))
        sample.update(i for i, p in enumerate(photos) if p[0].endswith((" (12).jpg", " (99).jpg")))
        indices = sorted(sample)
    selected = [photos[i] for i in indices]
    for path, _, _, digest in selected:
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError("Invalid inventory path")
        check(root / path, digest)
    weights = directory / "dinov2-base"
    check(weights / "model.safetensors", WEIGHTS)
    start = perf_counter()
    processor = BitImageProcessor.from_pretrained(weights, local_files_only=True)
    model = Dinov2Model.from_pretrained(weights, local_files_only=True, use_safetensors=True).eval()
    report = dict(id=log["id"], images=len(indices), revision=REVISION, sha256=WEIGHTS,
                  batch=BATCH, threads=THREADS, load_s=perf_counter() - start)
    cache = directory / ("cls-" + REVISION + "-v1")
    cache.mkdir(exist_ok=True)
    for variant in (["crop", "full"] if args.pilot else ["full"]):
        cosine, stats = extract(model, processor, selected, root, cache, variant)
        stats["controls"] = evaluate(photos, pairs, indices, cosine)
        report[variant] = stats
        print(variant, stats["extract_s"], flush=True)
    if not args.pilot:
        from .similarity.retrieval import rank
        report["retrieval"] = rank(data, cosine, pairs, directory)
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    target = Path("results/eda") / f"{log['id']}.json"
    with (PROJECT / target).open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    log["artifacts"] = str(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with experiment(stage="retrieval", model="facebook/dinov2-base", device="CPU",
                    batch_size=BATCH, strategy="CLS L2 cosine 224",
                    notes="python -m ml.embeddings --review-dir <inventory>"
                    + (" --pilot" if args.pilot else "")) as log:
        run(args, log)


if __name__ == "__main__":
    main()
