"""Load individual fruit photos from the frozen split."""

import csv
import hashlib
import os
from functools import cache, partial
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "data/split.csv"
DEFAULT = PROJECT.parent / "datasets/sultana-2022/raw/Original Image"
SPLIT_ID = "ed6892e7d4104b0c940d1356469f11d7c35cdad5cdc04c3b63a1eb4533b27a48"
INPUT = "EXIF, RGB, bilinear fit, centered gray 128, NCHW float32 / 255"
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
JITTER = 0.05


def pad(image):
    dx, dy = SIZE - image.width, SIZE - image.height
    # ImageOps.pad rounds half offsets up in some cases. Keep odd pixels on the right or bottom.
    left, top = dx // 2, dy // 2
    return ImageOps.expand(image, (left, top, dx - left, dy - top), fill=(128, 128, 128))


def read_photo(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.contain(rgb, (SIZE, SIZE), Image.Resampling.BILINEAR)


def read_split():
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != SPLIT_ID:
        raise ValueError("The manifest differs from the frozen split")
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def class_order(rows):
    return sorted({row["class_name"] for row in rows if row["split"] == "train"})


def build_transform(variant="A"):
    if variant not in ("A", "B1", "B2"):
        raise ValueError(f"Unknown transform variant: {variant}")
    steps = []
    if variant == "B2":
        # Adjust the photo alone so synthetic margins stay gray.
        steps.append(v2.ColorJitter(brightness=JITTER, contrast=JITTER))
    steps.extend([pad, v2.ToImage()])
    if variant in ("B1", "B2"):
        steps.append(v2.RandomChoice([partial(torch.rot90, k=k, dims=(-2, -1)) for k in range(4)]))
    steps.extend([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
    return v2.Compose(steps)


class FruitDataset(Dataset):
    def __init__(self, split, data_dir=None, *, variant="A", cache_images=False):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {split}")
        if variant != "A" and split != "train":
            raise ValueError("Augmentation is only available for training")

        self.root = Path(data_dir or os.getenv("DATASET_ROOT") or DEFAULT)
        rows = read_split()
        self.classes = class_order(rows)
        indices = {name: i for i, name in enumerate(self.classes)}
        self.rows = [row for row in rows if row["split"] == split]
        self.samples = [(row["relative_path"], indices[row["class_name"]]) for row in self.rows]

        # Cache only the deterministic, resized RGB frame for this dataset's lifetime.
        self.read = cache(read_photo) if cache_images else read_photo
        self.transform = build_transform(variant)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        return self.transform(self.read(self.root / path)), target
