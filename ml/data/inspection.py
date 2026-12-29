"""Read original images and screen pairs without inferring specimen IDs."""

import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

# First eight frequencies of the orthonormal 32-point DCT-II.
DCT = np.cos(np.pi / 32 * np.outer(np.arange(8), np.arange(32) + 0.5)) / 4
DCT[0] /= np.sqrt(2)
LIMIT = 6


@dataclass
class Photo:
    path: Path
    size: int
    sha256: str
    width: int
    height: int
    format: str
    mode: str
    pixels: str
    phash: int
    exif: bool
    model: str
    taken: datetime | None
    image_id: str
    orientation: int | None

    @property
    def label(self):
        return self.path.parent.name

    @property
    def quality(self):
        return "Fresh" if self.label.startswith("Fresh") else "Rotten"

    @property
    def fruit(self):
        return self.label.removeprefix(self.quality)


def perceptual_hash(image):
    small = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = DCT @ np.asarray(small) @ DCT.T
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes())


def inspect(root, path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with Image.open(path) as image:
        image.load()
        exif = image.getexif()
        details = exif.get_ifd(ExifTags.IFD.Exif)
        try:
            taken = datetime.strptime(details.get(ExifTags.Base.DateTimeOriginal, ""), "%Y:%m:%d %H:%M:%S")
        except (ValueError, TypeError):
            taken = None
        pixel_hash = hashlib.sha256(f"{image.size}:RGB".encode())
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        for y in range(0, image.height, 256):
            strip = rgb.crop((0, y, image.width, min(y + 256, image.height)))
            pixel_hash.update(strip.tobytes())
        if exif.get(ExifTags.Base.Orientation) in range(2, 9):
            rgb = ImageOps.exif_transpose(rgb)
        return Photo(
            path.relative_to(root), path.stat().st_size, digest, *image.size,
            image.format, image.mode, pixel_hash.hexdigest(), perceptual_hash(rgb),
            bool(exif), str(exif.get(ExifTags.Base.Model, "")).strip(), taken,
            str(details.get(ExifTags.Base.ImageUniqueID, "")).strip(), exif.get(ExifTags.Base.Orientation),
        )


def screen(photos):
    pairs = []
    for a, b in combinations(photos, 2):
        distance = (a.phash ^ b.phash).bit_count()
        if a.sha256 == b.sha256:
            kind = "file"
        elif a.pixels == b.pixels:
            kind = "pixels"
        elif distance <= LIMIT:
            kind = "candidate"
        elif a.image_id and a.image_id == b.image_id:
            kind = "exif_only"
        else:
            continue
        pairs.append((distance, kind, a, b))
    return sorted(pairs, key=lambda pair: pair[0])


def pair_counts(pairs):
    counts = Counter()
    for distance, kind, a, b in pairs:
        counts[kind] += 1
        if a.image_id and a.image_id == b.image_id:
            counts[f"{kind}_shared_id"] += 1
        if a.label != b.label:
            counts[f"{kind}_cross_class"] += 1
        if a.quality != b.quality:
            counts[f"{kind}_cross_quality"] += 1
            if a.fruit == b.fruit:
                counts[f"{kind}_same_fruit_cross_quality"] += 1
    return dict(counts)
