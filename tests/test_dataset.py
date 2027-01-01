"""Check the frozen labels and the image contract without reading real photos."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch.utils.data import DataLoader

from ml.data.dataset import FruitDataset, MANIFEST, PROJECT, SPLIT_ID


class DatasetTest(unittest.TestCase):
    def test_partitions_and_indices_match_baseline(self):
        baseline = json.loads((PROJECT / "results/baseline/EXP-023.json").read_text())
        self.assertEqual(SPLIT_ID, baseline["split_id"])
        with MANIFEST.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for split in ("train", "validation", "test"):
            dataset = FruitDataset(split)
            self.assertEqual(dataset.classes, baseline["class_order"])
            self.assertEqual([(path, dataset.classes[i]) for path, i in dataset.samples],
                             [(r["relative_path"], r["class_name"]) for r in rows if r["split"] == split])

    def test_augmentation_is_train_only(self):
        for split in ("validation", "test"):
            for variant in ("B1", "B2"):
                with self.assertRaises(ValueError):
                    FruitDataset(split, variant=variant)

    def test_jitter_preserves_gray_padding_after_rotation(self):
        dataset = FruitDataset("train", variant="B2")
        image = Image.new("RGB", (224, 112), "red")
        gray = torch.tensor([(128 / 255 - m) / s for m, s in
                             zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        for _ in range(4):
            x = dataset.transform(image)
            torch.testing.assert_close(x[:, 0, 0], gray)
            torch.testing.assert_close(x[:, -1, -1], gray)

    def test_cache_keeps_only_the_resized_photo(self):
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            cached = FruitDataset("train", directory, variant="B2", cache_images=True)
            plain = FruitDataset("train", directory, variant="B2")
            path = Path(directory) / cached.samples[0][0]
            path.parent.mkdir()
            Image.new("RGB", (480, 320), (70, 95, 120)).save(path)
            for seed in (42, 43):
                torch.manual_seed(seed)
                expected, _ = plain[0]
                torch.manual_seed(seed)
                actual, _ = cached[0]
                self.assertTrue(torch.equal(actual, expected))

    def test_validation_tensor_and_odd_padding(self):
        with TemporaryDirectory() as directory:
            dataset = FruitDataset("validation", directory)
            path = Path(directory) / dataset.samples[0][0]
            path.parent.mkdir()
            # EXIF rotates the synthetic frame to 314 x 448, then it scales to 157 x 224.
            image = Image.new("RGBA", (448, 314), (255, 0, 0, 255))
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, format="PNG", exif=exif)

            x, label = dataset[0]
            self.assertEqual(x.shape, (3, 224, 224))
            self.assertEqual(x.dtype, torch.float32)
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            expected = torch.full((3, 224, 224), 128 / 255)
            expected[:, :, 33:190] = torch.tensor([1., 0., 0.])[:, None, None]
            torch.testing.assert_close(x, (expected - mean[:, None, None]) / std[:, None, None])
            batch, labels = next(iter(DataLoader(dataset, batch_size=1, num_workers=0)))
            self.assertTrue(torch.equal(x, batch[0]))
            self.assertEqual(labels.tolist(), [label])
