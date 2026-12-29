"""Regression cases for overlapping duplicate signals."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ml.data.inspection import inspect, pair_counts, screen


class InspectionTest(unittest.TestCase):
    def test_equal_hash_does_not_imply_equal_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "FreshOrange" / "sample.jpg"
            path.parent.mkdir()
            image = Image.new("RGB", (32, 32), "orange")
            image.save(path)
            a = inspect(root, path)
            image.save(path, comment=b"same pixels")
            b = inspect(root, path)
            self.assertEqual(pair_counts(screen([a, b])), {"pixels": 1})
            self.assertEqual(pair_counts(screen([a, a])), {"file": 1})

            c = replace(b, pixels="other", path=Path("RottenOrange/other.jpg"))
            counts = pair_counts(screen([a, c]))
            self.assertEqual(counts["candidate_same_fruit_cross_quality"], 1)
            self.assertNotIn("pixels", counts)
            self.assertEqual(screen([a, replace(c, phash=a.phash ^ 255)]), [])


class GeometryTest(unittest.TestCase):
    def test_scaled_crop_and_repeated_orientations(self):
        import numpy as np
        from ml.similarity.sift import compare

        points = np.array([[10, 20], [90, 25], [35, 40], [80, 90], [40, 90], [10, 20]],
                          dtype=np.float32)
        descriptors = np.eye(len(points), 128, dtype=np.float32)
        size = np.array([120, 120], dtype=np.float32)
        result = compare((points, descriptors, size),
                         (points * 0.8 + 5, descriptors, size))
        self.assertEqual(result[:2], (5, 5))
        self.assertGreater(result[2], 0.1)


class SplitTest(unittest.TestCase):
    def test_group_integrity_after_deduplication(self):
        from ml.data.split import allocate, confirmed, representatives

        paths = [f"A/A ({n}).jpg" for n in [10, 2, 3, 4, 5, 6, 7, 8, 9]]
        hashes = "aabcdefgh"
        reps = representatives(paths, hashes)
        self.assertEqual(reps[0], 1)
        links = {(0, 2): "SAME_GROUP", (2, 3): "SAME_GROUP"}
        groups = confirmed(reps, links)
        self.assertEqual(groups[1], {1, 2, 3})
        with self.assertRaises(ValueError):
            confirmed(reps, {**links, (1, 3): "DIFFERENT"})
        labels = ["A"] * len(paths)
        split = allocate(groups, labels)
        self.assertEqual(split, allocate(dict(reversed(list(groups.items()))), labels))
        self.assertEqual(set(split.values()), {"train", "validation", "test"})
        self.assertEqual(len({split[reps[i]] for i in range(4)}), 1)
        self.assertEqual(len(split), len({hashes[i] for i in split}))


class BaselineTest(unittest.TestCase):
    def test_tie_and_unpredicted_classes(self):
        from collections import Counter
        from ml.baseline import evaluate, majority

        train = Counter({"B": 4, "A": 4, "C": 1})
        prediction = majority(train)
        self.assertEqual(prediction, "A")
        scores = evaluate(Counter(A=2, B=3, C=1), prediction, sorted(train))
        self.assertAlmostEqual(scores["accuracy"], 2 / 6)
        self.assertAlmostEqual(scores["macro_f1"], (4 / 8) / 3)
