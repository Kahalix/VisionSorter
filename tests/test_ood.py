import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from ml.ood import freeze, frozen_photos, inspect_photos, predict_photo, summarize
from vision.policy import decide


class PhoneTest(unittest.TestCase):
    def test_inventory_rejects_duplicate_and_changed_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "known/apple/apple_01_01.png"
            b = root / "ood/ball/ball_01_01.png"
            for path in (a, b):
                path.parent.mkdir(parents=True)
                Image.new("RGB", (4, 3)).save(path)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                inspect_photos(root)
            Image.new("RGB", (4, 3), "white").save(b)
            rows = inspect_photos(root)
            self.assertEqual({r["group"] for r in rows}, {"known", "ood"})
            sha = freeze(root, rows, "Synthetic unit test")
            self.assertEqual(frozen_photos(root, sha), rows)
            with self.assertRaises(FileExistsError):
                freeze(root, rows, "Synthetic unit test")
            Image.new("RGB", (4, 3), "red").save(a)
            with self.assertRaisesRegex(ValueError, "differ"):
                frozen_photos(root, sha)

    def test_known_species_cannot_be_ood_with_a_quality_prefix(self):
        for item in ("fresh_apple", "aged_banana", "rotten_orange"):
            with self.subTest(item=item), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "ood" / item
                folder.mkdir(parents=True)
                Image.new("RGB", (4, 3)).save(folder / f"{item}_01_01.png")
                with self.assertRaisesRegex(ValueError, "reference folder"):
                    inspect_photos(Path(tmp))

    def test_groups_and_fault_denominators(self):
        def row(group, name, label, score):
            route = decide("FreshApple", score, {"threshold": .8, "class_order": ["FreshApple"]})
            return dict(group=group, specimen_id="01", relative_path=name, true_class=label,
                        top1_class="FreshApple", outcome="PREDICTED", decision=route["decision"], target_bin=route["target_bin"])

        rows = [row("public_known", "a", "FreshApple", .7),
                row("phone_known", "b", "known:apple", .8),
                row("phone_ood", "c", "OOD:ball", .6),
                row("phone_ood", "d", "OOD:ball", .9)]
        fault = dict(group="phone_ood", specimen_id="02", relative_path="e", true_class="OOD:ball")
        with TemporaryDirectory() as tmp:
            rows.append(predict_photo(Path(tmp), fault, None, None, {}))
        self.assertEqual(rows[-1]["target_bin"], "")
        rows[-1]["target_bin"] = "B"  # A stale bin must never turn a file fault into a rejection.
        result = summarize(rows)
        self.assertEqual(result["public_known"]["FRR_percent"], 100)
        self.assertEqual(result["phone_known"]["FRR_percent"], 0)
        self.assertIsNone(result["phone_known"]["top1_percent"])
        ood = result["phone_ood"]
        self.assertEqual((ood["specimens_or_groups"], ood["valid"], ood["faults"]), (2, 2, 1))
        self.assertEqual(ood["URR_percent"], 50)
        self.assertEqual(set(summarize(rows[-1:])), {"phone_ood"})
        self.assertIsNone(summarize(rows[-1:])["phone_ood"]["URR_percent"])
        current = summarize([row("known", "a", "known:banana", .8), row("ood", "b", "OOD:egg", .7)])
        self.assertEqual(current["known"]["labelled"], 0)
        self.assertEqual(current["known"]["FRR_percent"], 0)
        self.assertEqual(current["ood"]["URR_percent"], 100)

    def test_unknown_preserves_top_two_and_nonfinite_is_fault(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (5, 5)).save(root / "frame.png")
            meta = dict(class_order=["FreshApple", "FreshBanana"], threshold=.8)
            def predict(value):
                return predict_photo(root, dict(relative_path="frame.png"),
                                     lambda x: torch.full((1, 16), value),
                                     lambda image: torch.zeros(3, 224, 224), meta)
            low = predict(0.0)
            self.assertEqual((low["decision"], low["top2_class"]), ("UNKNOWN", "FreshBanana"))
            with self.assertRaises(ValueError):
                predict_photo(root, dict(relative_path="frame.png"), lambda x: torch.zeros(1, 15),
                              lambda image: torch.zeros(3, 224, 224), meta)
            bad = predict(float("nan"))
            self.assertEqual((bad["outcome"], bad["target_bin"]), ("FAULT", ""))
