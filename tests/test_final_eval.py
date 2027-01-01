import unittest

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset

from ml.evaluate import predict, top_two
from ml.final_eval import choose_cases, metrics


class FinalEvaluationTest(unittest.TestCase):
    def test_tied_logits_keep_argmax_and_full_softmax(self):
        logits = torch.zeros(2, 16)
        logits[1, [7, 11]] = 1
        indices, scores = top_two(logits)
        np.testing.assert_array_equal(indices, [[0, 1], [7, 11]])
        np.testing.assert_array_equal(scores[0], [1/16, 1/16])
        logits[0, 0] = torch.nan
        with self.assertRaises(FloatingPointError):
            top_two(logits)

    def test_prediction_leaves_batch_norm_and_weights_unchanged(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(16), torch.nn.Linear(16, 16))
        loader = DataLoader(TensorDataset(torch.randn(2, 16), torch.zeros(2)), batch_size=2)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        predict(model, loader)
        self.assertFalse(model.training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)

    def test_top_two_does_not_change_fruit_or_state(self):
        labels = ["FreshApple", "FreshGrape", "RottenApple", "RottenGrape"]
        result = metrics(labels, np.array([0, 1, 2]), np.array([1, 3, 2]), np.array([0, 2, 3]))
        self.assertEqual(result["accuracy"], 1/3)
        self.assertEqual(result["fruit_accuracy"], 2/3)
        self.assertEqual(result["state_accuracy"], 2/3)
        self.assertEqual(result["top2_accuracy"], 2/3)

    def test_errors_first_then_least_confident_correct(self):
        rows = [dict(relative_path=p, actual="A", top1=y, p1=c)
                for p, y, c in [("z", "A", .8), ("c", "B", .6), ("a", "B", .6),
                                ("b", "B", .9), ("d", "A", .4)]]
        self.assertEqual([r["relative_path"] for r in choose_cases(rows)], list("bacdz"))
