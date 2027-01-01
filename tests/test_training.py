"""Regression checks for validation and frozen training."""

import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluate import evaluate, scores
from ml.compare import errors
from ml.train import build_model, build_optimizer, checkpoint_rank, train_epoch


class TrainingTest(unittest.TestCase):
    def test_combined_mistake_counts_once_in_total(self):
        labels = ["FreshApple", "FreshGrape", "RottenApple", "RottenGrape"]
        counts = errors(labels, [0, 0, 2, 3], [1, 2, 1, 3])
        self.assertEqual(counts, dict(errors=3, fruit_errors=2, state_errors=2,
                                      both=1, rotten_as_fresh=1, fresh_as_rotten=1))

    def test_fine_tuning_keeps_batch_norm_statistics_after_validation(self):
        model = build_model(weights=None, fine_tune=True)
        optimizer = build_optimizer(model)
        rates = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
        for i, block in enumerate(model.features):
            for p in block.parameters():
                self.assertEqual(p.requires_grad, i >= 10)
                self.assertEqual(rates.get(id(p)), 0.0001 if i >= 10 else None)
        for p in model.classifier.parameters():
            self.assertEqual(rates[id(p)], 0.001)
        loader = DataLoader(TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([2, 3])), batch_size=2)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        evaluate(model, loader, nn.CrossEntropyLoss())
        self.assertFalse(model.training)
        for k, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], value), k)
        train_epoch(model, loader, optimizer, nn.CrossEntropyLoss())
        for k, value in model.named_buffers():
            self.assertTrue(torch.equal(before[k], value), k)
        self.assertTrue(any(p.grad is not None for p in model.features[10:].parameters()))

    def test_all_classes_count_even_when_missing(self):
        result = scores([0, 0, 1], [0, 0, 0])
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 0.8 / 16)

    def test_rank_uses_only_validation_and_prefers_earlier_ties(self):
        rows = [dict(epoch=i, val_macro_f1=f, val_loss=loss)
                for i, (f, loss) in enumerate([(0.6, 0.1), (0.7, 0.6), (0.7, 0.5), (0.7, 0.5)], 1)]
        self.assertEqual(max(rows, key=checkpoint_rank)["epoch"], 3)

    def test_training_after_eval_keeps_all_feature_state_frozen(self):
        model = build_model(weights=None)
        before = {k: v.clone() for k, v in model.features.state_dict().items()}
        data = TensorDataset(torch.randn(3, 3, 32, 32), torch.tensor([1, 2, 3]))
        loader = DataLoader(data, batch_size=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.classifier.parameters())
        evaluate(model, loader, criterion)
        train_epoch(model, loader, optimizer, criterion)
        self.assertTrue(model.classifier.training)
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))
        for name, value in model.features.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)
