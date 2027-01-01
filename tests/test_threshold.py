import unittest

import numpy as np

from ml.threshold import select, sweep


class ThresholdTest(unittest.TestCase):
    def test_equal_scores_are_accepted_and_ties_stay_together(self):
        actual = np.array(["FreshApple", "RottenApple", "RottenApple", "FreshApple"])
        pred = np.array(["FreshApple", "FreshApple", "RottenApple", "RottenApple"])
        rows = sweep(actual, pred, [np.nextafter(.8, 0), .8, .8, np.nextafter(.8, 1)])
        row = next(r for r in rows if r["threshold"] == .8)
        self.assertEqual([row[k] for k in ("fresh_fresh", "fresh_rotten", "fresh_unknown",
                                          "rotten_rotten", "rotten_fresh", "rotten_unknown")],
                         [0, 1, 1, 1, 1, 0])
        self.assertEqual(row["accuracy_accepted"], 1 / 3)
        self.assertEqual(rows[-1]["accepted"], 0)
        self.assertIsNone(rows[-1]["accuracy_accepted"])
        with self.assertRaises(ValueError):
            sweep(actual, pred, [0, .8, .8, np.nan])

    def test_selection_respects_coverage_and_prefers_fewer_rejections(self):
        actual = np.array(["FreshApple"] * 10)
        pred = actual.copy()
        pred[:2] = "FreshBanana"
        rows = sweep(actual, pred, [.4, .5] + [.9] * 8)
        self.assertEqual(select(rows)["threshold"], .5)
        self.assertEqual(select(rows)["state_accuracy_accepted"], 1)
        self.assertEqual(select(sweep(actual, actual, [.4] + [.9] * 9))["threshold"], 0)
