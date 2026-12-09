import unittest

import numpy as np
import pandas as pd

from src.models.trainer import Trainer


class ThresholdTests(unittest.TestCase):
    def test_exact_half_is_positive(self):
        threshold = Trainer._find_optimal_threshold(
            None, pd.Series([0, 1]), np.array([0.49, 0.50])
        )
        self.assertEqual(threshold, 0.50)

    def test_invalid_validation_labels(self):
        x = pd.DataFrame({"orders": [1, 2]})
        with self.assertRaisesRegex(ValueError, "validation requires"):
            Trainer().train(x, pd.Series([1, 0]), x, pd.Series([0, 0]))

    def test_batch_composition_cannot_change_customer_features(self):
        from types import SimpleNamespace
        from src.features.build_features import model_features

        model = SimpleNamespace(churn_clip_limits_={"clicks": 80})
        rows = pd.DataFrame({"clicks": [100, 1], "purchases": [2, 0]})
        single = model_features(rows.head(1), model)
        batch = model_features(rows, model)
        pd.testing.assert_frame_equal(single, batch.head(1))
        self.assertEqual(single.iloc[0]["clicks"], 80)
        self.assertAlmostEqual(single.iloc[0]["purchase_rate"], 2 / 81)
