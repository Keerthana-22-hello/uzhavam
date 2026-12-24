import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.config import FEATURE_NAMES, TARGET_NAMES
from src.preprocessing import make_feature_imputer


class TestNPKModelBasics(unittest.TestCase):
    def test_model_accepts_four_inputs_and_predicts_three_outputs(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            rng.random((40, 4)),
            columns=FEATURE_NAMES
        )
        y = pd.DataFrame(
            rng.random((40, 3)),
            columns=TARGET_NAMES
        )

        model = Pipeline([
            ("imputer", make_feature_imputer()),
            ("regressor", RandomForestRegressor(
                n_estimators=10, random_state=42
            )),
        ])
        model.fit(X, y)
        prediction = model.predict(X.iloc[[0]])

        self.assertEqual(prediction.shape, (1, 3))
        self.assertTrue(np.isfinite(prediction).all())


if __name__ == "__main__":
    unittest.main()
