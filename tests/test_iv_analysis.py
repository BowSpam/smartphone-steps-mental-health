import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.iv.run_analysis import (  # noqa: E402
    covariate_balance,
    iv_2sls_hc1,
    table_s4_frame,
)


class TestIVEstimator(unittest.TestCase):
    def test_recovers_synthetic_effect(self):
        rng = np.random.default_rng(20260730)
        n = 20_000
        instrument = rng.normal(size=n)
        confounder = rng.normal(size=n)
        endogenous_error = rng.normal(size=n)
        exposure = 1.5 * instrument + 0.8 * confounder + endogenous_error
        outcome = (
            2.0 * exposure + confounder + 0.7 * endogenous_error + rng.normal(size=n)
        )

        data = pd.DataFrame(
            {
                "distance": instrument,
                "avg_daily_steps_k": exposure,
                "phq9": outcome,
                "gender": np.zeros(n),
                "grade": np.ones(n),
                "weight": np.full(n, 60.0),
                "cd": np.zeros(n),
                "height": np.full(n, 1.7),
                "BMI": np.full(n, 20.8),
                "course": np.full(n, 8.0),
                "floor": np.full(n, 4.0),
            }
        )

        result = iv_2sls_hc1(data, "phq9", "synthetic")
        self.assertAlmostEqual(result.estimate, 2.0, delta=0.04)
        self.assertLess(result.ci_low, 2.0)
        self.assertGreater(result.ci_high, 2.0)


class TestCovariateBalance(unittest.TestCase):
    def test_table_s4_uses_omnibus_tests_and_aggregate_effect_sizes(self):
        # Synthetic values only: no study observations or reported results.
        distance = np.repeat([0.0, 1.0], 6)
        data = pd.DataFrame(
            {
                "distance": distance,
                "gender": np.repeat([0, 1], 6),
                "grade": np.tile([1, 2, 3], 4),
                "weight": np.r_[np.arange(6), np.arange(6) + 1.0],
                "cd": np.tile([0, 1], 6),
                "height": np.r_[np.linspace(1.5, 1.7, 6), np.linspace(1.5, 1.7, 6)],
                "BMI": np.r_[np.linspace(18, 23, 6), np.linspace(18, 23, 6)],
                "course": np.r_[np.arange(6), np.arange(6) + 2.0],
                "floor": np.r_[np.arange(1, 7), np.arange(3, 9)],
            }
        )

        balance = covariate_balance(data)
        table = table_s4_frame(balance)

        self.assertEqual(
            list(table.columns),
            ["Covariate", "Test", "P value", "Effect-size metric", "Effect size"],
        )
        self.assertEqual(len(table), 8)
        gender = balance.loc[balance["variable"] == "gender"].iloc[0]
        self.assertEqual(gender["effect_size_name"], "Cramer's V")
        self.assertAlmostEqual(gender["effect_size"], 1.0)
        floor = balance.loc[balance["variable"] == "floor"].iloc[0]
        self.assertEqual(floor["effect_size_name"], "eta-squared")
        self.assertGreater(floor["effect_size"], 0.1)
        self.assertEqual(
            table.loc[table["Covariate"] == "Gender", "Test"].item(), "Chi-square"
        )
        self.assertEqual(
            table.loc[table["Covariate"] == "Course load", "Test"].item(),
            "One-way ANOVA",
        )


if __name__ == "__main__":
    unittest.main()
