import unittest

import numpy as np
import pandas as pd

from analysis.step_preprocessing import preprocess_step_days


class TestStepPreprocessing(unittest.TestCase):
    def test_zero_and_missing_days_are_imputed_in_day_order(self) -> None:
        complete = np.arange(100.0, 1_500.0, 100.0)
        incomplete = complete.copy()
        incomplete[0] = np.nan
        incomplete[6] = 0.0
        incomplete[-1] = np.nan
        frame = pd.DataFrame(
            [complete, incomplete],
            columns=[f"step_d{day}" for day in range(1, 15)],
        )

        result = preprocess_step_days(frame)

        self.assertEqual(result.valid_days.tolist(), [14, 11])
        self.assertEqual(result.eligible.tolist(), [True, True])
        expected = complete.copy()
        expected[0] = complete[1]
        expected[6] = (complete[5] + complete[7]) / 2.0
        expected[-1] = complete[-2]
        self.assertAlmostEqual(result.average_daily_steps.iloc[1], expected.mean())

    def test_fewer_than_eleven_valid_days_are_ineligible(self) -> None:
        steps = np.arange(100.0, 1_500.0, 100.0)
        steps[:4] = 0.0
        frame = pd.DataFrame([steps], columns=[f"step_d{day}" for day in range(1, 15)])

        result = preprocess_step_days(frame)

        self.assertEqual(result.valid_days.iloc[0], 10)
        self.assertFalse(result.eligible.iloc[0])


if __name__ == "__main__":
    unittest.main()
