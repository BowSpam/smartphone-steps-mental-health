import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.rcs.run_analysis import fit_rcs, prepare_analysis_data


class TestRCSAnalysis(unittest.TestCase):
    @staticmethod
    def synthetic_frame(rows: int = 500) -> pd.DataFrame:
        rng = np.random.default_rng(20260825)
        steps = rng.uniform(2_000, 15_000, rows)
        outcome = 3.0 + 3.0 * ((steps - 9_000) / 7_000) ** 2 + rng.normal(0, 0.35, rows)
        frame = pd.DataFrame(
            {
                **{
                    f"step_d{day}": steps + rng.normal(0, 150, rows)
                    for day in range(1, 15)
                },
                "gender": rng.integers(0, 2, rows),
                "grade": rng.integers(1, 5, rows),
                "weight": rng.normal(60, 8, rows),
                "cd": rng.integers(0, 2, rows),
                "height": rng.normal(1.68, 0.07, rows),
                "BMI": rng.normal(21.5, 2.0, rows),
                "floor": rng.integers(1, 10, rows),
                "cl_1": rng.integers(0, 3, rows),
            }
        )
        item_score = np.clip(np.rint(outcome / 9), 0, 3)
        for item in range(1, 10):
            frame[f"PQ_{item}"] = item_score
        return frame

    def test_four_knot_model_detects_synthetic_nonlinearity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.csv"
            self.synthetic_frame().to_csv(path, index=False)
            prepared = prepare_analysis_data(path, "phq9")
            summary, predictions = fit_rcs(prepared, knot_count=4, grid_points=100)

        self.assertEqual(summary["knot_count"], 4)
        self.assertEqual(summary["n"], 500)
        self.assertLess(summary["p_nonlinearity"], 0.05)
        self.assertEqual(len(predictions), 100)
        self.assertTrue(
            {
                "average_daily_steps",
                "adjusted_score",
                "ci_lower",
                "ci_upper",
                "outcome",
                "knot_count",
            }.issubset(predictions.columns)
        )

    def test_preparation_applies_valid_day_threshold_and_interpolation(self) -> None:
        frame = self.synthetic_frame(rows=40)
        frame.loc[0, ["step_d1", "step_d7", "step_d14"]] = [np.nan, 0.0, np.nan]
        frame.loc[1, [f"step_d{day}" for day in range(1, 5)]] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.csv"
            frame.to_csv(path, index=False)
            prepared = prepare_analysis_data(path, "phq9")

        self.assertEqual(len(prepared.frame), 39)
        self.assertEqual(prepared.metadata["eligible_rows"], 39)
        self.assertEqual(prepared.frame["valid_days"].min(), 11)


if __name__ == "__main__":
    unittest.main()
