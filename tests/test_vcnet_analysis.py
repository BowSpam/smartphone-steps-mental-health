import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.vcnet.model import VCNet  # noqa: E402
from analysis.vcnet.prepare_data import prepare_dataset  # noqa: E402
from analysis.vcnet.training import estimate_population_adrf, train_vcnet  # noqa: E402


class TestVCNetImplementation(unittest.TestCase):
    def test_preparation_applies_manuscript_step_preprocessing(self):
        rows = 20
        steps = np.linspace(3_000.0, 8_000.0, rows)
        frame = pd.DataFrame(
            {
                **{f"step_d{day}": steps + day * 10.0 for day in range(1, 15)},
                **{f"PQ_{item}": np.arange(rows) % 4 for item in range(1, 10)},
                "gender": np.arange(rows) % 2,
                "grade": np.arange(rows) % 4 + 1,
                "weight": np.linspace(50.0, 70.0, rows),
                "cd": np.arange(rows) % 2,
                "height": np.linspace(1.55, 1.85, rows),
                "BMI": np.linspace(18.0, 25.0, rows),
                "cl_1": np.arange(rows) % 3,
                "floor": np.arange(rows) % 8 + 1,
            }
        )
        frame.loc[0, ["step_d1", "step_d7", "step_d14"]] = [np.nan, 0.0, np.nan]
        frame.loc[1, [f"step_d{day}" for day in range(1, 5)]] = 0.0

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "synthetic.csv"
            output_dir = root / "prepared"
            frame.to_csv(input_path, index=False)
            prepare_dataset(input_path, output_dir, "phq9")
            train = np.loadtxt(output_dir / "train.txt")
            test = np.loadtxt(output_dir / "test.txt")
            with (output_dir / "treatment_meta.json").open(encoding="utf-8") as handle:
                metadata = json.load(handle)

        self.assertEqual(len(train) + len(test), 19)
        self.assertEqual(metadata["raw_rows"], 20)
        self.assertEqual(metadata["eligible_rows"], 19)
        self.assertEqual(metadata["valid_step_day_counts"]["11"], 1)
        self.assertFalse(np.isnan(train).any())
        self.assertFalse(np.isnan(test).any())

    def test_official_tensor_contract(self):
        model = VCNet(feature_dim=8)
        density, outcome = model(torch.rand(12), torch.rand(12, 8))
        self.assertEqual(tuple(density.shape), (12,))
        self.assertEqual(tuple(outcome.shape), (12, 1))

    def test_population_adrf_is_invariant_to_row_order(self):
        torch.manual_seed(42)
        model = VCNet(feature_dim=3)
        covariates = torch.randn(20, 3)
        grid = np.linspace(0, 1, 11, dtype=np.float32)
        original = estimate_population_adrf(model, grid, covariates)
        permuted = estimate_population_adrf(model, grid, covariates[torch.randperm(20)])
        np.testing.assert_allclose(original, permuted, rtol=0, atol=1e-6)

    def test_training_uses_official_tensor_contract(self):
        torch.manual_seed(7)
        matrix = torch.randn(32, 6)
        matrix[:, 0] = torch.rand(32)
        model, history = train_vcnet(
            matrix,
            feature_dim=4,
            epochs=2,
            batch_size=16,
            seed=7,
        )
        density, outcome = model(matrix[:, 0], matrix[:, 1:-1])
        self.assertEqual(tuple(density.shape), (32,))
        self.assertEqual(tuple(outcome.shape), (32, 1))
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
