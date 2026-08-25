import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.vcnet.model import VCNet  # noqa: E402
from analysis.vcnet.training import estimate_population_adrf, train_vcnet  # noqa: E402


class TestVCNetImplementation(unittest.TestCase):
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
