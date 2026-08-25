"""VCNet architecture aligned with the authors' public ICLR 2021 code.

The important interface contract is:

* ``t`` is one-dimensional with shape ``[batch]``.
* ``x`` contains covariates only, with shape ``[batch, feature_dim]``.
* The density network receives ``x`` only.
* Treatment enters the varying-coefficient outcome network explicitly.

Targeted regularization is intentionally omitted because this analysis uses the
plain ``Vcnet`` option from the original repository.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class TruncatedPowerBasis:
    """Quadratic truncated-power spline basis used by the official VCNet."""

    def __init__(self, degree: int, knots: Sequence[float]):
        if not isinstance(degree, int) or degree == 0:
            raise ValueError("degree must be a non-zero integer")
        self.degree = degree
        self.knots = list(knots)
        self.num_basis = degree + 1 + len(self.knots)

    def forward(self, treatment: torch.Tensor) -> torch.Tensor:
        treatment = treatment.reshape(-1)
        basis = torch.zeros(
            treatment.shape[0],
            self.num_basis,
            dtype=treatment.dtype,
            device=treatment.device,
        )
        for index in range(self.num_basis):
            if index <= self.degree:
                basis[:, index] = 1.0 if index == 0 else treatment**index
            else:
                knot_index = index - self.degree - (0 if self.degree == 1 else 1)
                basis[:, index] = (
                    torch.relu(treatment - self.knots[knot_index]) ** self.degree
                )
        return basis


class DynamicFC(nn.Module):
    """Fully connected layer whose coefficients vary smoothly with treatment."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        degree: int,
        knots: Sequence[float],
        activation: str,
        use_bias: bool = True,
        last_layer: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_bias = use_bias
        self.last_layer = last_layer
        self.basis = TruncatedPowerBasis(degree, knots)
        self.weight = nn.Parameter(
            torch.rand(input_dim, output_dim, self.basis.num_basis)
        )
        self.bias = (
            nn.Parameter(torch.rand(output_dim, self.basis.num_basis))
            if use_bias
            else None
        )
        self.activation = {
            "relu": nn.ReLU(inplace=True),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "id": None,
        }[activation]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        treatment = inputs[:, 0]
        features = inputs[:, 1:]
        feature_weights = torch.einsum("iod,bi->bod", self.weight, features)
        treatment_basis = self.basis.forward(treatment).unsqueeze(1)
        output = torch.sum(feature_weights * treatment_basis, dim=2)
        if self.bias is not None:
            output = output + torch.matmul(self.bias, treatment_basis.squeeze(1).T).T
        if self.activation is not None:
            output = self.activation(output)
        if not self.last_layer:
            output = torch.cat([treatment.unsqueeze(1), output], dim=1)
        return output


def treatment_grid_indices(treatment: torch.Tensor, num_grid: int):
    """Return the official linear-interpolation indices for the density head."""
    treatment = treatment.reshape(-1)
    upper = torch.ceil(treatment * num_grid)
    interpolation = 1 - (upper - treatment * num_grid)
    lower = upper - 1
    lower = lower + (lower < 0).to(lower.dtype)
    return lower.long(), upper.long(), interpolation


class DensityBlock(nn.Module):
    """Conditional treatment-density head from the official VCNet."""

    def __init__(self, num_grid: int, input_dim: int, use_bias: bool = True):
        super().__init__()
        self.num_grid = num_grid
        self.use_bias = use_bias
        self.weight = nn.Parameter(torch.rand(input_dim, num_grid + 1))
        self.bias = nn.Parameter(torch.rand(num_grid + 1)) if use_bias else None

    def forward(self, treatment: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        probabilities = torch.matmul(features, self.weight)
        if self.bias is not None:
            probabilities = probabilities + self.bias
        probabilities = torch.softmax(probabilities, dim=1)

        lower, upper, interpolation = treatment_grid_indices(treatment, self.num_grid)
        rows = torch.arange(features.shape[0], device=features.device)
        lower_values = probabilities[rows, lower]
        upper_values = probabilities[rows, upper]
        return lower_values + (upper_values - lower_values) * interpolation


class VCNet(nn.Module):
    """Plain VCNet, without optional functional targeted regularization."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 50,
        num_grid: int = 10,
        degree: int = 2,
        knots: Sequence[float] = (0.33, 0.66),
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_features = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.density_head = DensityBlock(num_grid, hidden_dim, use_bias=True)
        self.outcome_head = nn.Sequential(
            DynamicFC(hidden_dim, hidden_dim, degree, knots, "relu", True, False),
            DynamicFC(hidden_dim, 1, degree, knots, "id", True, True),
        )
        self.initialize_weights()

    def forward(self, treatment: torch.Tensor, covariates: torch.Tensor):
        treatment = treatment.reshape(-1)
        hidden = self.hidden_features(covariates)
        density = self.density_head(treatment, hidden)
        outcome_inputs = torch.cat([treatment.unsqueeze(1), hidden], dim=1)
        outcome = self.outcome_head(outcome_inputs)
        return density, outcome

    def initialize_weights(self):
        """Match the initialization rules in the authors' implementation."""
        for module in self.modules():
            if isinstance(module, DynamicFC):
                module.weight.data.normal_(0, 1.0)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Linear):
                module.weight.data.normal_(0, 0.01)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, DensityBlock):
                module.weight.data.normal_(0, 0.01)
                if module.bias is not None:
                    module.bias.data.zero_()
