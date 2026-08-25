"""Shared training and population-ADRF utilities for plain VCNet."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import VCNet


@dataclass(frozen=True)
class PreparedData:
    train: torch.Tensor
    test: torch.Tensor
    treatment_grid: np.ndarray
    metadata: dict


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_prepared_data(data_dir: Path, device: torch.device) -> PreparedData:
    """Load generated matrices; participant-level files remain outside Git."""
    train = pd.read_csv(data_dir / "train.txt", header=None, sep=r"\s+")
    test = pd.read_csv(data_dir / "test.txt", header=None, sep=r"\s+")
    grid = pd.read_csv(data_dir / "t_grid.txt", header=None, sep=r"\s+")
    with (data_dir / "treatment_meta.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    return PreparedData(
        train=torch.as_tensor(train.to_numpy(dtype=np.float32), device=device),
        test=torch.as_tensor(test.to_numpy(dtype=np.float32), device=device),
        treatment_grid=grid.iloc[:, 0].to_numpy(dtype=np.float32),
        metadata=metadata,
    )


def vcnet_loss(outputs, outcome: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    density, prediction = outputs
    outcome_loss = ((prediction.squeeze(-1) - outcome) ** 2).mean()
    density_loss = -alpha * torch.log(density + 1e-6).mean()
    return outcome_loss + density_loss


def train_vcnet(
    train_matrix: torch.Tensor,
    *,
    feature_dim: int,
    epochs: int = 500,
    batch_size: int = 128,
    learning_rate: float = 1e-4,
    alpha: float = 0.5,
    weight_decay: float = 5e-3,
    momentum: float = 0.9,
    seed: int = 42,
    verbose: int = 0,
) -> tuple[VCNet, list[float]]:
    """Fit plain VCNet using the authors' public tensor interface."""
    set_seed(seed)
    model = VCNet(feature_dim=feature_dim).to(train_matrix.device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True,
    )
    dataset = torch.utils.data.TensorDataset(train_matrix[:, :-1], train_matrix[:, -1])
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    history: list[float] = []
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for inputs, outcome in loader:
            treatment = inputs[:, 0]  # official shape: [batch]
            covariates = inputs[:, 1:]  # density network receives X only
            optimizer.zero_grad(set_to_none=True)
            loss = vcnet_loss(model(treatment, covariates), outcome, alpha)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        epoch_loss = float(np.mean(batch_losses))
        history.append(epoch_loss)
        if verbose and (epoch % verbose == 0 or epoch == epochs - 1):
            print(f"epoch={epoch:4d} train_loss={epoch_loss:.6f}")
    return model, history


def estimate_population_adrf(
    model: VCNet,
    treatment_grid: np.ndarray,
    covariates: torch.Tensor,
) -> np.ndarray:
    """Estimate E[Q(t, X)] by standardizing over all supplied covariate rows."""
    estimates = []
    model.eval()
    with torch.inference_mode():
        for value in treatment_grid:
            treatment = torch.full(
                (len(covariates),),
                float(value),
                dtype=covariates.dtype,
                device=covariates.device,
            )
            predictions = model(treatment, covariates)[1].squeeze(-1)
            estimates.append(float(predictions.mean()))
    return np.asarray(estimates, dtype=np.float32)


def inverse_treatment(treatment: np.ndarray, metadata: dict) -> np.ndarray:
    low = float(metadata["log_avg_daily_steps_min"])
    high = float(metadata["log_avg_daily_steps_max"])
    return np.expm1(np.asarray(treatment) * (high - low) + low)


def inverse_outcome(outcome: np.ndarray, metadata: dict) -> np.ndarray:
    return np.asarray(outcome) * float(metadata["outcome_std_raw"]) + float(
        metadata["outcome_mean_raw"]
    )
