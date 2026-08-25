"""Fit official plain VCNet and estimate the population-average ADRF.

The implementation follows the public VCNet interface: treatment is a
one-dimensional tensor, the density network is a function of covariates only,
and each ADRF point is the mean prediction across all standardization rows at a
fixed treatment value. Optional functional targeted regularization is not used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .plotting import plot_adrf
from .training import (
    estimate_population_adrf,
    inverse_outcome,
    inverse_treatment,
    load_prepared_data,
    resolve_device,
    train_vcnet,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", choices=["phq9", "gad7"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--verbose", type=int, default=50)
    arguments = parser.parse_args()

    device = resolve_device(arguments.device)
    data = load_prepared_data(arguments.data_dir, device)
    if data.train.shape[1] != arguments.feature_dim + 2:
        raise ValueError("feature-dim does not match the prepared matrix")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    model, history = train_vcnet(
        data.train,
        feature_dim=arguments.feature_dim,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        alpha=arguments.alpha,
        weight_decay=arguments.weight_decay,
        momentum=arguments.momentum,
        seed=arguments.seed,
        verbose=arguments.verbose,
    )
    adrf_standardized = estimate_population_adrf(
        model, data.treatment_grid, data.test[:, 1:-1]
    )
    steps = inverse_treatment(data.treatment_grid, data.metadata)
    score = inverse_outcome(adrf_standardized, data.metadata)
    observed_steps = inverse_treatment(data.test[:, 0].cpu().numpy(), data.metadata)

    curve = pd.DataFrame(
        {
            "treatment_scaled": data.treatment_grid,
            "average_daily_steps": steps,
            "adjusted_score": score,
        }
    )
    curve.to_csv(arguments.output_dir / "adrf_curve.csv", index=False)
    plot_adrf(
        curve,
        outcome_label=data.metadata["outcome_name"],
        output_stem=arguments.output_dir / "adrf_curve",
        observed_steps=observed_steps,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "implementation": "official-interface plain VCNet",
            "targeted_regularization": False,
            "feature_dim": arguments.feature_dim,
            "seed": arguments.seed,
        },
        arguments.output_dir / "vcnet_model.pth",
    )
    np.save(arguments.output_dir / "training_loss.npy", np.asarray(history))
    audit = {
        "outcome": data.metadata["outcome_name"],
        "implementation": "official-interface plain VCNet",
        "targeted_regularization": False,
        "treatment_shape": "one-dimensional [batch]",
        "density_input": "covariates only",
        "adrf": "mean_i Q(t, X_i) at each fixed treatment",
        "epochs": arguments.epochs,
        "seed": arguments.seed,
        "device": str(device),
    }
    with (arguments.output_dir / "method.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
