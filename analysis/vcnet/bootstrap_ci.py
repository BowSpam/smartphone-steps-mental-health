"""Full-refit bootstrap confidence intervals for the official VCNet ADRF.

Each replicate resamples participant rows, trains a new plain VCNet, and
recomputes the population-standardized ADRF. The resulting percentile intervals
therefore include sampling and model-fitting variation; they are not the narrow
conditional intervals obtained by holding one trained network fixed.
"""

from __future__ import annotations

import argparse
import json
import time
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


def resample_rows(matrix, rng: np.random.Generator):
    indices = rng.integers(0, len(matrix), size=len(matrix))
    return matrix[torch.as_tensor(indices, device=matrix.device)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", choices=["phq9", "gad7"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-dim", type=int, default=8)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    arguments = parser.parse_args()
    if arguments.replicates < 40:
        raise ValueError("Use at least 40 replicates; 200 or more is recommended")

    device = resolve_device(arguments.device)
    data = load_prepared_data(arguments.data_dir, device)
    if data.train.shape[1] != arguments.feature_dim + 2:
        raise ValueError("feature-dim does not match the prepared matrix")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    training_options = {
        "feature_dim": arguments.feature_dim,
        "epochs": arguments.epochs,
        "batch_size": arguments.batch_size,
        "learning_rate": arguments.learning_rate,
        "alpha": arguments.alpha,
        "weight_decay": arguments.weight_decay,
        "momentum": arguments.momentum,
    }
    point_model, _ = train_vcnet(data.train, seed=arguments.seed, **training_options)
    point_curve = estimate_population_adrf(
        point_model, data.treatment_grid, data.test[:, 1:-1]
    )

    bootstrap_curves = np.empty(
        (arguments.replicates, len(data.treatment_grid)), dtype=np.float32
    )
    rng = np.random.default_rng(arguments.seed)
    started = time.time()
    for replicate in range(arguments.replicates):
        bootstrap_train = resample_rows(data.train, rng)
        bootstrap_standardization = resample_rows(data.test, rng)
        model, _ = train_vcnet(
            bootstrap_train,
            seed=arguments.seed + replicate + 1,
            **training_options,
        )
        bootstrap_curves[replicate] = estimate_population_adrf(
            model,
            data.treatment_grid,
            bootstrap_standardization[:, 1:-1],
        )
        if (replicate + 1) % 10 == 0 or replicate + 1 == arguments.replicates:
            elapsed = (time.time() - started) / 60
            print(
                f"bootstrap={replicate + 1}/{arguments.replicates} "
                f"elapsed_minutes={elapsed:.1f}"
            )

    lower, upper = np.percentile(bootstrap_curves, [2.5, 97.5], axis=0)
    steps = inverse_treatment(data.treatment_grid, data.metadata)
    curve = pd.DataFrame(
        {
            "treatment_scaled": data.treatment_grid,
            "average_daily_steps": steps,
            "adjusted_score": inverse_outcome(point_curve, data.metadata),
            "ci_lower": inverse_outcome(lower, data.metadata),
            "ci_upper": inverse_outcome(upper, data.metadata),
        }
    )
    curve.to_csv(arguments.output_dir / "adrf_pointwise_ci.csv", index=False)
    np.save(arguments.output_dir / "bootstrap_curves.npy", bootstrap_curves)
    observed_steps = inverse_treatment(data.test[:, 0].cpu().numpy(), data.metadata)
    plot_adrf(
        curve,
        outcome_label=data.metadata["outcome_name"],
        output_stem=arguments.output_dir / "adrf_pointwise_ci",
        observed_steps=observed_steps,
    )
    method = {
        "outcome": data.metadata["outcome_name"],
        "implementation": "official-interface plain VCNet",
        "targeted_regularization": False,
        "adrf": "mean_i Q(t, X_i) at each fixed treatment",
        "interval": "pointwise 95% percentile confidence interval",
        "bootstrap_replicates": arguments.replicates,
        "model_refitted_in_each_replicate": True,
        "training_rows_resampled": True,
        "standardization_rows_resampled": True,
        "epochs_per_fit": arguments.epochs,
        "seed": arguments.seed,
        "device": str(device),
        "warning": "Pointwise intervals are not simultaneous confidence bands.",
    }
    with (arguments.output_dir / "method.json").open("w", encoding="utf-8") as handle:
        json.dump(method, handle, indent=2)
    print(json.dumps(method, indent=2))


if __name__ == "__main__":
    main()
