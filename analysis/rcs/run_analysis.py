"""Fit adjusted restricted cubic spline dose-response models.

The main specification uses four knots at the 5th, 35th, 65th, and 95th
percentiles. Three- and five-knot specifications are included as model-form
sensitivity analyses. Only aggregate model summaries and prediction curves are
written; the participant-level input CSV is never copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.anova import anova_lm

from analysis.step_preprocessing import preprocess_step_days

COVARIATES = ["gender", "grade", "weight", "cd", "height", "BMI", "course", "floor"]
STANDARDIZED_COVARIATES = ["grade", "weight", "height", "BMI", "course", "floor"]
OUTCOME_SPECIFICATIONS = {
    "phq9": {"name": "PHQ-9", "prefix": "PQ_", "items": 9},
    "gad7": {"name": "GAD-7", "prefix": "GQ_", "items": 7},
}
KNOT_PROBABILITIES = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
}


@dataclass(frozen=True)
class PreparedRCSData:
    frame: pd.DataFrame
    metadata: dict[str, object]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_prefixed_columns(columns: Iterable[str], prefix: str) -> list[str]:
    selected = [column for column in columns if column.startswith(prefix)]

    def sort_key(column: str) -> tuple[int, str]:
        suffix = column.removeprefix(prefix)
        return (int(suffix), column) if suffix.isdigit() else (10_000, column)

    return sorted(selected, key=sort_key)


def prepare_analysis_data(
    path: Path,
    outcome_key: str,
    *,
    minimum_valid_days: int = 11,
) -> PreparedRCSData:
    """Read one external CSV and construct the RCS analysis frame.

    A valid day is a strictly positive, non-missing step value. Participants
    meeting the valid-day threshold have missing days imputed along the 14-day
    sequence before their average daily step count is calculated.
    """
    if outcome_key not in OUTCOME_SPECIFICATIONS:
        raise ValueError(f"Unknown outcome: {outcome_key}")
    if not 1 <= minimum_valid_days <= 14:
        raise ValueError("minimum_valid_days must be between 1 and 14")

    raw = pd.read_csv(path)
    specification = OUTCOME_SPECIFICATIONS[outcome_key]
    step_columns = ordered_prefixed_columns(raw.columns, "step_d")
    item_columns = ordered_prefixed_columns(raw.columns, str(specification["prefix"]))
    course_columns = ordered_prefixed_columns(raw.columns, "cl_")

    if len(step_columns) != 14:
        raise ValueError(f"Expected 14 step-day columns, found {len(step_columns)}")
    if len(item_columns) != int(specification["items"]):
        raise ValueError(
            f"Expected {specification['items']} {specification['name']} items, "
            f"found {len(item_columns)}"
        )
    if not course_columns:
        raise ValueError("No course-load columns beginning with 'cl_' were found")
    required = [column for column in COVARIATES if column != "course"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"Required covariates are missing: {missing}")

    data = raw.copy()
    processed_steps = preprocess_step_days(
        data[step_columns], minimum_valid_days=minimum_valid_days
    )
    data["valid_days"] = processed_steps.valid_days
    data["raw_steps"] = processed_steps.average_daily_steps
    data = data.loc[processed_steps.eligible].copy()
    data["course"] = data[course_columns].sum(axis=1, min_count=1)
    data["outcome_raw"] = data[item_columns].sum(
        axis=1, min_count=int(specification["items"])
    )

    analysis_columns = ["raw_steps", "outcome_raw", "valid_days", *COVARIATES]
    analysis = data[analysis_columns].dropna().reset_index(drop=True)
    if len(analysis) < 30:
        raise ValueError("Fewer than 30 complete observations remain for RCS fitting")
    if (analysis["raw_steps"] < 0).any():
        raise ValueError("Average daily step count cannot be negative")

    outcome_scaler = StandardScaler()
    analysis["outcome"] = outcome_scaler.fit_transform(
        analysis[["outcome_raw"]]
    ).ravel()
    for column in STANDARDIZED_COVARIATES:
        analysis[column] = StandardScaler().fit_transform(analysis[[column]]).ravel()

    log_steps = np.log1p(analysis["raw_steps"])
    log_min = float(log_steps.min())
    log_max = float(log_steps.max())
    if np.isclose(log_min, log_max):
        raise ValueError("Step count has no variation")
    analysis["treatment"] = (log_steps - log_min) / (log_max - log_min)

    metadata = {
        "outcome_key": outcome_key,
        "outcome_name": specification["name"],
        "input_file": path.name,
        "input_sha256": file_sha256(path),
        "raw_rows": int(len(raw)),
        "eligible_rows": int(processed_steps.eligible.sum()),
        "analysis_rows": int(len(analysis)),
        "minimum_valid_days": minimum_valid_days,
        "step_columns": step_columns,
        "course_columns": course_columns,
        "covariates": COVARIATES,
        "standardized_covariates": STANDARDIZED_COVARIATES,
        "outcome_mean_raw": float(outcome_scaler.mean_[0]),
        "outcome_scale_raw": float(outcome_scaler.scale_[0]),
        "log_step_min": log_min,
        "log_step_max": log_max,
        "step_preprocessing": (
            "Non-positive step values were treated as missing; participants "
            f"with at least {minimum_valid_days} valid days were retained; "
            "internal gaps were linearly interpolated and leading/trailing "
            "gaps were filled with the nearest observed value before "
            "calculating the 14-day mean."
        ),
    }
    return PreparedRCSData(frame=analysis, metadata=metadata)


def spline_expression(treatment: pd.Series, knot_count: int) -> tuple[str, list[float]]:
    if knot_count not in KNOT_PROBABILITIES:
        raise ValueError(f"Supported knot counts are {sorted(KNOT_PROBABILITIES)}")
    knots = [
        float(treatment.quantile(probability))
        for probability in KNOT_PROBABILITIES[knot_count]
    ]
    lower, upper = knots[0], knots[-1]
    internal = knots[1:-1]
    internal_text = ", ".join(f"{value:.12g}" for value in internal)
    if len(internal) == 1:
        internal_text += ","
    expression = (
        "cr(treatment, knots=("
        + internal_text
        + "), "
        + f"lower_bound={lower:.12g}, upper_bound={upper:.12g}, "
        + "constraints='center')"
    )
    return expression, knots


def raw_to_treatment(raw_steps: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    log_min = float(metadata["log_step_min"])
    log_max = float(metadata["log_step_max"])
    return (np.log1p(raw_steps) - log_min) / (log_max - log_min)


def treatment_to_raw(treatment: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    log_min = float(metadata["log_step_min"])
    log_max = float(metadata["log_step_max"])
    return np.expm1(treatment * (log_max - log_min) + log_min)


def marginal_design(
    model, data: pd.DataFrame, treatment_grid: np.ndarray
) -> np.ndarray:
    row_count = len(data)
    expanded = pd.concat([data] * len(treatment_grid), ignore_index=True)
    expanded["treatment"] = np.repeat(treatment_grid, row_count)
    design = np.asarray(
        build_design_matrices([model.model.data.design_info], expanded)[0]
    )
    return design.reshape(len(treatment_grid), row_count, design.shape[1]).mean(axis=1)


def predict_marginal(
    model,
    data: pd.DataFrame,
    raw_grid: np.ndarray,
    metadata: dict[str, object],
) -> pd.DataFrame:
    treatment_grid = raw_to_treatment(raw_grid, metadata)
    average_design = marginal_design(model, data, treatment_grid)
    coefficients = np.asarray(model.params)
    covariance = np.asarray(model.cov_params())
    fitted_standardized = average_design @ coefficients
    variance_standardized = np.einsum(
        "ij,jk,ik->i", average_design, covariance, average_design
    )
    standard_error_standardized = np.sqrt(np.maximum(variance_standardized, 0))

    outcome_scale = float(metadata["outcome_scale_raw"])
    outcome_mean = float(metadata["outcome_mean_raw"])
    fitted = fitted_standardized * outcome_scale + outcome_mean
    standard_error = standard_error_standardized * outcome_scale
    return pd.DataFrame(
        {
            "average_daily_steps": raw_grid,
            "treatment_scaled": treatment_grid,
            "adjusted_score": fitted,
            "standard_error": standard_error,
            "ci_lower": fitted - 1.96 * standard_error,
            "ci_upper": fitted + 1.96 * standard_error,
        }
    )


def fit_rcs(
    prepared: PreparedRCSData,
    *,
    knot_count: int = 4,
    grid_points: int = 240,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Fit one adjusted RCS model and return aggregate results."""
    if grid_points < 50:
        raise ValueError("Use at least 50 prediction-grid points")
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Prediction quantiles must satisfy 0 <= lower < upper <= 1")

    data = prepared.frame
    covariate_terms = " + ".join(COVARIATES)
    spline_term, knots_treatment = spline_expression(data["treatment"], knot_count)
    base_formula = f"outcome ~ {covariate_terms}"
    linear_formula = f"outcome ~ treatment + {covariate_terms}"
    spline_formula = f"outcome ~ {spline_term} + {covariate_terms}"

    robust_model = smf.ols(spline_formula, data=data).fit(cov_type="HC3")
    base_model = smf.ols(base_formula, data=data).fit()
    linear_model = smf.ols(linear_formula, data=data).fit()
    spline_model = smf.ols(spline_formula, data=data).fit()
    overall_test = anova_lm(base_model, spline_model).iloc[1]
    nonlinearity_test = anova_lm(linear_model, spline_model).iloc[1]

    lower, upper = data["raw_steps"].quantile([lower_quantile, upper_quantile])
    raw_grid = np.linspace(float(lower), float(upper), grid_points)
    predictions = predict_marginal(robust_model, data, raw_grid, prepared.metadata)
    minimum = predictions.loc[predictions["adjusted_score"].idxmin()]
    knot_steps = treatment_to_raw(np.asarray(knots_treatment), prepared.metadata)

    outcome_name = str(prepared.metadata["outcome_name"])
    summary = {
        "outcome": outcome_name,
        "n": int(len(data)),
        "knot_count": knot_count,
        "knot_probabilities": ";".join(
            f"{probability:g}" for probability in KNOT_PROBABILITIES[knot_count]
        ),
        "knot_locations_steps": ";".join(f"{value:.1f}" for value in knot_steps),
        "p_overall_association": float(overall_test["Pr(>F)"]),
        "p_nonlinearity": float(nonlinearity_test["Pr(>F)"]),
        "aic_linear": float(linear_model.aic),
        "aic_rcs": float(spline_model.aic),
        "delta_aic_rcs_minus_linear": float(spline_model.aic - linear_model.aic),
        "adjusted_min_steps": float(minimum["average_daily_steps"]),
        "adjusted_min_score": float(minimum["adjusted_score"]),
        "prediction_lower_quantile": lower_quantile,
        "prediction_upper_quantile": upper_quantile,
        "confidence_interval": "HC3 pointwise 95% confidence interval",
    }
    predictions["outcome"] = outcome_name
    predictions["knot_count"] = knot_count
    return summary, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phq9-data", type=Path, required=True)
    parser.add_argument("--gad7-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--knot-counts",
        type=int,
        nargs="+",
        default=[3, 4, 5],
        choices=sorted(KNOT_PROBABILITIES),
    )
    parser.add_argument("--minimum-valid-days", type=int, default=11)
    parser.add_argument("--grid-points", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {"phq9": arguments.phq9_data, "gad7": arguments.gad7_data}

    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    metadata: dict[str, object] = {
        "implementation": "Adjusted restricted cubic spline regression",
        "main_knot_count": 4,
        "sensitivity_knot_counts": [3, 5],
        "nonlinearity_test": "Nested-model F test comparing RCS with adjusted linear model",
        "interval": "HC3 pointwise 95% confidence interval",
        "outcomes": {},
    }
    for outcome_key, path in inputs.items():
        prepared = prepare_analysis_data(
            path,
            outcome_key,
            minimum_valid_days=arguments.minimum_valid_days,
        )
        metadata["outcomes"][outcome_key] = prepared.metadata
        for knot_count in dict.fromkeys(arguments.knot_counts):
            summary, predictions = fit_rcs(
                prepared,
                knot_count=knot_count,
                grid_points=arguments.grid_points,
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

    pd.DataFrame(summaries).to_csv(
        arguments.output_dir / "rcs_model_summary.csv", index=False
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        arguments.output_dir / "rcs_adjusted_predictions.csv", index=False
    )
    with (arguments.output_dir / "rcs_analysis_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Aggregate RCS outputs written to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
