"""Prepare PHQ-9 or GAD-7 inputs for the GitHub-aligned VCNet analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from analysis.step_preprocessing import (
    DEFAULT_MINIMUM_VALID_DAYS,
    preprocess_step_days,
)

OUTCOMES = {
    "phq9": {"prefix": "PQ_", "items": 9, "name": "PHQ-9"},
    "gad7": {"prefix": "GQ_", "items": 7, "name": "GAD-7"},
}
COVARIATES = ["gender", "grade", "weight", "cd", "height", "BMI", "course", "floor"]
STANDARDIZED_COVARIATES = ["grade", "weight", "height", "BMI", "course", "floor"]


def prepare_dataset(input_csv: Path, output_dir: Path, outcome_key: str) -> None:
    specification = OUTCOMES[outcome_key]
    data = pd.read_csv(input_csv)
    outcome_columns = [
        f"{specification['prefix']}{index}"
        for index in range(1, specification["items"] + 1)
    ]
    step_columns = [f"step_d{index}" for index in range(1, 15)]
    # The PHQ file uses cl_0 whereas the GAD file uses cl_3.  The original
    # notebooks intentionally summed every column with the cl_ prefix.
    course_columns = [column for column in data.columns if column.startswith("cl_")]
    if not course_columns:
        raise KeyError("No course-load columns with prefix 'cl_' were found")
    required = (
        outcome_columns
        + step_columns
        + course_columns
        + [column for column in COVARIATES if column != "course"]
    )
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    non_step_required = (
        outcome_columns
        + course_columns
        + [column for column in COVARIATES if column != "course"]
    )
    if data[non_step_required].isna().any().any():
        raise ValueError("Required non-step analysis variables contain missing values")

    raw_rows = len(data)
    processed_steps = preprocess_step_days(
        data[step_columns], minimum_valid_days=DEFAULT_MINIMUM_VALID_DAYS
    )
    data["valid_step_days"] = processed_steps.valid_days
    data["avg_daily_steps"] = processed_steps.average_daily_steps
    data = data.loc[processed_steps.eligible].copy()

    data["outcome_raw"] = data[outcome_columns].sum(axis=1)
    data["course"] = data[course_columns].sum(axis=1)
    outcome_mean = float(data["outcome_raw"].mean())
    outcome_std = float(data["outcome_raw"].std(ddof=0))
    data["outcome"] = StandardScaler().fit_transform(data[["outcome_raw"]])
    for column in STANDARDIZED_COVARIATES:
        data[column] = StandardScaler().fit_transform(data[[column]])

    data["log_avg_daily_steps"] = np.log1p(data["avg_daily_steps"])
    log_min = float(data["log_avg_daily_steps"].min())
    log_max = float(data["log_avg_daily_steps"].max())
    data["treatment"] = (data["log_avg_daily_steps"] - log_min) / (log_max - log_min)
    matrix = data[["treatment"] + COVARIATES + ["outcome"]].to_numpy(dtype=np.float32)

    train_indices, test_indices = train_test_split(
        np.arange(len(matrix)), test_size=0.2, random_state=42
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_dir / "train.txt", matrix[train_indices], fmt="%.6f", delimiter=" "
    )
    np.savetxt(output_dir / "test.txt", matrix[test_indices], fmt="%.6f", delimiter=" ")
    treatment_grid = np.linspace(0, 1, 100, dtype=np.float32)
    np.savetxt(
        output_dir / "t_grid.txt",
        np.column_stack([treatment_grid, np.zeros_like(treatment_grid)]),
        fmt="%.6f",
        delimiter=" ",
    )

    metadata = {
        "outcome_name": specification["name"],
        "raw_rows": raw_rows,
        "eligible_rows": int(len(data)),
        "minimum_valid_days": DEFAULT_MINIMUM_VALID_DAYS,
        "outcome_mean_raw": outcome_mean,
        "outcome_std_raw": outcome_std,
        "log_avg_daily_steps_min": log_min,
        "log_avg_daily_steps_max": log_max,
        "raw_avg_daily_steps_min": float(data["avg_daily_steps"].min()),
        "raw_avg_daily_steps_max": float(data["avg_daily_steps"].max()),
        "covariates": COVARIATES,
        "standardized_covariates": STANDARDIZED_COVARIATES,
        "unchanged_covariates": ["gender", "cd"],
        "course_columns": course_columns,
        "split_random_state": 42,
        "valid_step_day_counts": {
            str(level): int(count)
            for level, count in data["valid_step_days"]
            .value_counts()
            .sort_index()
            .items()
        },
        "step_preprocessing": (
            "Non-positive step values were treated as missing; participants "
            "with at least 11 valid days were retained; internal gaps were "
            "linearly interpolated and leading/trailing gaps were filled with "
            "the nearest observed value before calculating the 14-day mean."
        ),
    }
    with open(output_dir / "treatment_meta.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(
        f"Prepared {specification['name']}: train={len(train_indices)}, test={len(test_indices)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--outcome", choices=OUTCOMES, required=True)
    arguments = parser.parse_args()
    prepare_dataset(arguments.input_csv, arguments.output_dir, arguments.outcome)


if __name__ == "__main__":
    main()
