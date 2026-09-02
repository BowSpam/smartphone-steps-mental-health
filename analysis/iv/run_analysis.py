"""Reproducible instrumental-variable analyses for the step-count study.

The script reproduces the manuscript's linear 2SLS specification and adds the
minimum diagnostics requested during peer review:

1. excluded-instrument first-stage diagnostics and partial R-squared;
2. covariate balance across dormitory-distance levels;
3. heteroskedasticity-robust 2SLS confidence intervals;
4. sparse-distance-level and PHQ-8 (sleep-item removed) sensitivity analyses;
5. a transparent exclusion-restriction sensitivity grid.

Only aggregate outputs are written. The participant-level input file is never
copied to the output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from analysis.step_preprocessing import (
    DEFAULT_MINIMUM_VALID_DAYS,
    preprocess_step_days,
)

CONTROLS = ["gender", "grade", "weight", "cd", "height", "BMI", "course", "floor"]
CATEGORICAL_BALANCE_VARIABLES = {"gender", "grade", "cd"}
OUTCOMES = {"PHQ-9": "phq9", "GAD-7": "gad7"}
BALANCE_DISPLAY_NAMES = {
    "gender": "Gender",
    "grade": "Grade",
    "weight": "Weight",
    "cd": "Chronic disease",
    "height": "Height",
    "BMI": "BMI",
    "course": "Course load",
    "floor": "Dormitory floor",
}


@dataclass(frozen=True)
class IVResult:
    outcome: str
    estimate: float
    standard_error: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the prespecified IV diagnostics and sensitivity analyses."
    )
    parser.add_argument(
        "--data", required=True, type=Path, help="Participant-level CSV file."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for aggregate results (default: iv_analysis/results).",
    )
    parser.add_argument(
        "--minimum-distance-group-size",
        type=int,
        default=10,
        help="Minimum group size retained in the sparse-level sensitivity analysis.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_prefixed_columns(columns: Iterable[str], prefix: str) -> list[str]:
    selected = [column for column in columns if column.startswith(prefix)]

    def suffix_number(column: str) -> tuple[int, str]:
        suffix = column.removeprefix(prefix)
        return (int(suffix), column) if suffix.isdigit() else (10_000, column)

    return sorted(selected, key=suffix_number)


def prepare_data(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    raw = pd.read_csv(path)
    step_columns = ordered_prefixed_columns(raw.columns, "step_d")
    phq_columns = ordered_prefixed_columns(raw.columns, "PQ_")
    gad_columns = ordered_prefixed_columns(raw.columns, "GQ_")
    course_columns = ordered_prefixed_columns(raw.columns, "cl_")

    expected_counts = {
        "step-day": (step_columns, 14),
        "PHQ-9 item": (phq_columns, 9),
        "GAD-7 item": (gad_columns, 7),
    }
    for label, (columns, expected) in expected_counts.items():
        if len(columns) != expected:
            raise ValueError(
                f"Expected {expected} {label} columns, found {len(columns)}: {columns}"
            )
    if not course_columns:
        raise ValueError("No course-load columns beginning with 'cl_' were found.")

    required_raw = ["distance", "dormitory", *CONTROLS]
    missing = [
        column
        for column in required_raw
        if column not in raw.columns and column != "course"
    ]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    data = raw.copy()
    processed_steps = preprocess_step_days(
        data[step_columns], minimum_valid_days=DEFAULT_MINIMUM_VALID_DAYS
    )
    data["valid_step_days"] = processed_steps.valid_days
    data["avg_daily_steps"] = processed_steps.average_daily_steps
    data = data.loc[processed_steps.eligible].copy()
    data["course"] = data[course_columns].sum(axis=1, min_count=1)
    data["avg_daily_steps_k"] = data["avg_daily_steps"] / 1000.0
    data["phq9"] = data[phq_columns].sum(axis=1, min_count=9)
    data["gad7"] = data[gad_columns].sum(axis=1, min_count=7)

    # Standard PHQ-9 item 3 assesses sleep. This outcome is a targeted check of
    # whether the depression result is driven by the sleep-related item.
    data["phq8_no_sleep_item"] = (
        data[phq_columns].sum(axis=1, min_count=9) - data["PQ_3"]
    )
    analysis_columns = [
        "distance",
        "dormitory",
        "avg_daily_steps_k",
        "phq9",
        "gad7",
        "phq8_no_sleep_item",
        "valid_step_days",
        *CONTROLS,
    ]
    analysis = data[analysis_columns].dropna().copy()

    metadata = {
        "input_file": path.name,
        "input_sha256": file_sha256(path),
        "raw_rows": int(len(raw)),
        "analysis_rows": int(len(analysis)),
        "minimum_valid_days": DEFAULT_MINIMUM_VALID_DAYS,
        "step_columns": step_columns,
        "course_columns": course_columns,
        "distance_levels": {
            str(level): int(count)
            for level, count in analysis["distance"].value_counts().sort_index().items()
        },
        "valid_step_day_counts": {
            str(level): int(count)
            for level, count in analysis["valid_step_days"]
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
    return analysis, metadata


def add_constant(frame: pd.DataFrame) -> pd.DataFrame:
    return sm.add_constant(frame.astype(float), has_constant="add")


def ols_hc1(y: pd.Series, regressors: pd.DataFrame):
    model = sm.OLS(y.astype(float), add_constant(regressors)).fit()
    return model, model.get_robustcov_results(cov_type="HC1")


def named_robust_value(
    result, names: Sequence[str], name: str, attribute: str
) -> float:
    index = list(names).index(name)
    return float(np.asarray(getattr(result, attribute))[index])


def partial_r_squared(
    y: pd.Series, instrument: pd.Series, controls: pd.DataFrame
) -> float:
    restricted = sm.OLS(y.astype(float), add_constant(controls)).fit()
    full = sm.OLS(
        y.astype(float), add_constant(pd.concat([instrument, controls], axis=1))
    ).fit()
    return float((restricted.ssr - full.ssr) / restricted.ssr)


def first_stage_diagnostics(data: pd.DataFrame) -> dict[str, float | int]:
    regressors = data[["distance", *CONTROLS]]
    model, robust = ols_hc1(data["avg_daily_steps_k"], regressors)
    names = model.model.exog_names
    coefficient = named_robust_value(robust, names, "distance", "params")
    standard_error = named_robust_value(robust, names, "distance", "bse")
    p_value = named_robust_value(robust, names, "distance", "pvalues")
    critical = stats.t.ppf(0.975, df=max(len(data) - len(names), 1))
    conventional_f = float(model.f_test("distance = 0").fvalue)
    robust_f = float((coefficient / standard_error) ** 2)
    return {
        "n": int(len(data)),
        "distance_coefficient_per_km": coefficient,
        "hc1_standard_error": standard_error,
        "ci_low": coefficient - critical * standard_error,
        "ci_high": coefficient + critical * standard_error,
        "p_value": p_value,
        "excluded_instrument_f_conventional": conventional_f,
        "excluded_instrument_f_hc1": robust_f,
        "overall_model_f": float(model.fvalue),
        "partial_r_squared": partial_r_squared(
            data["avg_daily_steps_k"], data[["distance"]], data[CONTROLS]
        ),
    }


def iv_2sls_hc1(
    data: pd.DataFrame,
    outcome_column: str,
    outcome_label: str,
    direct_effect_per_km: float = 0.0,
) -> IVResult:
    """Fit 2SLS and calculate an HC1 heteroskedasticity-robust covariance."""
    y = data[outcome_column].to_numpy(dtype=float) - direct_effect_per_km * data[
        "distance"
    ].to_numpy(dtype=float)
    x = add_constant(data[["avg_daily_steps_k", *CONTROLS]])
    z = add_constant(data[["distance", *CONTROLS]])
    x_matrix = x.to_numpy(dtype=float)
    z_matrix = z.to_numpy(dtype=float)

    ztz_inverse = np.linalg.pinv(z_matrix.T @ z_matrix)
    bread_inverse = np.linalg.pinv(
        x_matrix.T @ z_matrix @ ztz_inverse @ z_matrix.T @ x_matrix
    )
    beta = bread_inverse @ x_matrix.T @ z_matrix @ ztz_inverse @ z_matrix.T @ y
    residuals = y - x_matrix @ beta

    z_weighted = z_matrix * residuals[:, None]
    score_meat = z_weighted.T @ z_weighted
    xz_ztz = x_matrix.T @ z_matrix @ ztz_inverse
    covariance = bread_inverse @ xz_ztz @ score_meat @ xz_ztz.T @ bread_inverse
    n, k = x_matrix.shape
    covariance *= n / max(n - k, 1)  # HC1 finite-sample correction

    standard_errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    exposure_index = list(x.columns).index("avg_daily_steps_k")
    estimate = float(beta[exposure_index])
    standard_error = float(standard_errors[exposure_index])
    z_statistic = estimate / standard_error
    p_value = float(2.0 * stats.norm.sf(abs(z_statistic)))
    return IVResult(
        outcome=outcome_label,
        estimate=estimate,
        standard_error=standard_error,
        ci_low=estimate - 1.96 * standard_error,
        ci_high=estimate + 1.96 * standard_error,
        p_value=p_value,
        n=n,
    )


def reduced_form_coefficient(data: pd.DataFrame, outcome: str) -> dict[str, float]:
    model, robust = ols_hc1(data[outcome], data[["distance", *CONTROLS]])
    names = model.model.exog_names
    coefficient = named_robust_value(robust, names, "distance", "params")
    standard_error = named_robust_value(robust, names, "distance", "bse")
    p_value = named_robust_value(robust, names, "distance", "pvalues")
    return {
        "coefficient": coefficient,
        "standard_error": standard_error,
        "p_value": p_value,
    }


def iv_results_frame(results: Sequence[IVResult], analysis: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "analysis": analysis,
                "outcome": result.outcome,
                "effect_per_1000_steps_day": result.estimate,
                "hc1_standard_error": result.standard_error,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "p_value": result.p_value,
                "n": result.n,
            }
            for result in results
        ]
    )


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    n = table.to_numpy().sum()
    denominator = max(min(table.shape) - 1, 1)
    return float(math.sqrt((chi2 / n) / denominator))


def covariate_balance(data: pd.DataFrame) -> pd.DataFrame:
    """Diagnose measured-covariate balance across instrument levels.

    Categorical covariates are compared with omnibus Pearson chi-square tests
    and summarized with Cramer's V. Continuous covariates are compared with
    one-way ANOVA and summarized with eta-squared. These diagnostics assess
    measured balance only; they do not test or prove the IV independence
    assumption with respect to unmeasured factors.
    """
    levels = sorted(data["distance"].unique())
    rows: list[dict[str, object]] = []
    for variable in CONTROLS:
        row: dict[str, object] = {"variable": variable}
        if variable in CATEGORICAL_BALANCE_VARIABLES:
            table = pd.crosstab(data[variable], data["distance"])
            test = stats.chi2_contingency(table, correction=False)
            row.update(
                {
                    "type": "categorical",
                    "omnibus_p_value": float(test.pvalue),
                    "effect_size": cramers_v(table),
                    "effect_size_name": "Cramer's V",
                }
            )
            for level in levels:
                counts = (
                    data.loc[data["distance"] == level, variable]
                    .value_counts()
                    .sort_index()
                )
                row[f"distance_{level}"] = "; ".join(
                    f"{category}: {count}" for category, count in counts.items()
                )
        else:
            groups = [
                data.loc[data["distance"] == level, variable].astype(float)
                for level in levels
            ]
            test = stats.f_oneway(*groups)
            grand_mean = data[variable].mean()
            between = sum(
                len(group) * (group.mean() - grand_mean) ** 2 for group in groups
            )
            total = float(((data[variable] - grand_mean) ** 2).sum())
            row.update(
                {
                    "type": "continuous",
                    "omnibus_p_value": float(test.pvalue),
                    "effect_size": float(between / total) if total else 0.0,
                    "effect_size_name": "eta-squared",
                }
            )
            for level, group in zip(levels, groups):
                row[f"distance_{level}"] = (
                    f"{group.mean():.3f} ({group.std(ddof=1):.3f})"
                )
        rows.append(row)
    return pd.DataFrame(rows)


def table_s4_frame(balance: pd.DataFrame) -> pd.DataFrame:
    """Return the publication-facing five-column version of Table S4.

    The function formats aggregate diagnostics only. It does not expose
    participant-level values or distance-specific cell counts.
    """
    table = balance[
        ["variable", "type", "omnibus_p_value", "effect_size_name", "effect_size"]
    ].copy()
    table["Covariate"] = table["variable"].map(BALANCE_DISPLAY_NAMES)
    table["Test"] = table["type"].map(
        {"categorical": "Chi-square", "continuous": "One-way ANOVA"}
    )
    table["P value"] = table["omnibus_p_value"].map(format_p)
    table["Effect-size metric"] = table["effect_size_name"]
    table["Effect size"] = table["effect_size"].map(lambda value: f"{value:.3f}")
    return table[["Covariate", "Test", "P value", "Effect-size metric", "Effect size"]]


def distance_summary(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby("distance", as_index=False)
        .agg(
            n=("distance", "size"),
            dormitories=("dormitory", "nunique"),
            mean_steps_day=("avg_daily_steps_k", lambda values: values.mean() * 1000.0),
            sd_steps_day=(
                "avg_daily_steps_k",
                lambda values: values.std(ddof=1) * 1000.0,
            ),
            mean_phq9=("phq9", "mean"),
            mean_gad7=("gad7", "mean"),
        )
        .sort_values("distance")
    )


def exclusion_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    fractions = [-0.50, -0.25, 0.00, 0.25, 0.50, 0.75, 1.00]
    rows: list[dict[str, object]] = []
    for label, outcome in OUTCOMES.items():
        reduced_form = reduced_form_coefficient(data, outcome)
        for fraction in fractions:
            direct_effect = fraction * reduced_form["coefficient"]
            result = iv_2sls_hc1(
                data,
                outcome_column=outcome,
                outcome_label=label,
                direct_effect_per_km=direct_effect,
            )
            rows.append(
                {
                    "outcome": label,
                    "assumed_direct_effect_fraction_of_reduced_form": fraction,
                    "assumed_direct_effect_points_per_km": direct_effect,
                    "effect_per_1000_steps_day": result.estimate,
                    "hc1_standard_error": result.standard_error,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                    "p_value": result.p_value,
                    "n": result.n,
                }
            )
    return pd.DataFrame(rows)


def format_p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def write_report(
    output_path: Path,
    metadata: dict[str, object],
    first_stage: dict[str, float | int],
    main_results: pd.DataFrame,
    sparse_results: pd.DataFrame,
    balance: pd.DataFrame,
) -> None:
    distance_levels = metadata["distance_levels"]
    sparse_levels = [
        level for level, count in distance_levels.items() if int(count) < 10
    ]
    significant_balance = balance.loc[
        balance["omnibus_p_value"] < 0.05, "variable"
    ].tolist()
    lines = [
        "# Instrumental-variable analysis report",
        "",
        "## Reproducibility",
        "",
        f"- Input file: `{metadata['input_file']}`",
        f"- SHA-256: `{metadata['input_sha256']}`",
        f"- Analysis sample: {metadata['analysis_rows']} participants",
        f"- Distance-level counts: {json.dumps(distance_levels, ensure_ascii=False)}",
        "",
        "## First-stage diagnostics",
        "",
        (
            "Dormitory distance was associated with average daily steps "
            f"(coefficient = {first_stage['distance_coefficient_per_km']:.3f} thousand "
            f"steps/day per km, HC1 SE = {first_stage['hc1_standard_error']:.3f}, "
            f"95% CI {first_stage['ci_low']:.3f} to {first_stage['ci_high']:.3f}, "
            f"P = {format_p(float(first_stage['p_value']))})."
        ),
        (
            f"The excluded-instrument F statistic was {first_stage['excluded_instrument_f_conventional']:.2f} "
            f"under the conventional covariance and {first_stage['excluded_instrument_f_hc1']:.2f} "
            f"with HC1 robust inference. The partial R-squared was "
            f"{first_stage['partial_r_squared']:.4f}."
        ),
        (
            f"The overall first-stage model F statistic was {first_stage['overall_model_f']:.2f}; "
            "this is not the excluded-instrument F statistic and should not be reported as the weak-instrument test."
        ),
        "",
        "## Main 2SLS estimates",
        "",
    ]
    for _, row in main_results.iterrows():
        lines.append(
            f"- {row['outcome']}: beta = {row['effect_per_1000_steps_day']:.3f} points per "
            f"1,000 steps/day (HC1 SE = {row['hc1_standard_error']:.3f}, "
            f"95% CI {row['ci_low']:.3f} to {row['ci_high']:.3f}, "
            f"P = {format_p(row['p_value'])})."
        )
    lines.extend(
        [
            "",
            "## Minimum reviewer-requested checks",
            "",
            (
                "Baseline covariates showing an omnibus difference across distance levels at P < 0.05: "
                + (", ".join(significant_balance) if significant_balance else "none")
                + ". These observed differences should be described as adjusted covariate imbalance, not as proof of independence."
            ),
            (
                "Sparse distance levels (<10 participants): "
                + (", ".join(sparse_levels) if sparse_levels else "none")
                + ". The sparse-level sensitivity results are reported separately."
            ),
            "The exclusion-restriction grid is illustrative: it shows how the 2SLS estimate changes when a specified fraction of the adjusted distance-outcome association is allowed to be direct rather than mediated by steps.",
            "The PHQ-8 sensitivity removes the PHQ-9 sleep item. It does not measure sleep duration and cannot rule out unmeasured commuting stress or leisure-time pathways.",
            "",
            "## Sparse-level sensitivity",
            "",
        ]
    )
    for _, row in sparse_results.iterrows():
        lines.append(
            f"- {row['outcome']}: beta = {row['effect_per_1000_steps_day']:.3f}, "
            f"95% CI {row['ci_low']:.3f} to {row['ci_high']:.3f}, P = {format_p(row['p_value'])}."
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data, metadata = prepare_data(data_path)
    first_stage = first_stage_diagnostics(data)
    main_results = iv_results_frame(
        [iv_2sls_hc1(data, outcome, label) for label, outcome in OUTCOMES.items()],
        analysis="Primary 2SLS (HC1)",
    )

    level_counts = data["distance"].value_counts()
    retained_levels = level_counts[
        level_counts >= args.minimum_distance_group_size
    ].index
    sparse_data = data[data["distance"].isin(retained_levels)].copy()
    sparse_results = iv_results_frame(
        [
            iv_2sls_hc1(sparse_data, outcome, label)
            for label, outcome in OUTCOMES.items()
        ],
        analysis=f"Exclude distance groups with n < {args.minimum_distance_group_size}",
    )

    phq8_result = iv_results_frame(
        [iv_2sls_hc1(data, "phq8_no_sleep_item", "PHQ-8 without sleep item")],
        analysis="Sleep-item sensitivity",
    )
    sensitivity_results = pd.concat([sparse_results, phq8_result], ignore_index=True)
    balance = covariate_balance(data)
    table_s4 = table_s4_frame(balance)
    distances = distance_summary(data)
    exclusion = exclusion_sensitivity(data)

    pd.DataFrame([first_stage]).to_csv(
        output_dir / "first_stage_diagnostics.csv", index=False
    )
    main_results.to_csv(output_dir / "main_iv_results.csv", index=False)
    balance.to_csv(output_dir / "covariate_balance.csv", index=False)
    table_s4.to_csv(output_dir / "table_s4_covariate_balance.csv", index=False)
    distances.to_csv(output_dir / "distance_summary.csv", index=False)
    sensitivity_results.to_csv(output_dir / "robustness_results.csv", index=False)
    exclusion.to_csv(output_dir / "exclusion_restriction_sensitivity.csv", index=False)
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(
        output_dir / "analysis_report.md",
        metadata,
        first_stage,
        main_results,
        sparse_results,
        balance,
    )

    print(f"Analysis complete. Aggregate results written to: {output_dir}")
    print(
        "Excluded-instrument F (conventional / HC1): "
        f"{first_stage['excluded_instrument_f_conventional']:.2f} / "
        f"{first_stage['excluded_instrument_f_hc1']:.2f}"
    )
    for _, row in main_results.iterrows():
        print(
            f"{row['outcome']}: beta={row['effect_per_1000_steps_day']:.3f}, "
            f"95% CI [{row['ci_low']:.3f}, {row['ci_high']:.3f}], "
            f"p={row['p_value']:.3f}"
        )


if __name__ == "__main__":
    main()
