# Restricted cubic spline analysis

This module fits covariate-adjusted restricted cubic spline (RCS) models for
average daily step count and PHQ-9/GAD-7 scores.

## Specification

- Main model: four knots at the 5th, 35th, 65th, and 95th percentiles.
- Model-form sensitivity analyses: three and five knots.
- Covariates: gender, grade, weight, chronic disease, height, BMI, course load,
  and dormitory floor.
- Curves: regression-standardized marginal adjusted scores.
- Uncertainty: heteroskedasticity-robust HC3 pointwise 95% confidence intervals.
- Nonlinearity: nested-model F test comparing the RCS and adjusted linear models.

The input CSV files remain outside version control. No participant-level data
are copied to the output directory.

## Run

```bash
python -m analysis.rcs.run_analysis \
  --phq9-data /path/to/local_phq9_data.csv \
  --gad7-data /path/to/local_gad7_data.csv \
  --output-dir results/rcs
```

The command writes aggregate outputs only:

- `rcs_model_summary.csv`
- `rcs_adjusted_predictions.csv`
- `rcs_analysis_metadata.json`

The combined RCS/VCNet figure script reads `rcs_adjusted_predictions.csv`.
