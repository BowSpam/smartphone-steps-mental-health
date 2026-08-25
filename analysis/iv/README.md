# Instrumental-variable analysis

`run_analysis.py` contains the linear 2SLS analysis and peer-review diagnostics.
It reads a participant-level CSV from a user-supplied path and writes aggregate
outputs only.

Run from the repository root:

```bash
python -m analysis.iv.run_analysis --data /path/to/local_data.csv --output-dir results/iv
```

The root-level `run_iv_analysis.py` is a backward-compatible wrapper for the same
implementation.

The run creates two aggregate balance files:

- `covariate_balance.csv` contains omnibus test results, effect sizes, and
  aggregate summaries by instrument level for audit purposes.
- `table_s4_covariate_balance.csv` contains the five formatted columns used in
  Supporting Information Table S4.

Categorical covariates use Pearson chi-square tests with Cramer's V. Continuous
covariates use one-way ANOVA with eta-squared. These are measured-covariate
balance diagnostics, not a statistical proof of the IV independence assumption.
