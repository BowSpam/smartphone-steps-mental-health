# Smartphone-derived step counts and mental-health symptoms

This repository contains reproducible code for a study of average daily step
counts and PHQ-9/GAD-7 symptom scores. The analysis families are kept in
separate modules because they answer different questions and require different
identification assumptions.

1. **Instrumental-variable analysis (`analysis/iv`)** estimates a linear effect
   using dormitory distance as an instrument and reports instrument-strength,
   balance, robustness, and exclusion-restriction sensitivity diagnostics.
2. **Restricted cubic spline analysis (`analysis/rcs`)** provides a conventional,
   interpretable dose-response model with four knots as the main specification
   and three/five-knot model-form sensitivity analyses.
3. **VCNet dose-response analysis (`analysis/vcnet`)** estimates a flexible
   population-average dose-response function after adjustment for measured
   covariates. It uses the official plain-VCNet input contract and ADRF
   definition; optional functional targeted regularization is not used.
4. **Combined dose-response plotting (`analysis/plot_combined_dose_response.py`)**
   arranges RCS results in panels a-b and VCNet results in panels c-d. Each
   panel reports only the minimum estimated by that model.

No participant-level data, prepared matrices, trained weights, figures, or study
results are included in this repository.

## Repository structure

```text
.
├── analysis/
│   ├── iv/
│   │   └── run_analysis.py
│   ├── rcs/
│   │   └── run_analysis.py
│   └── vcnet/
│       ├── model.py
│       ├── training.py
│       ├── prepare_data.py
│       ├── run_analysis.py
│       ├── bootstrap_ci.py
│       └── plotting.py
├── tests/
│   ├── test_iv_analysis.py
│   ├── test_rcs_analysis.py
│   ├── test_combined_plot.py
│   └── test_vcnet_analysis.py
├── run_iv_analysis.py
├── run_rcs_analysis.py
├── requirements.txt
└── pyproject.toml
```

## Installation

Python 3.11 or later is recommended.

```bash
python -m pip install -r requirements.txt
```

For tests, formatting, and linting:

```bash
python -m pip install -r requirements-dev.txt
```

## Expected local input

Input CSV files must remain outside version control. Expected fields include:

- instrument: `distance` (dormitory-to-academic-building distance);
- dormitory identifier: `dormitory` (used only for group summaries, not as a
  regression covariate);
- step counts: `step_d1` through `step_d14`;
- PHQ-9 items: `PQ_1` through `PQ_9`;
- GAD-7 items: `GQ_1` through `GQ_7`;
- course-load item variables beginning with `cl_`, which are summed to derive
  the `course` covariate;
- eight covariates: `gender`, `grade`, `weight`, `height`, `BMI`, `cd`, `course`,
  and `floor` (`cd` denotes chronic disease and `floor` denotes dormitory floor).

## Instrumental-variable analysis

```bash
python -m analysis.iv.run_analysis \
  --data /path/to/local_data.csv \
  --output-dir results/iv
```

The backward-compatible `python run_iv_analysis.py ...` entry point is retained.
IV estimates rely on instrument relevance, independence, and exclusion.

## Restricted cubic spline analysis

```bash
python -m analysis.rcs.run_analysis \
  --phq9-data /path/to/local_phq9_data.csv \
  --gad7-data /path/to/local_gad7_data.csv \
  --output-dir results/rcs
```

The main RCS model uses four knots; three- and five-knot specifications assess
model-form sensitivity. The command writes aggregate predictions, model
summaries, and method metadata. See `analysis/rcs/README.md` for details.

## VCNet analysis

Prepare PHQ-9 and GAD-7 in separate ignored directories:

```bash
python -m analysis.vcnet.prepare_data --outcome phq9 --input_csv /path/to/phq_data.csv --output_dir data/processed/phq9
python -m analysis.vcnet.prepare_data --outcome gad7 --input_csv /path/to/gad_data.csv --output_dir data/processed/gad7
```

Fit official-interface plain VCNet and estimate the smooth population ADRF:

```bash
python -m analysis.vcnet.run_analysis --outcome phq9 --data-dir data/processed/phq9 --output-dir results/vcnet/phq9
python -m analysis.vcnet.run_analysis --outcome gad7 --data-dir data/processed/gad7 --output-dir results/vcnet/gad7
```

Estimate pointwise 95% percentile intervals with participant resampling and a
complete model refit in every replicate:

```bash
python -m analysis.vcnet.bootstrap_ci --outcome phq9 --data-dir data/processed/phq9 --output-dir results/vcnet/phq9_bootstrap --replicates 200 --epochs 500
```

Create the combined four-panel figure after both RCS and VCNet analyses have
written their aggregate prediction files:

```bash
python -m analysis.plot_combined_dose_response \
  --rcs-predictions results/rcs/rcs_adjusted_predictions.csv \
  --vcnet-phq9 results/vcnet/phq9_bootstrap/adrf_pointwise_ci.csv \
  --vcnet-gad7 results/vcnet/gad7_bootstrap/adrf_pointwise_ci.csv \
  --output-stem results/figures/rcs_vcnet_combined
```

The plotting command reads aggregate curve results only. For each outcome, the
two methods are restricted to their common step-count support and use an
identical vertical scale, allowing direct visual comparison. Nonlinearity P
values remain available in the RCS model output but are not printed in the figure.

VCNet keeps treatment one-dimensional, supplies covariates only to the density
network, and calculates each ADRF value as the mean of `Q(t, X_i)` over all
standardization rows at fixed `t`. The bootstrap intervals are pointwise rather
than simultaneous. VCNet interpretation relies on conditional exchangeability,
positivity, consistency, and adequate model specification.

## Tests and code quality

```bash
python -m unittest discover -s tests -v
black analysis tests run_iv_analysis.py run_rcs_analysis.py
ruff check analysis tests run_iv_analysis.py run_rcs_analysis.py
```

## Reproducibility and privacy

- `data/`, `dataset/`, `results/`, model weights, arrays, and figures are ignored.
- Do not commit participant-level records or derived individual-level matrices.
- Seeds and method metadata are written with generated RCS and VCNet results.
- Generated outputs are aggregate research artifacts and remain untracked.

## Method sources

VCNet follows the public code accompanying Nie et al., *VCNet and Functional
Targeted Regularization for Learning Causal Effects of Continuous Treatments*
(ICLR 2021):

- <https://github.com/lushleaf/varying-coefficient-net-with-functional-tr>
- <https://openreview.net/forum?id=RmB-88r9dL>
