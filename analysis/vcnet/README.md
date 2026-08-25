# Official-interface VCNet analysis

This module contains the plain VCNet analysis used to estimate the adjusted
average dose-response function (ADRF). It follows the public ICLR 2021 code's
key interface and estimand:

- treatment is one-dimensional with shape `[batch]`;
- the density network receives covariates only;
- treatment enters the varying-coefficient outcome network explicitly;
- every ADRF value is `mean_i Q(t, X_i)` at a fixed treatment value;
- optional functional targeted regularization is not used.

## Files

- `model.py`: official-interface plain VCNet architecture;
- `training.py`: shared fitting and population-standardization functions;
- `prepare_data.py`: PHQ-9/GAD-7 preprocessing;
- `run_analysis.py`: point-estimate training and ADRF export;
- `bootstrap_ci.py`: participant-level, complete-refit percentile intervals;
- `plotting.py`: smooth ADRF figures and publication exports.

## Prepare local data

Raw and processed participant-level files must remain outside version control.

```bash
python -m analysis.vcnet.prepare_data \
  --outcome phq9 \
  --input_csv /path/to/local_phq_data.csv \
  --output_dir data/processed/phq9
```

Use `--outcome gad7` and a separate output directory for GAD-7.

## Point estimate

```bash
python -m analysis.vcnet.run_analysis \
  --outcome phq9 \
  --data-dir data/processed/phq9 \
  --output-dir results/vcnet/phq9
```

This command trains one model and plots the smooth population-average ADRF. It
does not estimate a segmented breakpoint automatically: such a breakpoint is a
separate approximation, not part of the official VCNet estimator.

## Full-refit pointwise confidence intervals

```bash
python -m analysis.vcnet.bootstrap_ci \
  --outcome phq9 \
  --data-dir data/processed/phq9 \
  --output-dir results/vcnet/phq9_bootstrap \
  --replicates 200 \
  --epochs 500
```

For every replicate, the script resamples training participants, refits VCNet,
resamples the standardization participants, and recomputes the ADRF. The shaded
region is a pointwise 95% percentile confidence interval, not a simultaneous
confidence band. Increase the number of replicates for final analyses when
computationally feasible.

## Privacy

The repository intentionally contains no raw data, prepared matrices, trained
weights, bootstrap arrays, figures, or study results. The root `.gitignore`
excludes these artifacts.
