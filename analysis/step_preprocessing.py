"""Shared preprocessing for the 14-day smartphone step-count sequence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_MINIMUM_VALID_DAYS = 11


@dataclass(frozen=True)
class StepPreprocessingResult:
    """Participant-level results of the prespecified step preprocessing."""

    average_daily_steps: pd.Series
    valid_days: pd.Series
    eligible: pd.Series


def preprocess_step_days(
    step_days: pd.DataFrame,
    *,
    minimum_valid_days: int = DEFAULT_MINIMUM_VALID_DAYS,
) -> StepPreprocessingResult:
    """Apply the manuscript's preprocessing to an ordered 14-day sequence.

    Zero and other non-positive values are treated as missing. Participants
    must have at least ``minimum_valid_days`` positive observations. Internal
    gaps are linearly interpolated in day order; leading or trailing gaps use
    the nearest observed value. The average is then calculated over all 14
    observed or imputed days.
    """
    if step_days.shape[1] != 14:
        raise ValueError(f"Expected 14 step-day columns, found {step_days.shape[1]}")
    if not 1 <= minimum_valid_days <= 14:
        raise ValueError("minimum_valid_days must be between 1 and 14")

    numeric_steps = step_days.apply(pd.to_numeric, errors="coerce")
    observed_steps = numeric_steps.where(numeric_steps.gt(0), np.nan)
    valid_days = observed_steps.notna().sum(axis=1).astype(int)
    eligible = valid_days.ge(minimum_valid_days)

    imputed_steps = observed_steps.interpolate(axis=1, limit_direction="both")
    average_daily_steps = imputed_steps.mean(axis=1)

    return StepPreprocessingResult(
        average_daily_steps=average_daily_steps,
        valid_days=valid_days,
        eligible=eligible,
    )
