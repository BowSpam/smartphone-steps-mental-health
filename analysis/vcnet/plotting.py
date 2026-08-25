"""Publication-oriented plots for population-average VCNet curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def plot_adrf(
    curve: pd.DataFrame,
    *,
    outcome_label: str,
    output_stem: Path,
    observed_steps: np.ndarray | None = None,
    maximum_steps: float = 15_000,
) -> None:
    """Plot a smooth ADRF with an optional pointwise confidence interval."""
    configure_style()
    visible = curve["average_daily_steps"] <= maximum_steps
    shown = curve.loc[visible]
    figure, axis = plt.subplots(figsize=(3.7, 3.5), constrained_layout=True)
    if {"ci_lower", "ci_upper"}.issubset(curve.columns):
        axis.fill_between(
            shown["average_daily_steps"],
            shown["ci_lower"],
            shown["ci_upper"],
            color="#B9C6DA",
            alpha=0.65,
            linewidth=0,
            label="Pointwise 95% CI",
        )
    axis.plot(
        shown["average_daily_steps"],
        shown["adjusted_score"],
        color="#315A9B",
        linewidth=2,
        label="Official VCNet",
    )
    if observed_steps is not None:
        y_low, y_high = axis.get_ylim()
        rug_y = y_low + 0.015 * (y_high - y_low)
        axis.plot(
            observed_steps,
            np.full_like(observed_steps, rug_y),
            "|",
            color="#777777",
            alpha=0.25,
            markersize=3.5,
            markeredgewidth=0.5,
        )
    axis.set_xlim(0, maximum_steps)
    axis.set_xticks([0, 3000, 6000, 9000, 12000, 15000])
    axis.set_xticklabels(["0k", "3k", "6k", "9k", "12k", "15k"])
    axis.set_xlabel("Average daily step count")
    axis.set_ylabel(f"Adjusted {outcome_label} score")
    axis.grid(axis="y", color="#E4E4E4", linewidth=0.6)
    axis.legend(loc="best")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)
