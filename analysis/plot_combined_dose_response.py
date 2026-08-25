"""Create a four-panel RCS and VCNet dose-response figure.

The script reads aggregate curve outputs only. It does not require or write
participant-level data. Panels a-b show RCS results and panels c-d show VCNet
results. Each panel marks only the minimum estimated by its own model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

OUTCOMES = ("PHQ-9", "GAD-7")
COLORS = {"PHQ-9": "#315A9B", "GAD-7": "#914B8B"}
BAND_COLORS = {"PHQ-9": "#B9C6DA", "GAD-7": "#D9C2D8"}


def configure_style() -> None:
    """Apply a compact publication-oriented Matplotlib style."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def _normalise_curve(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return a common plotting schema for an aggregate curve file."""
    aliases = {
        "average_daily_steps": ("average_daily_steps", "avg_daily_steps"),
        "adjusted_score": ("adjusted_score", "estimate", "fit"),
        "ci_lower": ("ci_lower", "ci_low", "lower"),
        "ci_upper": ("ci_upper", "ci_high", "upper"),
    }
    renamed: dict[str, str] = {}
    for target, candidates in aliases.items():
        source = next(
            (candidate for candidate in candidates if candidate in frame), None
        )
        if source is None:
            raise ValueError(f"{method} curve is missing a column for {target}")
        renamed[source] = target
    result = frame.rename(columns=renamed).copy()
    result = result.sort_values("average_daily_steps")
    return result.dropna(
        subset=["average_daily_steps", "adjusted_score", "ci_lower", "ci_upper"]
    )


def load_rcs_curve(path: Path, outcome: str, knot_count: int = 4) -> pd.DataFrame:
    """Load one outcome from an RCS prediction file."""
    frame = pd.read_csv(path)
    if "outcome" in frame:
        frame = frame.loc[frame["outcome"].astype(str).str.upper() == outcome.upper()]
    if "knot_count" in frame:
        frame = frame.loc[frame["knot_count"] == knot_count]
    if frame.empty:
        raise ValueError(
            f"No {outcome} {knot_count}-knot RCS rows were found in {path}"
        )
    return _normalise_curve(frame, "RCS")


def load_vcnet_curve(path: Path) -> pd.DataFrame:
    """Load one aggregate VCNet ADRF curve."""
    return _normalise_curve(pd.read_csv(path), "VCNet")


def _interpolate_curve(curve: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Interpolate an aggregate curve onto a shared display grid."""
    steps = curve["average_daily_steps"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "average_daily_steps": grid,
            "adjusted_score": np.interp(grid, steps, curve["adjusted_score"]),
            "ci_lower": np.interp(grid, steps, curve["ci_lower"]),
            "ci_upper": np.interp(grid, steps, curve["ci_upper"]),
        }
    )


def _plot_panel(
    axis: Axes,
    curve: pd.DataFrame,
    *,
    outcome: str,
    method: str,
    panel_label: str,
    minimum_steps_shown: float,
    maximum_steps: float,
    minimum_steps: float,
) -> None:
    visible = curve.loc[
        curve["average_daily_steps"].between(minimum_steps_shown, maximum_steps)
    ].copy()
    if visible.empty:
        raise ValueError(f"No {method} values fall within the displayed range")

    color = COLORS[outcome]
    axis.fill_between(
        visible["average_daily_steps"],
        visible["ci_lower"],
        visible["ci_upper"],
        color=BAND_COLORS[outcome],
        alpha=0.58,
        linewidth=0,
        label="Pointwise 95% CI",
    )
    axis.plot(
        visible["average_daily_steps"],
        visible["adjusted_score"],
        color=color,
        linewidth=1.9,
        label="Fitted curve",
    )
    axis.axvline(
        minimum_steps,
        color="#4D4D4D",
        linestyle=":",
        linewidth=1.0,
        label="Estimated minimum",
    )
    axis.text(
        minimum_steps,
        0.90,
        f"min {minimum_steps:,.0f}",
        rotation=90,
        transform=axis.get_xaxis_transform(),
        va="top",
        ha="left",
        fontsize=6.3,
        color="#4D4D4D",
    )
    axis.set_title(f"{outcome} ({method})", loc="left", fontweight="bold", pad=5)
    axis.text(
        -0.12,
        1.04,
        panel_label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
    )
    axis_lower = max(0.0, np.floor(minimum_steps_shown / 1000.0) * 1000.0)
    axis.set_xlim(axis_lower, maximum_steps)
    axis.set_xticks([3000, 6000, 9000, 12000, 15000])
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value / 1000:.0f}k")
    )
    axis.set_xlabel("Average Daily Step Count", fontweight="bold")
    axis.set_ylabel(f"Adjusted {outcome} Score", fontweight="bold")
    axis.grid(color="#D7D7D7", linewidth=0.50, alpha=0.75)
    axis.tick_params(direction="out", length=3, width=0.8)
    axis.set_box_aspect(1)


def create_combined_figure(
    *,
    rcs_curves: dict[str, pd.DataFrame],
    vcnet_curves: dict[str, pd.DataFrame],
    maximum_steps: float = 15_000,
) -> Figure:
    """Build the a-b RCS and c-d VCNet comparison figure."""
    configure_style()
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.5))
    figure.subplots_adjust(
        left=0.09, right=0.99, top=0.96, bottom=0.105, hspace=0.30, wspace=0.18
    )
    shared_ranges: dict[str, tuple[float, float]] = {}
    shared_minima: dict[tuple[str, str], float] = {}
    for outcome in OUTCOMES:
        lower = max(
            float(rcs_curves[outcome]["average_daily_steps"].min()),
            float(vcnet_curves[outcome]["average_daily_steps"].min()),
        )
        upper = min(
            float(rcs_curves[outcome]["average_daily_steps"].max()),
            float(vcnet_curves[outcome]["average_daily_steps"].max()),
            maximum_steps,
        )
        if lower >= upper:
            raise ValueError(f"RCS and VCNet have no overlapping range for {outcome}")
        shared_ranges[outcome] = (lower, upper)
        for method, curves in (("RCS", rcs_curves), ("VCNet", vcnet_curves)):
            visible = curves[outcome].loc[
                curves[outcome]["average_daily_steps"].between(lower, upper)
            ]
            shared_minima[(outcome, method)] = float(
                visible.loc[visible["adjusted_score"].idxmin(), "average_daily_steps"]
            )
        grid = np.linspace(lower, upper, 240)
        rcs_curves[outcome] = _interpolate_curve(rcs_curves[outcome], grid)
        vcnet_curves[outcome] = _interpolate_curve(vcnet_curves[outcome], grid)

    panels = (
        (axes[0, 0], rcs_curves["PHQ-9"], "PHQ-9", "RCS", "a"),
        (axes[0, 1], rcs_curves["GAD-7"], "GAD-7", "RCS", "b"),
        (axes[1, 0], vcnet_curves["PHQ-9"], "PHQ-9", "VCNet", "c"),
        (axes[1, 1], vcnet_curves["GAD-7"], "GAD-7", "VCNet", "d"),
    )
    for axis, curve, outcome, method, panel_label in panels:
        lower, upper = shared_ranges[outcome]
        _plot_panel(
            axis,
            curve,
            outcome=outcome,
            method=method,
            panel_label=panel_label,
            minimum_steps_shown=lower,
            maximum_steps=upper,
            minimum_steps=shared_minima[(outcome, method)],
        )
    for column in range(2):
        paired_axes = (axes[0, column], axes[1, column])
        y_lower = min(axis.get_ylim()[0] for axis in paired_axes)
        y_upper = max(axis.get_ylim()[1] for axis in paired_axes)
        for axis in paired_axes:
            axis.set_ylim(y_lower, y_upper)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        fontsize=6.8,
        handlelength=2.5,
    )
    return figure


def save_figure(figure: Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcs-predictions", type=Path, required=True)
    parser.add_argument("--vcnet-phq9", type=Path, required=True)
    parser.add_argument("--vcnet-gad7", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--rcs-knots", type=int, default=4)
    parser.add_argument("--maximum-steps", type=float, default=15_000)
    arguments = parser.parse_args()

    rcs_curves = {
        outcome: load_rcs_curve(arguments.rcs_predictions, outcome, arguments.rcs_knots)
        for outcome in OUTCOMES
    }
    vcnet_curves = {
        "PHQ-9": load_vcnet_curve(arguments.vcnet_phq9),
        "GAD-7": load_vcnet_curve(arguments.vcnet_gad7),
    }
    figure = create_combined_figure(
        rcs_curves=rcs_curves,
        vcnet_curves=vcnet_curves,
        maximum_steps=arguments.maximum_steps,
    )
    save_figure(figure, arguments.output_stem)


if __name__ == "__main__":
    main()
