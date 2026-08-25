import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from analysis.plot_combined_dose_response import (  # noqa: E402
    create_combined_figure,
    save_figure,
)


class CombinedDoseResponsePlotTests(unittest.TestCase):
    @staticmethod
    def curve(offset: float) -> pd.DataFrame:
        steps = np.linspace(1_000, 15_000, 40)
        score = offset + ((steps - 8_000) / 5_000) ** 2
        return pd.DataFrame(
            {
                "average_daily_steps": steps,
                "adjusted_score": score,
                "ci_lower": score - 0.2,
                "ci_upper": score + 0.2,
            }
        )

    def test_four_panels_and_exports(self) -> None:
        curves = {"PHQ-9": self.curve(3.0), "GAD-7": self.curve(2.0)}
        figure = create_combined_figure(
            rcs_curves=curves,
            vcnet_curves=curves,
        )
        self.assertEqual(len(figure.axes), 4)
        titles = [axis.get_title(loc="left") for axis in figure.axes]
        self.assertEqual(
            titles,
            ["PHQ-9 (RCS)", "GAD-7 (RCS)", "PHQ-9 (VCNet)", "GAD-7 (VCNet)"],
        )
        self.assertEqual(figure.axes[0].get_ylim(), figure.axes[2].get_ylim())
        self.assertEqual(figure.axes[1].get_ylim(), figure.axes[3].get_ylim())
        with tempfile.TemporaryDirectory() as directory:
            stem = Path(directory) / "combined"
            save_figure(figure, stem)
            for suffix in (".png", ".svg", ".pdf", ".tiff"):
                self.assertTrue(stem.with_suffix(suffix).exists())


if __name__ == "__main__":
    unittest.main()
