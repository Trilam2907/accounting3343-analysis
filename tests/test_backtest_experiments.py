import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_backtests


class RankingExperimentTests(unittest.TestCase):
    def setUp(self):
        size = 120
        rows = pd.DataFrame(
            {
                "Ticker": [f"T{index:03d}" for index in range(size)],
                "Sector": ["Technology"] * size,
                "STA (%)": range(size),
                "SNOA (%)": [0.0] * size,
                "Debt/Equity": [1.0] * size,
                "Current Ratio": [2.0] * size,
                "Net Share Issuance (NEQISS, %)": [-1.0] * size,
                "Operating Cash Flow / Assets (%)": range(1, size + 1),
            }
        )
        for factors in build_backtests.EXPERIMENT_FACTOR_WEIGHTS.values():
            for metric in factors:
                if metric in rows:
                    continue
                higher_is_better = build_backtests.EXPERIMENT_DIRECTIONS[metric]
                values = range(1, size + 1)
                rows[metric] = (
                    values
                    if higher_is_better
                    else range(size, 0, -1)
                )
        self.signals = rows

    def test_safety_gate_excludes_worst_tail_and_can_be_disabled(self):
        gated = build_backtests.rank_experiment_signals(self.signals)
        ungated = build_backtests.rank_experiment_signals(
            self.signals, safety_gate=False
        )

        worst = self.signals["STA (%)"].idxmax()
        self.assertFalse(gated.loc[worst, "Safety Gate"])
        self.assertFalse(gated.loc[worst, "Eligible"])
        self.assertTrue(ungated.loc[worst, "Eligible"])

    def test_buyback_overlay_applies_both_filters(self):
        selections = build_backtests.experiment_selections(self.signals)
        overlay = selections["Buyback + Cash Flow Overlay"]
        sector_median = self.signals.groupby("Sector")[
            "Operating Cash Flow / Assets (%)"
        ].transform("median")

        self.assertFalse(overlay.empty)
        self.assertTrue(
            overlay["Net Share Issuance (NEQISS, %)"].le(0).all()
        )
        self.assertTrue(
            overlay["Operating Cash Flow / Assets (%)"].gt(
                sector_median.reindex(overlay.index)
            ).all()
        )


if __name__ == "__main__":
    unittest.main()
