"""
MEYNIMF Conformal-Risk Dynamic Position Sizing.
Connects conformal prediction interval width directly to fractional Kelly sizing.
"""

import numpy as np

from openbb_extensions.meynimf_risk.rules import calculate_conformal_kelly


class ConformalRiskSizer:
    """
    Links the output width of Conformal Prediction intervals to
    Fractional Kelly position sizing. If conformal uncertainty expands
    (wider intervals), dynamically shrink position sizes.
    """

    def __init__(
        self,
        base_fraction: float = 0.5,
        kappa: float = 1.0,
        risk_free_rate: float = 0.02,
        max_position: float = 0.10,
    ):
        self.base_fraction = base_fraction
        self.kappa = kappa
        self.risk_free_rate = risk_free_rate
        self.max_position = max_position

    def compute_sizes(
        self,
        expected_returns: np.ndarray,
        variances: np.ndarray,
        conformal_widths: np.ndarray,
        baseline_widths: np.ndarray,
    ) -> np.ndarray:
        """
        Computes dynamic position sizes for a portfolio.

        Args:
            expected_returns: N-length vector of expected returns per asset.
            variances: N-length vector of return variances per asset.
            conformal_widths: N-length vector of current conformal interval widths.
            baseline_widths: N-length vector of historical baseline widths.

        Returns:
            N-length vector of position sizes (fraction of capital).
        """
        n = len(expected_returns)
        sizes = np.zeros(n)

        for i in range(n):
            sizes[i] = calculate_conformal_kelly(
                base_fraction=self.base_fraction,
                mu=float(expected_returns[i]),
                rf=self.risk_free_rate,
                variance=float(variances[i]),
                current_width=float(conformal_widths[i]),
                baseline_width=float(baseline_widths[i]),
                kappa=self.kappa,
            )

        # Enforce max position limit
        sizes = np.clip(sizes, -self.max_position, self.max_position)

        return sizes

    def compute_regime_adjusted_sizes(
        self,
        expected_returns: np.ndarray,
        variances: np.ndarray,
        conformal_widths: np.ndarray,
        baseline_widths: np.ndarray,
        regime: int,
    ) -> np.ndarray:
        """
        Adjusts sizes based on detected market regime.
        Regime 0 (Trending): Normal sizing
        Regime 1 (Mean-Reverting): Slightly reduced
        Regime 2 (Crisis): Heavily reduced
        """
        regime_multipliers = {0: 1.0, 1: 0.75, 2: 0.30}
        multiplier = regime_multipliers.get(regime, 0.5)

        sizes = self.compute_sizes(
            expected_returns, variances, conformal_widths, baseline_widths
        )

        return sizes * multiplier

    def sizing_report(
        self,
        asset_names: list[str],
        sizes: np.ndarray,
        conformal_widths: np.ndarray,
        baseline_widths: np.ndarray,
    ) -> dict[str, dict[str, object]]:
        """Generates a human-readable sizing report."""
        report: dict[str, dict] = {}
        for i, name in enumerate(asset_names):
            width_ratio = (
                conformal_widths[i] / baseline_widths[i]
                if baseline_widths[i] > 0
                else 1.0
            )
            report[name] = {
                "position_size": round(float(sizes[i]), 4),
                "current_width": round(float(conformal_widths[i]), 4),
                "baseline_width": round(float(baseline_widths[i]), 4),
                "width_ratio": round(float(width_ratio), 4),
                "uncertainty_level": (
                    "high" if width_ratio > 1.5
                    else "moderate" if width_ratio > 1.0
                    else "low"
                ),
            }
        return report
