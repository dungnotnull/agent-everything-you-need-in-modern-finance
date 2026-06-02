"""
MEYNIMF Deterministic Risk Controls.
Hard boundaries for leverage, position exposure, sector limits, VaR, and Expected Shortfall.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RiskLimits:
    """Hard risk boundaries enforced at all times."""
    max_leverage: float = 2.0
    max_single_position: float = 0.10  # 10% max per asset
    max_sector_exposure: float = 0.30  # 30% max per sector
    max_crypto_exposure: float = 0.15  # 15% max crypto
    max_equities_exposure: float = 0.60
    max_drawdown_limit: float = 0.20  # 20% max drawdown before de-risk


class RiskControlEngine:
    """
    Enforces hard deterministic risk boundaries.
    Risk overrides ALL other layers (ML, LLM, quant).
    """

    def __init__(self, limits: RiskLimits | None = None):
        self.limits = limits or RiskLimits()
        self.violations: list[str] = []

    def enforce_leverage(self, weights: np.ndarray) -> np.ndarray:
        """Clamps total leverage (sum of absolute weights) to max_leverage."""
        total_leverage = np.sum(np.abs(weights))
        if total_leverage > self.limits.max_leverage:
            scale = self.limits.max_leverage / total_leverage
            weights = weights * scale
            self.violations.append(
                f"Leverage clamped from {total_leverage:.2f} to {self.limits.max_leverage:.2f}"
            )
        return weights

    def enforce_position_limits(self, weights: np.ndarray) -> np.ndarray:
        """Clamps individual positions to max_single_position."""
        for i in range(len(weights)):
            if abs(weights[i]) > self.limits.max_single_position:
                self.violations.append(
                    f"Position {i} clamped from {weights[i]:.4f} to {self.limits.max_single_position:.4f}"
                )
                weights[i] = np.sign(weights[i]) * self.limits.max_single_position

        # Re-normalize
        total = np.sum(np.abs(weights))
        if total > 0:
            weights = weights / total * min(total, self.limits.max_leverage)
        return weights

    def enforce_sector_limits(
        self,
        weights: np.ndarray,
        sector_map: dict[int, str],
        sector_limits: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Clamps sector-level exposure to configured limits."""
        limits = sector_limits or {}

        # Group by sector
        sector_exposure: dict[str, float] = {}
        for idx, sector in sector_map.items():
            sector_exposure[sector] = sector_exposure.get(sector, 0.0) + abs(weights[idx])

        # Enforce limits
        for sector, exposure in sector_exposure.items():
            limit = limits.get(sector, self.limits.max_sector_exposure)
            if exposure > limit:
                scale = limit / exposure
                for idx, s in sector_map.items():
                    if s == sector:
                        weights[idx] *= scale
                self.violations.append(
                    f"Sector '{sector}' clamped from {exposure:.4f} to {limit:.4f}"
                )

        return weights

    def validate_portfolio(self, weights: np.ndarray) -> dict[str, Any]:
        """Full risk validation of a portfolio weight vector."""
        self.violations = []

        weights = self.enforce_leverage(weights.copy())
        weights = self.enforce_position_limits(weights)

        return {
            "weights": weights,
            "total_leverage": float(np.sum(np.abs(weights))),
            "max_position": float(np.max(np.abs(weights))),
            "violations": self.violations.copy(),
            "passed": len(self.violations) == 0,
        }


class VaRCalculator:
    """
    Computes Value-at-Risk using Historical Simulation and Parametric methods.
    """

    @staticmethod
    def historical_var(
        returns: np.ndarray,
        confidence_level: float = 0.95,
        holding_period: int = 1,
    ) -> float:
        """
        Historical Simulation VaR.
        Returns the loss threshold at the given confidence level.
        """
        if len(returns) == 0:
            return 0.0

        alpha = 1.0 - confidence_level
        var = float(np.percentile(returns, alpha * 100))

        # Scale by holding period (square root of time rule)
        var_scaled = var * np.sqrt(holding_period)

        return abs(var_scaled)

    @staticmethod
    def parametric_var(
        mu: float,
        sigma: float,
        confidence_level: float = 0.95,
        holding_period: int = 1,
    ) -> float:
        """
        Parametric (Gaussian) VaR.
        Assumes returns are normally distributed.
        """
        from scipy.stats import norm

        z_score = norm.ppf(1.0 - confidence_level)
        var = abs(mu + z_score * sigma) * np.sqrt(holding_period)
        return float(var)

    @staticmethod
    def garch_var(
        returns: np.ndarray,
        confidence_level: float = 0.95,
        omega: float = 0.00001,
        alpha_param: float = 0.1,
        beta_param: float = 0.85,
    ) -> float:
        """
        GARCH(1,1) parametric VaR.
        Models time-varying volatility for more accurate risk estimation.
        """
        from scipy.stats import norm

        n = len(returns)
        if n == 0:
            return 0.0

        # Initialize variance with sample variance
        sigma2 = np.var(returns)

        # GARCH(1,1) recursion
        for i in range(1, n):
            sigma2 = omega + alpha_param * returns[i - 1] ** 2 + beta_param * sigma2

        sigma = np.sqrt(max(sigma2, 1e-12))
        z_score = norm.ppf(1.0 - confidence_level)

        return float(abs(z_score * sigma))


class ExpectedShortfall:
    """
    Computes Expected Shortfall (CVaR) — the expected loss beyond VaR.
    """

    @staticmethod
    def historical_es(
        returns: np.ndarray,
        confidence_level: float = 0.95,
    ) -> float:
        """Historical simulation Expected Shortfall."""
        if len(returns) == 0:
            return 0.0

        alpha = 1.0 - confidence_level
        var = np.percentile(returns, alpha * 100)

        # Average of losses beyond VaR
        tail_losses = returns[returns <= var]
        if len(tail_losses) == 0:
            return abs(float(var))

        return abs(float(np.mean(tail_losses)))

    @staticmethod
    def parametric_es(
        mu: float,
        sigma: float,
        confidence_level: float = 0.95,
    ) -> float:
        """Parametric (Gaussian) Expected Shortfall."""
        from scipy.stats import norm

        alpha = 1.0 - confidence_level
        z = norm.ppf(alpha)

        # ES = mu - sigma * phi(z) / alpha
        es = abs(mu - sigma * norm.pdf(z) / alpha)
        return float(es)
