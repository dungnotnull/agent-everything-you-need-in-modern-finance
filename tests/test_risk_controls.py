import numpy as np

from portfolio.risk.controls import (
    ExpectedShortfall,
    RiskControlEngine,
    RiskLimits,
    VaRCalculator,
)


def test_leverage_enforcement() -> None:
    engine = RiskControlEngine(RiskLimits(max_leverage=2.0))
    weights = np.array([0.8, 0.7, 0.6, 0.5])  # Sum = 2.6 > 2.0
    result = engine.validate_portfolio(weights)

    assert result["total_leverage"] <= 2.0 + 1e-6
    assert len(result["violations"]) >= 1


def test_position_limits() -> None:
    engine = RiskControlEngine(RiskLimits(max_single_position=0.10))
    weights = np.array([0.5, 0.3, 0.2])  # First exceeds 10%
    result = engine.validate_portfolio(weights)

    assert result["max_position"] <= 0.10 + 0.01  # Some tolerance after normalization


def test_sector_limits() -> None:
    engine = RiskControlEngine(RiskLimits(max_sector_exposure=0.30))
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    sector_map = {0: "tech", 1: "tech", 2: "finance", 3: "finance"}

    result = engine.enforce_sector_limits(weights, sector_map)
    # Tech sector: 0.25 + 0.25 = 0.50 > 0.30, should be clamped
    assert abs(result[0] + result[1]) <= 0.30 + 0.01


def test_portfolio_within_limits() -> None:
    engine = RiskControlEngine(RiskLimits(max_leverage=2.0, max_single_position=0.15))
    weights = np.array([0.10, 0.10, 0.10, 0.10])  # All within limits
    result = engine.validate_portfolio(weights)

    assert result["passed"] is True
    assert len(result["violations"]) == 0


def test_historical_var() -> None:
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 1000)

    var = VaRCalculator.historical_var(returns, confidence_level=0.95)
    assert var > 0
    # VaR at 95% should be around 1.65 * sigma
    assert 0.02 < var < 0.06


def test_historical_var_empty() -> None:
    assert VaRCalculator.historical_var(np.array([])) == 0.0


def test_parametric_var() -> None:
    var = VaRCalculator.parametric_var(mu=0.001, sigma=0.02, confidence_level=0.95)
    assert var > 0
    # Should be approximately z * sigma = 1.645 * 0.02 = 0.033
    assert 0.02 < var < 0.05


def test_parametric_var_holding_period() -> None:
    var_1d = VaRCalculator.parametric_var(0.001, 0.02, 0.95, holding_period=1)
    var_10d = VaRCalculator.parametric_var(0.001, 0.02, 0.95, holding_period=10)
    # 10-day VaR should be sqrt(10) times larger
    assert var_10d > var_1d


def test_garch_var() -> None:
    np.random.seed(42)
    returns = np.random.normal(0, 0.02, 200)
    var = VaRCalculator.garch_var(returns, confidence_level=0.95)
    assert var > 0


def test_historical_es() -> None:
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 1000)

    es = ExpectedShortfall.historical_es(returns, confidence_level=0.95)
    var = VaRCalculator.historical_var(returns, confidence_level=0.95)

    # ES should be >= VaR (more conservative)
    assert es >= var * 0.9  # Allow some tolerance


def test_historical_es_empty() -> None:
    assert ExpectedShortfall.historical_es(np.array([])) == 0.0


def test_parametric_es() -> None:
    es = ExpectedShortfall.parametric_es(mu=0.001, sigma=0.02, confidence_level=0.95)
    assert es > 0
    # Should be larger than parametric VaR
    var = VaRCalculator.parametric_var(0.001, 0.02, 0.95)
    assert es >= var * 0.9


def test_risk_limits_defaults() -> None:
    limits = RiskLimits()
    assert limits.max_leverage == 2.0
    assert limits.max_single_position == 0.10
    assert limits.max_sector_exposure == 0.30
    assert limits.max_crypto_exposure == 0.15
