import numpy as np

from portfolio.optimization.constructors import (
    BlackLittermanOptimizer,
    EqualRiskContribution,
    HierarchicalRiskParity,
    MeanVarianceOptimizer,
)


def _make_cov_matrix(n: int = 4) -> np.ndarray:
    """Creates a valid positive-definite covariance matrix."""
    np.random.seed(42)
    A = np.random.randn(n, n) * 0.01
    return A @ A.T + np.eye(n) * 0.001


def test_black_litterman_basic() -> None:
    bl = BlackLittermanOptimizer(risk_aversion=2.5, tau=0.05)
    cov = _make_cov_matrix(3)
    mkt_weights = np.array([0.5, 0.3, 0.2])

    # One view: asset 0 outperforms by 5%
    P = np.array([[1, 0, 0]])
    Q = np.array([0.05])

    result = bl.optimize(cov, mkt_weights, P, Q)

    assert len(result["posterior_returns"]) == 3
    assert len(result["optimal_weights"]) == 3
    assert abs(np.sum(result["optimal_weights"]) - 1.0) < 1e-6
    assert np.all(result["optimal_weights"] >= 0)


def test_black_litterman_no_views() -> None:
    """With no views, posterior should approximate implied returns."""
    bl = BlackLittermanOptimizer()
    cov = _make_cov_matrix(4)
    mkt_weights = np.array([0.25, 0.25, 0.25, 0.25])

    # Empty views (0 views)
    P = np.zeros((0, 4))
    Q = np.array([])

    result = bl.optimize(cov, mkt_weights, P, Q)
    assert abs(np.sum(result["optimal_weights"]) - 1.0) < 1e-6


def test_black_litterman_implied_returns() -> None:
    bl = BlackLittermanOptimizer(risk_aversion=2.5)
    cov = _make_cov_matrix(3)
    mkt_weights = np.array([0.5, 0.3, 0.2])

    pi = bl.compute_implied_returns(mkt_weights, cov)
    assert len(pi) == 3
    # Implied returns should be proportional to risk
    assert not np.allclose(pi, 0)


def test_hrp_basic() -> None:
    np.random.seed(42)
    # Create correlated returns
    base = np.random.randn(100)
    returns = np.column_stack([
        base + np.random.randn(100) * 0.1,
        base * 0.5 + np.random.randn(100) * 0.2,
        np.random.randn(100) * 0.3,
    ])

    hrp = HierarchicalRiskParity()
    result = hrp.optimize(returns)

    weights = result["weights"]
    assert len(weights) == 3
    assert abs(np.sum(weights) - 1.0) < 1e-6
    assert np.all(weights >= 0)


def test_hrp_uncorrelated_assets() -> None:
    np.random.seed(42)
    returns = np.random.randn(200, 4) * 0.01

    hrp = HierarchicalRiskParity()
    result = hrp.optimize(returns)

    assert len(result["weights"]) == 4
    assert abs(np.sum(result["weights"]) - 1.0) < 1e-6


def test_mean_variance_tangency() -> None:
    np.random.seed(42)
    cov = _make_cov_matrix(3)
    expected_returns = np.array([0.10, 0.08, 0.06])

    mvo = MeanVarianceOptimizer(risk_free_rate=0.02)
    result = mvo.optimize(expected_returns, cov)

    assert len(result["weights"]) == 3
    assert abs(np.sum(result["weights"]) - 1.0) < 1e-6
    assert result["sharpe_ratio"][0] > 0


def test_mean_variance_target_return() -> None:
    cov = _make_cov_matrix(3)
    expected_returns = np.array([0.10, 0.08, 0.06])

    mvo = MeanVarianceOptimizer(risk_free_rate=0.02)
    result = mvo.optimize(expected_returns, cov, target_return=0.08)

    assert len(result["weights"]) == 3
    assert result["portfolio_return"][0] >= 0.0


def test_erc_equal_contribution() -> None:
    cov = _make_cov_matrix(4)

    erc = EqualRiskContribution()
    result = erc.optimize(cov)

    weights = result["weights"]
    assert len(weights) == 4
    assert abs(np.sum(weights) - 1.0) < 1e-6
    assert np.all(weights > 0)


def test_erc_identity_covariance() -> None:
    """With identity covariance, ERC should give equal weights."""
    cov = np.eye(3)
    erc = EqualRiskContribution()
    result = erc.optimize(cov)

    # Weights should be approximately equal
    expected = 1.0 / 3
    for w in result["weights"]:
        assert abs(w - expected) < 0.05


def test_erc_different_volatilities() -> None:
    """Higher vol assets should get lower weights in ERC."""
    cov = np.diag([0.01, 0.04, 0.09])  # vols: 10%, 20%, 30%
    erc = EqualRiskContribution()
    result = erc.optimize(cov)

    # Lowest vol should have highest weight
    assert result["weights"][0] > result["weights"][1]
    assert result["weights"][1] > result["weights"][2]
