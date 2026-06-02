import numpy as np

from portfolio.risk.conformal_sizing import ConformalRiskSizer


def test_basic_sizing() -> None:
    sizer = ConformalRiskSizer(base_fraction=0.5, max_position=0.10)
    expected_returns = np.array([0.08, 0.06])
    variances = np.array([0.04, 0.04])
    current_widths = np.array([2.0, 2.0])
    baseline_widths = np.array([2.0, 2.0])

    sizes = sizer.compute_sizes(expected_returns, variances, current_widths, baseline_widths)
    assert len(sizes) == 2
    assert np.all(np.abs(sizes) <= 0.10 + 1e-6)


def test_uncertainty_increases_reduces_size() -> None:
    sizer = ConformalRiskSizer(base_fraction=0.5, max_position=1.0)
    expected_returns = np.array([0.08])
    variances = np.array([0.04])
    baseline = np.array([2.0])

    # Normal uncertainty
    sizes_normal = sizer.compute_sizes(expected_returns, variances, baseline, baseline)

    # Double uncertainty
    sizes_uncertain = sizer.compute_sizes(expected_returns, variances, baseline * 2, baseline)

    # Higher uncertainty should give smaller size
    assert abs(sizes_uncertain[0]) <= abs(sizes_normal[0]) + 1e-6


def test_regime_adjusted_sizes() -> None:
    sizer = ConformalRiskSizer(base_fraction=0.5, max_position=1.0)
    expected_returns = np.array([0.08, 0.06])
    variances = np.array([0.04, 0.04])
    widths = np.array([2.0, 2.0])
    baseline = np.array([2.0, 2.0])

    sizes_normal = sizer.compute_regime_adjusted_sizes(expected_returns, variances, widths, baseline, regime=0)
    sizes_crisis = sizer.compute_regime_adjusted_sizes(expected_returns, variances, widths, baseline, regime=2)

    # Crisis regime should heavily reduce sizes
    assert np.all(np.abs(sizes_crisis) <= np.abs(sizes_normal) + 1e-6)
    assert np.max(np.abs(sizes_crisis)) < np.max(np.abs(sizes_normal))


def test_max_position_clipping() -> None:
    sizer = ConformalRiskSizer(base_fraction=0.5, max_position=0.05)
    expected_returns = np.array([0.20])
    variances = np.array([0.01])
    widths = np.array([1.0])
    baseline = np.array([2.0])

    sizes = sizer.compute_sizes(expected_returns, variances, widths, baseline)
    assert abs(sizes[0]) <= 0.05 + 1e-6


def test_sizing_report() -> None:
    sizer = ConformalRiskSizer()
    names = ["AAPL", "BTC"]
    sizes = np.array([0.05, 0.03])
    current_widths = np.array([3.0, 5.0])
    baseline_widths = np.array([2.0, 2.0])

    report = sizer.sizing_report(names, sizes, current_widths, baseline_widths)
    assert "AAPL" in report
    assert "BTC" in report
    assert report["BTC"]["uncertainty_level"] == "high"
    assert report["AAPL"]["width_ratio"] == 1.5


def test_zero_variance_returns_zero() -> None:
    sizer = ConformalRiskSizer()
    sizes = sizer.compute_sizes(
        np.array([0.05]), np.array([0.0]), np.array([2.0]), np.array([2.0])
    )
    assert sizes[0] == 0.0
