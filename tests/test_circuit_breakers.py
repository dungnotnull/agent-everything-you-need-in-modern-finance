import time

from portfolio.risk.circuit_breakers import (
    BreakerStatus,
    CircuitBreakerManager,
    ModelDriftCircuitBreaker,
    StaleFeedCircuitBreaker,
    VolatilityCircuitBreaker,
)


def test_drift_breaker_normal() -> None:
    breaker = ModelDriftCircuitBreaker(psi_threshold=0.25)
    event = breaker.check(0.05)
    assert event.status == BreakerStatus.CLOSED
    assert breaker.is_trading_allowed() is True


def test_drift_breaker_tripped() -> None:
    breaker = ModelDriftCircuitBreaker(psi_threshold=0.25)
    event = breaker.check(0.30)
    assert event.status == BreakerStatus.OPEN
    assert breaker.is_trading_allowed() is False


def test_drift_breaker_warning() -> None:
    breaker = ModelDriftCircuitBreaker(psi_threshold=0.25)
    event = breaker.check(0.22)  # 80% of threshold
    assert event.status == BreakerStatus.HALF_OPEN
    assert breaker.is_trading_allowed() is True


def test_vol_breaker_normal() -> None:
    breaker = VolatilityCircuitBreaker(vol_threshold=0.03)
    event = breaker.check(0.015, regime=0)
    assert event.status == BreakerStatus.CLOSED
    assert breaker.is_trading_allowed() is True


def test_vol_breaker_crisis_regime() -> None:
    breaker = VolatilityCircuitBreaker(vol_threshold=0.03, regime_crisis=2)
    event = breaker.check(0.01, regime=2)
    assert event.status == BreakerStatus.OPEN
    assert breaker.is_trading_allowed() is False


def test_vol_breaker_high_vol() -> None:
    breaker = VolatilityCircuitBreaker(vol_threshold=0.03)
    event = breaker.check(0.05, regime=1)
    assert event.status == BreakerStatus.HALF_OPEN


def test_feed_breaker_fresh() -> None:
    breaker = StaleFeedCircuitBreaker(max_stale_seconds=300)
    now = time.time()
    event = breaker.check(now - 10, current_time=now)
    assert event.status == BreakerStatus.CLOSED
    assert breaker.is_trading_allowed() is True


def test_feed_breaker_stale() -> None:
    breaker = StaleFeedCircuitBreaker(max_stale_seconds=300)
    now = time.time()
    event = breaker.check(now - 400, current_time=now)
    assert event.status == BreakerStatus.OPEN
    assert breaker.is_trading_allowed() is False


def test_manager_all_clear() -> None:
    mgr = CircuitBreakerManager(psi_threshold=0.25, vol_threshold=0.03, max_stale_seconds=300)
    now = time.time()
    result = mgr.check_all(
        psi=0.05,
        volatility=0.01,
        regime=0,
        feed_timestamp=now - 10,
        current_time=now,
    )
    assert result["aggregate_status"] == "CLEAR"
    assert result["trading_allowed"] is True


def test_manager_drift_suspends() -> None:
    mgr = CircuitBreakerManager(psi_threshold=0.25)
    now = time.time()
    result = mgr.check_all(
        psi=0.30,
        volatility=0.01,
        regime=0,
        feed_timestamp=now - 10,
        current_time=now,
    )
    assert result["aggregate_status"] == "SUSPENDED"
    assert result["trading_allowed"] is False


def test_manager_multiple_breakers() -> None:
    mgr = CircuitBreakerManager(psi_threshold=0.25, vol_threshold=0.03)
    now = time.time()
    result = mgr.check_all(
        psi=0.22,  # Warning
        volatility=0.05,  # High vol
        regime=1,
        feed_timestamp=now - 10,
        current_time=now,
    )
    assert result["aggregate_status"] == "CAUTION"
    assert "volatility" in result["breakers"]


def test_manager_quick_check() -> None:
    mgr = CircuitBreakerManager()
    assert mgr.is_trading_allowed() is True

    # Trip drift breaker
    mgr.drift_breaker.check(0.50)
    assert mgr.is_trading_allowed() is False
