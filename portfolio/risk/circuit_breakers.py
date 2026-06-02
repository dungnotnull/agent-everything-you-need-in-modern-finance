"""
MEYNIMF Automated Circuit Breakers.
Suspends trading on model drift, high volatility, or stale price feeds.
"""

import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from data.streaming.events import MarketEvent, event_broker


class BreakerStatus(StrEnum):
    """Circuit breaker status."""
    CLOSED = "closed"       # Normal operation
    OPEN = "open"           # Trading suspended
    HALF_OPEN = "half_open" # Testing recovery


class BreakerEvent(BaseModel):
    """Event emitted when a circuit breaker triggers."""
    breaker_name: str
    status: BreakerStatus
    reason: str
    timestamp: float
    metadata: dict[str, Any] = {}


class ModelDriftCircuitBreaker:
    """
    Suspends trading if PSI exceeds the drift threshold.
    Integrates with the DriftDetector from ml/calibration.
    """

    def __init__(self, psi_threshold: float = 0.25):
        self.psi_threshold = psi_threshold
        self.status = BreakerStatus.CLOSED
        self.last_psi: float = 0.0

    def check(self, current_psi: float) -> BreakerEvent:
        """Checks if model drift has exceeded safe thresholds."""
        self.last_psi = current_psi

        if current_psi >= self.psi_threshold:
            self.status = BreakerStatus.OPEN
            event = BreakerEvent(
                breaker_name="model_drift",
                status=BreakerStatus.OPEN,
                reason=f"PSI {current_psi:.4f} exceeds threshold {self.psi_threshold:.4f}",
                timestamp=time.time(),
                metadata={"psi": current_psi},
            )
            # Publish to event stream
            event_broker.publish(
                "circuit_breaker",
                MarketEvent(
                    event_type="model_drift_detected",
                    symbol="PORTFOLIO",
                    timestamp=time.time(),
                    data={"psi": current_psi, "breaker": "model_drift"},
                ),
            )
            return event
        elif current_psi >= self.psi_threshold * 0.8:
            self.status = BreakerStatus.HALF_OPEN
            return BreakerEvent(
                breaker_name="model_drift",
                status=BreakerStatus.HALF_OPEN,
                reason=f"PSI {current_psi:.4f} approaching threshold",
                timestamp=time.time(),
                metadata={"psi": current_psi},
            )
        else:
            self.status = BreakerStatus.CLOSED
            return BreakerEvent(
                breaker_name="model_drift",
                status=BreakerStatus.CLOSED,
                reason="PSI within safe range",
                timestamp=time.time(),
                metadata={"psi": current_psi},
            )

    def is_trading_allowed(self) -> bool:
        """Returns whether trading is currently allowed."""
        return self.status != BreakerStatus.OPEN


class VolatilityCircuitBreaker:
    """
    De-risks the portfolio during high-volatility regimes.
    Uses HMM regime detection (regime 2 = Crisis).
    """

    def __init__(self, vol_threshold: float = 0.03, regime_crisis: int = 2):
        self.vol_threshold = vol_threshold
        self.regime_crisis = regime_crisis
        self.status = BreakerStatus.CLOSED
        self.current_regime: int = 0

    def check(self, current_volatility: float, regime: int) -> BreakerEvent:
        """Checks if volatility or regime triggers a breaker."""
        self.current_regime = regime

        if regime == self.regime_crisis:
            self.status = BreakerStatus.OPEN
            return BreakerEvent(
                breaker_name="volatility",
                status=BreakerStatus.OPEN,
                reason=f"Crisis regime detected (regime={regime})",
                timestamp=time.time(),
                metadata={"volatility": current_volatility, "regime": regime},
            )

        if current_volatility > self.vol_threshold:
            self.status = BreakerStatus.HALF_OPEN
            return BreakerEvent(
                breaker_name="volatility",
                status=BreakerStatus.HALF_OPEN,
                reason=f"Volatility {current_volatility:.4f} exceeds threshold {self.vol_threshold:.4f}",
                timestamp=time.time(),
                metadata={"volatility": current_volatility, "regime": regime},
            )

        self.status = BreakerStatus.CLOSED
        return BreakerEvent(
            breaker_name="volatility",
            status=BreakerStatus.CLOSED,
            reason="Volatility within safe range",
            timestamp=time.time(),
            metadata={"volatility": current_volatility, "regime": regime},
        )

    def is_trading_allowed(self) -> bool:
        return self.status != BreakerStatus.OPEN


class StaleFeedCircuitBreaker:
    """Halts execution when price feeds become stale."""

    def __init__(self, max_stale_seconds: int = 300):
        self.max_stale_seconds = max_stale_seconds
        self.status = BreakerStatus.CLOSED

    def check(self, feed_timestamp: float, current_time: float | None = None) -> BreakerEvent:
        """Checks if the data feed is stale."""
        now = current_time if current_time is not None else time.time()
        latency = now - feed_timestamp

        if latency > self.max_stale_seconds:
            self.status = BreakerStatus.OPEN
            return BreakerEvent(
                breaker_name="stale_feed",
                status=BreakerStatus.OPEN,
                reason=f"Feed latency {latency:.1f}s exceeds {self.max_stale_seconds}s",
                timestamp=time.time(),
                metadata={"latency": latency},
            )

        self.status = BreakerStatus.CLOSED
        return BreakerEvent(
            breaker_name="stale_feed",
            status=BreakerStatus.CLOSED,
            reason="Feed is fresh",
            timestamp=time.time(),
            metadata={"latency": latency},
        )

    def is_trading_allowed(self) -> bool:
        return self.status != BreakerStatus.OPEN


class CircuitBreakerManager:
    """
    Orchestrates all circuit breakers.
    If ANY breaker is OPEN, trading is suspended.
    """

    def __init__(
        self,
        psi_threshold: float = 0.25,
        vol_threshold: float = 0.03,
        max_stale_seconds: int = 300,
    ):
        self.drift_breaker = ModelDriftCircuitBreaker(psi_threshold=psi_threshold)
        self.vol_breaker = VolatilityCircuitBreaker(vol_threshold=vol_threshold)
        self.feed_breaker = StaleFeedCircuitBreaker(max_stale_seconds=max_stale_seconds)

    def check_all(
        self,
        psi: float,
        volatility: float,
        regime: int,
        feed_timestamp: float,
        current_time: float | None = None,
    ) -> dict[str, Any]:
        """Runs all circuit breaker checks and returns aggregate status."""
        events = [
            self.drift_breaker.check(psi),
            self.vol_breaker.check(volatility, regime),
            self.feed_breaker.check(feed_timestamp, current_time),
        ]

        any_open = any(e.status == BreakerStatus.OPEN for e in events)
        any_half = any(e.status == BreakerStatus.HALF_OPEN for e in events)

        if any_open:
            aggregate = "SUSPENDED"
        elif any_half:
            aggregate = "CAUTION"
        else:
            aggregate = "CLEAR"

        return {
            "aggregate_status": aggregate,
            "trading_allowed": not any_open,
            "breakers": {e.breaker_name: e.model_dump() for e in events},
        }

    def is_trading_allowed(self) -> bool:
        """Quick check: can we trade right now?"""
        return (
            self.drift_breaker.is_trading_allowed()
            and self.vol_breaker.is_trading_allowed()
            and self.feed_breaker.is_trading_allowed()
        )
