"""
MEYNIMF OpenBB Platform wrapper layer.
Attempts to use the real OpenBB Platform (obb) when installed,
gracefully falls back to internal data providers when unavailable.

Install OpenBB:  pip install openbb
"""

import time
from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


def _try_import_obb() -> Any:
    """Attempts to import the OpenBB Platform. Returns None if not installed."""
    try:
        import openbb  # noqa: F401
        from openbb import obb  # noqa: F401
        return obb
    except ImportError:
        return None


# Detect OpenBB availability at import time
_obb = _try_import_obb()
OPENBB_AVAILABLE = _obb is not None


class OBBject(BaseModel, Generic[T]):
    """Standardized OBBject wrapper conforming to OpenBB Core spec."""
    results: T
    provider: str
    warnings: list[str] | None = None
    metadata: dict[str, Any] = {}


class EquityData(BaseModel):
    """Standardized equity price data."""
    symbol: str
    price: float
    volume: float
    timestamp: datetime


class CryptoData(BaseModel):
    """Standardized crypto price data with on-chain metrics."""
    symbol: str
    price: float
    volume: float
    funding_rate: float | None = None
    open_interest: float | None = None
    timestamp: datetime


class EconomyData(BaseModel):
    """Standardized macroeconomic indicator data."""
    indicator: str
    value: float
    timestamp: datetime


class OpenBBWrapper:
    """
    Wraps OpenBB Platform APIs for equity, crypto, and macro data.

    When openbb is installed, delegates to real obb.* providers.
    When openbb is not installed, returns structured mock data for development/testing.
    """

    @staticmethod
    def is_openbb_available() -> bool:
        """Returns whether the real OpenBB Platform is available."""
        return OPENBB_AVAILABLE

    @staticmethod
    def get_equity_price(symbol: str, mock_price: float = 150.0) -> OBBject[EquityData]:
        """
        Fetches equity price data.
        Uses obb.equity.price when OpenBB is available, mock data otherwise.
        """
        t0 = time.time()

        if OPENBB_AVAILABLE and _obb is not None:
            try:
                result = _obb.equity.price.quote(symbol=symbol)
                data = result.to_df()
                if not data.empty:
                    row = data.iloc[0]
                    return OBBject[EquityData](
                        results=EquityData(
                            symbol=symbol.upper(),
                            price=float(row.get("last_price", row.get("close", mock_price))),
                            volume=float(row.get("volume", 0)),
                            timestamp=datetime.utcnow(),
                        ),
                        provider="openbb",
                        warnings=[],
                        metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                    )
            except Exception as e:
                return OBBject[EquityData](
                    results=EquityData(
                        symbol=symbol.upper(),
                        price=mock_price,
                        volume=1000000.0,
                        timestamp=datetime.utcnow(),
                    ),
                    provider="fallback",
                    warnings=[f"OpenBB error: {e}. Using mock data."],
                    metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                )

        # Fallback: mock data for development
        return OBBject[EquityData](
            results=EquityData(
                symbol=symbol.upper(),
                price=mock_price,
                volume=1000000.0,
                timestamp=datetime.utcnow(),
            ),
            provider="mock",
            warnings=["OpenBB not installed. Using mock data."],
            metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
        )

    @staticmethod
    def get_crypto_price(symbol: str, mock_price: float = 65000.0) -> OBBject[CryptoData]:
        """
        Fetches crypto price data with on-chain metrics.
        Uses obb.crypto.price when OpenBB is available, mock data otherwise.
        """
        t0 = time.time()

        if OPENBB_AVAILABLE and _obb is not None:
            try:
                result = _obb.crypto.price(symbol=symbol)
                data = result.to_df()
                if not data.empty:
                    row = data.iloc[0]
                    return OBBject[CryptoData](
                        results=CryptoData(
                            symbol=symbol.upper(),
                            price=float(row.get("last_price", row.get("close", mock_price))),
                            volume=float(row.get("volume", 0)),
                            funding_rate=float(row.get("funding_rate", 0.0001)),
                            open_interest=float(row.get("open_interest", 0)),
                            timestamp=datetime.utcnow(),
                        ),
                        provider="openbb",
                        warnings=[],
                        metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                    )
            except Exception as e:
                return OBBject[CryptoData](
                    results=CryptoData(
                        symbol=symbol.upper(), price=mock_price, volume=50000.0,
                        funding_rate=0.0001, open_interest=250000000.0,
                        timestamp=datetime.utcnow(),
                    ),
                    provider="fallback",
                    warnings=[f"OpenBB error: {e}. Using mock data."],
                    metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                )

        return OBBject[CryptoData](
            results=CryptoData(
                symbol=symbol.upper(), price=mock_price, volume=50000.0,
                funding_rate=0.0001, open_interest=250000000.0,
                timestamp=datetime.utcnow(),
            ),
            provider="mock",
            warnings=["OpenBB not installed. Using mock data."],
            metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
        )

    @staticmethod
    def get_macro_indicator(indicator: str, mock_value: float = 3.2) -> OBBject[EconomyData]:
        """
        Fetches macroeconomic indicators (CPI, GDP, rates).
        Uses obb.economy.indicator when OpenBB is available, mock data otherwise.
        """
        t0 = time.time()

        if OPENBB_AVAILABLE and _obb is not None:
            try:
                result = _obb.economy.indicator(indicator=indicator)
                data = result.to_df()
                if not data.empty:
                    row = data.iloc[-1]
                    return OBBject[EconomyData](
                        results=EconomyData(
                            indicator=indicator.upper(),
                            value=float(row.get("value", mock_value)),
                            timestamp=datetime.utcnow(),
                        ),
                        provider="openbb",
                        warnings=[],
                        metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                    )
            except Exception as e:
                return OBBject[EconomyData](
                    results=EconomyData(
                        indicator=indicator.upper(), value=mock_value,
                        timestamp=datetime.utcnow(),
                    ),
                    provider="fallback",
                    warnings=[f"OpenBB error: {e}. Using mock data."],
                    metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
                )

        return OBBject[EconomyData](
            results=EconomyData(
                indicator=indicator.upper(), value=mock_value,
                timestamp=datetime.utcnow(),
            ),
            provider="mock",
            warnings=["OpenBB not installed. Using mock data."],
            metadata={"latency_ms": round((time.time() - t0) * 1000, 2)},
        )
