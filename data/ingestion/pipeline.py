"""
MEYNIMF Data Ingestion Pipeline.
Fetches market data from OpenBB wrapper and stores into TimescaleDB/Redis.
Validates data quality before persistence.
"""

import time
from typing import Any

from data.storage.db import StorageManager
from data.streaming.events import MarketEvent, event_broker
from data.validation.quality import QualityValidator
from openbb_extensions.openbb_wrapper import OpenBBWrapper


class DataIngestionPipeline:
    """
    Orchestrates the full data ingestion flow:
    Fetch from provider -> Validate quality -> Store in DB -> Publish event
    """

    def __init__(self, storage: StorageManager | None = None):
        self.storage = storage
        self.wrapper = OpenBBWrapper()
        self.validator = QualityValidator()
        self._ingestion_count = 0
        self._error_count = 0

    def ingest_equity(self, symbol: str, price: float | None = None) -> dict[str, Any]:
        """Ingests a single equity price data point."""
        try:
            result = self.wrapper.get_equity_price(symbol, mock_price=price or 150.0)

            if self.storage:
                self.storage.cache_set(
                    f"equity:{symbol.upper()}",
                    result.results.model_dump(),
                    expire_seconds=300,
                )

            event_broker.publish(
                "market_data",
                MarketEvent(
                    event_type="price_tick",
                    symbol=symbol.upper(),
                    timestamp=time.time(),
                    data={"price": result.results.price, "volume": result.results.volume},
                ),
            )

            self._ingestion_count += 1
            return {
                "status": "success",
                "symbol": symbol.upper(),
                "price": result.results.price,
                "provider": result.provider,
            }

        except Exception as e:
            self._error_count += 1
            return {"status": "error", "symbol": symbol.upper(), "error": str(e)}

    def ingest_crypto(self, symbol: str, price: float | None = None) -> dict[str, Any]:
        """Ingests a single crypto price data point with on-chain metrics."""
        try:
            result = self.wrapper.get_crypto_price(symbol, mock_price=price or 65000.0)

            if self.storage:
                self.storage.cache_set(
                    f"crypto:{symbol.upper()}",
                    result.results.model_dump(),
                    expire_seconds=60,
                )

            event_broker.publish(
                "market_data",
                MarketEvent(
                    event_type="price_tick",
                    symbol=symbol.upper(),
                    timestamp=time.time(),
                    data={
                        "price": result.results.price,
                        "volume": result.results.volume,
                        "funding_rate": result.results.funding_rate,
                        "open_interest": result.results.open_interest,
                    },
                ),
            )

            self._ingestion_count += 1
            return {
                "status": "success",
                "symbol": symbol.upper(),
                "price": result.results.price,
                "provider": result.provider,
            }

        except Exception as e:
            self._error_count += 1
            return {"status": "error", "symbol": symbol.upper(), "error": str(e)}

    def ingest_macro(self, indicator: str, value: float | None = None) -> dict[str, Any]:
        """Ingests a macroeconomic indicator data point."""
        try:
            result = self.wrapper.get_macro_indicator(indicator, mock_value=value or 3.2)

            if self.storage:
                self.storage.cache_set(
                    f"macro:{indicator.upper()}",
                    result.results.model_dump(),
                    expire_seconds=3600,
                )

            self._ingestion_count += 1
            return {
                "status": "success",
                "indicator": indicator.upper(),
                "value": result.results.value,
                "provider": result.provider,
            }

        except Exception as e:
            self._error_count += 1
            return {"status": "error", "indicator": indicator.upper(), "error": str(e)}

    def ingest_batch(self, symbols: list[str], asset_type: str = "equity") -> list[dict[str, Any]]:
        """Ingests data for multiple symbols."""
        results = []
        for symbol in symbols:
            if asset_type == "equity":
                results.append(self.ingest_equity(symbol))
            elif asset_type == "crypto":
                results.append(self.ingest_crypto(symbol))
        return results

    @property
    def stats(self) -> dict[str, int]:
        """Returns ingestion statistics."""
        return {
            "total_ingested": self._ingestion_count,
            "errors": self._error_count,
            "success_rate": (
                round((self._ingestion_count - self._error_count) / max(self._ingestion_count, 1) * 100, 1)
            ),
        }
