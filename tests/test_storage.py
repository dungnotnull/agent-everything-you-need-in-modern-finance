import json
import unittest
from datetime import datetime
from unittest.mock import MagicMock

from data.storage.db import FinancialTick, ResearchPaperEmbedding, StorageManager


class TestStorageLayer(unittest.TestCase):
    def test_timescaledb_model_fields(self) -> None:
        """Verifies table columns exist on base schemas."""
        tick = FinancialTick(
            symbol="BTC-USD",
            timestamp=datetime.utcnow(),
            price=68000.0,
            volume=5.2
        )
        self.assertEqual(tick.symbol, "BTC-USD")
        self.assertEqual(tick.price, 68000.0)

        paper = ResearchPaperEmbedding(
            doi="10.1016/j.jfe.2015.01.001",
            title="A Five-Factor Asset Pricing Model",
            text_chunk="Fama-French five-factor pricing...",
            embedding=[0.1] * 1536
        )
        self.assertEqual(paper.title, "A Five-Factor Asset Pricing Model")
        self.assertEqual(len(paper.embedding), 1536)

    def test_redis_cache_interface(self) -> None:
        """Verifies Redis caching and serialization work correctly using mocks."""
        manager = StorageManager(
            db_url="sqlite:///:memory:",
            redis_url="redis://localhost:6379/0"
        )
        # Mock Redis client
        manager.redis_client = MagicMock()
        
        # Test Cache Set
        data_to_cache = {"price": 100.5}
        manager.cache_set("test_key", data_to_cache, expire_seconds=60)
        manager.redis_client.setex.assert_called_once_with("test_key", 60, json.dumps(data_to_cache))

        # Test Cache Get
        manager.redis_client.get.return_value = json.dumps(data_to_cache)
        cached_result = manager.cache_get("test_key")
        self.assertEqual(cached_result, data_to_cache)
        manager.redis_client.get.assert_called_once_with("test_key")
