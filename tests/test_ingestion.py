from data.ingestion.pipeline import DataIngestionPipeline
from openbb_extensions.openbb_wrapper import OPENBB_AVAILABLE, OBBject, OpenBBWrapper


def test_openbb_avability_detection() -> None:
    """Should detect OpenBB availability (expected: not installed in test env)."""
    assert isinstance(OPENBB_AVAILABLE, bool)


def test_equity_mock_fallback() -> None:
    result = OpenBBWrapper.get_equity_price("AAPL", mock_price=180.0)
    assert result.results.symbol == "AAPL"
    assert result.results.price == 180.0
    assert result.provider in ("mock", "openbb", "fallback")


def test_crypto_mock_fallback() -> None:
    result = OpenBBWrapper.get_crypto_price("BTC", mock_price=70000.0)
    assert result.results.symbol == "BTC"
    assert result.results.price == 70000.0
    assert result.results.funding_rate is not None


def test_macro_mock_fallback() -> None:
    result = OpenBBWrapper.get_macro_indicator("CPI", mock_value=3.5)
    assert result.results.indicator == "CPI"
    assert result.results.value == 3.5


def test_obbject_schema() -> None:
    result = OpenBBWrapper.get_equity_price("TEST")
    assert isinstance(result, OBBject)
    assert result.metadata.get("latency_ms") is not None
    assert isinstance(result.warnings, list)


def test_ingestion_pipeline_equity() -> None:
    pipeline = DataIngestionPipeline()
    result = pipeline.ingest_equity("AAPL", price=175.0)
    assert result["status"] == "success"
    assert result["symbol"] == "AAPL"
    assert result["price"] == 175.0


def test_ingestion_pipeline_crypto() -> None:
    pipeline = DataIngestionPipeline()
    result = pipeline.ingest_crypto("BTC", price=68000.0)
    assert result["status"] == "success"
    assert result["symbol"] == "BTC"


def test_ingestion_pipeline_macro() -> None:
    pipeline = DataIngestionPipeline()
    result = pipeline.ingest_macro("CPI", value=3.1)
    assert result["status"] == "success"
    assert result["indicator"] == "CPI"


def test_ingestion_batch() -> None:
    pipeline = DataIngestionPipeline()
    results = pipeline.ingest_batch(["AAPL", "MSFT", "GOOG"], asset_type="equity")
    assert len(results) == 3
    assert all(r["status"] == "success" for r in results)


def test_ingestion_stats() -> None:
    pipeline = DataIngestionPipeline()
    pipeline.ingest_equity("AAPL")
    pipeline.ingest_crypto("BTC")
    stats = pipeline.stats
    assert stats["total_ingested"] == 2
    assert stats["errors"] == 0
    assert stats["success_rate"] == 100.0
