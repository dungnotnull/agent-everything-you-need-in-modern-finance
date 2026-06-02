from openbb_extensions.openbb_wrapper import OPENBB_AVAILABLE, OpenBBWrapper


def test_openbb_wrapper_equity() -> None:
    obj = OpenBBWrapper.get_equity_price("AAPL", mock_price=175.5)
    assert obj.results.symbol == "AAPL"
    assert obj.results.price == 175.5
    assert obj.provider in ("mock", "openbb", "fallback")
    assert obj.metadata["latency_ms"] >= 0


def test_openbb_wrapper_crypto() -> None:
    obj = OpenBBWrapper.get_crypto_price("BTC", mock_price=68000.0)
    assert obj.results.symbol == "BTC"
    assert obj.results.price == 68000.0
    assert obj.results.funding_rate == 0.0001
    assert obj.provider in ("mock", "openbb", "fallback")
    assert obj.metadata["latency_ms"] >= 0


def test_openbb_wrapper_macro() -> None:
    obj = OpenBBWrapper.get_macro_indicator("CPI", mock_value=3.4)
    assert obj.results.indicator == "CPI"
    assert obj.results.value == 3.4
    assert obj.provider in ("mock", "openbb", "fallback")
    assert obj.metadata["latency_ms"] >= 0


def test_openbb_availability_flag() -> None:
    assert isinstance(OPENBB_AVAILABLE, bool)
    assert OPENBB_AVAILABLE is False  # Not installed in test env


def test_wrapper_has_warnings() -> None:
    obj = OpenBBWrapper.get_equity_price("TEST")
    assert isinstance(obj.warnings, list)
