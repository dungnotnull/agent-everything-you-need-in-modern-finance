import time

import pandas as pd
import pytest

from data.validation.quality import DataValidationError, QualityValidator


def test_detect_missing_data() -> None:
    # Under limit (should pass and ffill)
    df = pd.DataFrame({"close": [10.0, None, 12.0]})
    cleaned_df = QualityValidator.detect_missing_data(df, max_allowed_missing_pct=0.35)
    assert cleaned_df["close"].iloc[1] == 10.0  # forward filled
    assert cleaned_df.isnull().sum().sum() == 0

    # Over limit (should raise DataValidationError)
    df_bad = pd.DataFrame({"close": [10.0, None, None]})
    with pytest.raises(DataValidationError):
        QualityValidator.detect_missing_data(df_bad, max_allowed_missing_pct=0.20)


def test_check_feed_freshness() -> None:
    curr = time.time()
    # Fresh feed (under 300s)
    assert QualityValidator.check_feed_freshness(curr - 50, curr) is True
    
    # Stale feed
    with pytest.raises(DataValidationError):
        QualityValidator.check_feed_freshness(curr - 400, curr)


def test_protect_lookahead_leakage() -> None:
    # No leak
    feature_times = pd.Series([pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-02")])
    target_times = pd.Series([pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-03")])
    assert QualityValidator.protect_lookahead_leakage(feature_times, target_times) is True

    # Leak detected
    leak_feature = pd.Series([pd.Timestamp("2026-06-02"), pd.Timestamp("2026-06-04")])
    with pytest.raises(DataValidationError):
        QualityValidator.protect_lookahead_leakage(leak_feature, target_times)


def test_protect_survivorship_bias() -> None:
    constituents = {
        pd.Timestamp("2026-01-01"): ["AAPL", "MSFT"],
        pd.Timestamp("2026-06-01"): ["AAPL", "MSFT", "NVDA"]
    }

    # Active member (pass)
    assert QualityValidator.protect_survivorship_bias(
        "AAPL", pd.Timestamp("2026-03-01"), constituents
    ) is True

    assert QualityValidator.protect_survivorship_bias(
        "NVDA", pd.Timestamp("2026-06-02"), constituents
    ) is True

    # Non-member backtest on older date (fail)
    with pytest.raises(DataValidationError):
        QualityValidator.protect_survivorship_bias(
            "NVDA", pd.Timestamp("2026-03-01"), constituents
        )
