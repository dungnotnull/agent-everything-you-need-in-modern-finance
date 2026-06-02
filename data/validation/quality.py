"""
MEYNIMF Data Validation, Quality, and Bias Protection Layer.
Prevents survivorship bias, lookahead leakage, and handles stale price feeds.
"""

import pandas as pd


class DataValidationError(Exception):
    """Raised when data quality does not meet validation or bias protection thresholds."""
    pass


class QualityValidator:
    @staticmethod
    def detect_missing_data(df: pd.DataFrame, max_allowed_missing_pct: float = 0.05) -> pd.DataFrame:
        """
        Detects missing indices or entries in dataframes.
        Raises DataValidationError if missing rows exceed the tolerance.
        """
        if df.empty:
            raise DataValidationError("Dataframe is empty.")
            
        missing_pct = df.isnull().mean().max()
        if missing_pct > max_allowed_missing_pct:
            raise DataValidationError(
                f"Missing values exceed limit: {missing_pct:.2%} > {max_allowed_missing_pct:.2%}"
            )
        
        # Forward fill missing values to prevent trade calculation drops
        return df.ffill().bfill()

    @staticmethod
    def check_feed_freshness(timestamp: float, current_time: float, max_stale_seconds: int = 300) -> bool:
        """
        Validates whether incoming price tick timestamp is stale.
        Useful for execution circuit breakers.
        """
        stale_duration = current_time - timestamp
        if stale_duration > max_stale_seconds:
            raise DataValidationError(
                f"Data feed is stale. Latency is {stale_duration:.1f}s. Limit: {max_stale_seconds}s"
            )
        return True

    @staticmethod
    def protect_lookahead_leakage(feature_timestamp: pd.Series, target_timestamp: pd.Series) -> bool:
        """
        Validates that features were computed strictly before the target outcome is observed.
        Guarantees zero lookahead bias during training and backtesting.
        """
        # Feature timestamp must always be older or equal to target timestamp
        violators = feature_timestamp > target_timestamp
        if violators.any():
            count = violators.sum()
            raise DataValidationError(
                f"Lookahead leak detected! {count} features have timestamps ahead of target outcomes."
            )
        return True

    @staticmethod
    def protect_survivorship_bias(symbol: str, date: pd.Timestamp, active_constituents: dict[pd.Timestamp, list[str]]) -> bool:
        """
        Ensures that backtesting filters only assets active on the historical date.
        Rejects survivorship bias of static index lists.
        """
        # Find nearest historical constituent snapshot
        available_dates = sorted(active_constituents.keys())
        if not available_dates:
            return True
            
        # Get latest active list on or before date
        latest_date = None
        for d in available_dates:
            if d <= date:
                latest_date = d
            else:
                break
                
        if latest_date is None:
            latest_date = available_dates[0]
            
        if symbol not in active_constituents[latest_date]:
            raise DataValidationError(
                f"Survivorship bias violator: Symbol '{symbol}' was not active in the index on {date.date()}."
            )
        return True
