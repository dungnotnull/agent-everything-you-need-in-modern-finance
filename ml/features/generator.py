"""
MEYNIMF ML Feature Ingestion and Engineering Layer.
Builds asset returns, momentum, cross-asset macro indicators, on-chain sentiment, and crypto-specific flows.
"""

import pandas as pd


class FeaturesGenerator:
    @staticmethod
    def generate_market_features(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates core market features: returns, momentum, rolling realized volatilities.
        """
        df = ohlcv_df.copy()
        
        # 1. Returns
        df["returns"] = df["close"].pct_change()
        
        # 2. Momentum (5-day and 20-day returns)
        df["momentum_5d"] = df["close"].pct_change(5)
        df["momentum_20d"] = df["close"].pct_change(20)
        
        # 3. Realized Volatility (rolling 10-day standard deviation)
        df["volatility_10d"] = df["returns"].rolling(window=10).std()
        
        # 4. Range volatility (high/low spread)
        df["hl_spread"] = (df["high"] - df["low"]) / df["close"]
        
        return df.fillna(0.0)

    @staticmethod
    def merge_macro_features(market_df: pd.DataFrame, macro_series: pd.Series, indicator_name: str) -> pd.DataFrame:
        """
        Merges macro indicators (e.g. CPI, Yield Spreads) into feature dataframes.
        Ensures strict forward fill to match real-time publication dates.
        """
        df = market_df.copy()
        macro_df = pd.DataFrame({indicator_name: macro_series})
        
        # Join by matching dates
        df = df.join(macro_df, how="left")
        
        # Forward fill since macro is slowly changing
        df[indicator_name] = df[indicator_name].ffill().fillna(0.0)
        return df

    @staticmethod
    def generate_crypto_onchain_features(
        market_df: pd.DataFrame,
        funding_rates: pd.Series,
        open_interest: pd.Series
    ) -> pd.DataFrame:
        """
        Integrates specialized on-chain and derivative features: funding rates, perp OI metrics.
        """
        df = market_df.copy()
        df["funding_rate"] = funding_rates.fillna(0.0)
        df["open_interest"] = open_interest.fillna(0.0)
        
        # Open Interest Momentum
        df["oi_growth_5d"] = df["open_interest"].pct_change(5).fillna(0.0)
        return df
