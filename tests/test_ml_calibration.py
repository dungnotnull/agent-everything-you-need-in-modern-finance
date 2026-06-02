import numpy as np
import pandas as pd

from ml.calibration.calibrator import ConformalPredictor, DriftDetector, PlattCalibrator
from ml.explainability.explainer import ModelExplainer
from ml.features.generator import FeaturesGenerator
from ml.forecasting.models import FoundationTimeSeriesModel, TabularMLForecastModel


def test_features_generation() -> None:
    dates = pd.date_range("2026-06-01", periods=30)
    ohlcv = pd.DataFrame({
        "open": np.linspace(100, 110, 30),
        "high": np.linspace(102, 112, 30),
        "low": np.linspace(98, 108, 30),
        "close": np.linspace(101, 111, 30),
        "volume": np.random.uniform(1000, 5000, 30)
    }, index=dates)

    # 1. Market Features
    df_market = FeaturesGenerator.generate_market_features(ohlcv)
    assert "returns" in df_market.columns
    assert "momentum_5d" in df_market.columns
    assert "volatility_10d" in df_market.columns
    assert df_market["returns"].iloc[0] == 0.0

    # 2. Merge Macro Features
    macro_series = pd.Series([3.1, 3.2], index=[pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-15")])
    df_macro = FeaturesGenerator.merge_macro_features(df_market, macro_series, "CPI")
    assert "CPI" in df_macro.columns
    assert df_macro["CPI"].iloc[0] == 3.1
    assert df_macro["CPI"].iloc[-1] == 3.2

    # 3. Crypto Onchain
    funding = pd.Series([0.0001] * 30, index=dates)
    oi = pd.Series([50000000.0] * 30, index=dates)
    df_crypto = FeaturesGenerator.generate_crypto_onchain_features(df_macro, funding, oi)
    assert "funding_rate" in df_crypto.columns
    assert "oi_growth_5d" in df_crypto.columns


def test_ml_forecasting_models() -> None:
    # 1. Tabular Ensemble Model
    X = np.random.normal(0, 1, (50, 4))
    y = np.random.randint(0, 2, 50)
    
    model = TabularMLForecastModel(engine_type="lightgbm")
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == 50

    # 2. Foundation Model Simulator
    history = np.array([100.0, 101.5, 100.8, 102.3, 101.9])
    chronos = FoundationTimeSeriesModel(model_name="amazon/chronos-t5-small")
    dist = chronos.predict_distribution(history, horizon=5, num_samples=50)
    
    assert len(dist["mean"]) == 5
    assert len(dist["lower_bound"]) == 5
    assert dist["upper_bound"][0] > dist["lower_bound"][0]


def test_conformal_and_platt_calibration() -> None:
    # 1. Platt Sigmoid Calibration
    np.random.seed(42)
    scores = np.random.normal(0, 1, 100)
    y_true = (scores + np.random.normal(0, 0.2, 100) > 0).astype(int)

    platt = PlattCalibrator()
    platt.fit(scores, y_true)
    calib_probs = platt.calibrate(scores)
    
    assert len(calib_probs) == 100
    assert np.all(calib_probs >= 0) and np.all(calib_probs <= 1)

    # 2. Split Conformal Prediction
    y_calib = np.array([1.2, 2.5, 3.1, 4.4, 5.0])
    y_pred_calib = np.array([1.0, 2.7, 2.9, 4.5, 4.8]) # residuals = [0.2, 0.2, 0.2, 0.1, 0.2]
    
    conformal = ConformalPredictor(confidence_level=0.80)
    conformal.calibrate(y_calib, y_pred_calib)
    
    y_test = np.array([3.0, 4.0])
    intervals = conformal.predict_interval(y_test)
    
    assert intervals.shape == (2, 2)
    assert intervals[0, 1] > y_test[0]
    assert intervals[0, 0] < y_test[0]


def test_drift_detection() -> None:
    np.random.seed(42)
    ref = np.random.normal(0.0, 1.0, 1000)
    
    # Identical (no drift)
    curr_same = np.random.normal(0.0, 1.0, 1000)
    res_same = DriftDetector.kolmogorov_smirnov_drift(ref, curr_same, alpha=0.01)
    assert res_same["drift_detected"] is False

    # Shifted (drift)
    curr_shift = np.random.normal(0.5, 1.2, 1000)
    res_shift = DriftDetector.kolmogorov_smirnov_drift(ref, curr_shift, alpha=0.01)
    assert res_shift["drift_detected"] is True


def test_model_explainability() -> None:
    feature_names = ["returns", "momentum_5d", "volatility_10d", "funding_rate"]
    sample_input = np.random.normal(0, 1, (1, 4))
    
    # SHAP
    shap_vals = ModelExplainer.calculate_shap_values(feature_names, sample_input)
    assert len(shap_vals) == 4
    assert abs(sum(shap_vals.values()) - 1.0) < 1e-5 # Normalized sum = 1.0

    # Natural language explainer
    summary = ModelExplainer.generate_natural_explanation(shap_vals, direction="bull", confidence=0.85)
    assert "BULL" in summary
    assert "85.0%" in summary
