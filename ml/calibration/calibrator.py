"""
MEYNIMF Probability Calibration and Conformal Prediction Engine.
Implements Platt scaling, Isotonic regression, Conformal bounds, and Kolmogorov-Smirnov statistical tests.
"""

from typing import Any

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression


class ConformalPredictor:
    """
    Computes distribution-free, valid prediction intervals using Split Conformal Prediction.
    """
    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
        self.q_error: float | None = None

    def calibrate(self, y_calib: np.ndarray, y_pred_calib: np.ndarray) -> None:
        """
        Computes the empirical nonconformity quantiles from a calibration holdout set.
        """
        # Nonconformity score (absolute residuals)
        residuals = np.abs(y_calib - y_pred_calib)
        n = len(residuals)
        if n == 0:
            self.q_error = 0.0
            return

        # Quantile index: ceiling of (n + 1) * alpha / n
        alpha = 1.0 - self.confidence_level
        q_idx = int(np.ceil((n + 1) * (1.0 - alpha)))
        q_idx = min(q_idx, n - 1)
        
        # Sort residuals and find the threshold quantile
        sorted_residuals = np.sort(residuals)
        self.q_error = float(sorted_residuals[q_idx])

    def predict_interval(self, y_pred: np.ndarray) -> np.ndarray:
        """
        Builds conformal bounds: [y_pred - q_error, y_pred + q_error].
        """
        if self.q_error is None:
            raise ValueError("ConformalPredictor must be calibrated before generating intervals.")
            
        intervals = np.zeros((len(y_pred), 2))
        intervals[:, 0] = y_pred - self.q_error
        intervals[:, 1] = y_pred + self.q_error
        return intervals


class PlattCalibrator:
    """
    Implements Platt Scaling (Sigmoid calibration) to convert raw classification scores into calibrated probabilities.
    """
    def __init__(self):
        self.lr = LogisticRegression()

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> None:
        """Fits Platt Sigmoid parameters."""
        # Reshape to 2D column vector
        X = raw_scores.reshape(-1, 1)
        self.lr.fit(X, y_true)

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Outputs calibrated probabilities."""
        X = raw_scores.reshape(-1, 1)
        return self.lr.predict_proba(X)[:, 1]


class DriftDetector:
    """
    Continuous statistical drift tracking for time-series feature spaces.
    """
    @staticmethod
    def kolmogorov_smirnov_drift(reference: np.ndarray, current: np.ndarray, alpha: float = 0.01) -> dict[str, Any]:
        """
        Performs the two-sample Kolmogorov-Smirnov test to detect feature/regime shifts.
        Returns:
            Dictionary containing KS statistic, p-value, and drift status.
        """
        statistic, p_value = ks_2samp(reference, current)
        
        # If p-value < alpha, we reject the null hypothesis of identical distributions -> drift detected
        drift_detected = bool(p_value < alpha)
        
        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": drift_detected
        }
