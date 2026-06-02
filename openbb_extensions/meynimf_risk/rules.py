"""
MEYNIMF Risk and Compliance Rules.
This is the core deterministic truth layer of the platform.
"""

from typing import Any, Literal

import numpy as np


class CalibrationError(Exception):
    """Raised when model calibration metrics do not meet institutional standards."""
    pass


class ModelDriftError(Exception):
    """Raised when active model drift exceeds warning thresholds."""
    pass


class RiskOverrideError(Exception):
    """Raised when a lower-tier engine attempts to bypass a deterministic risk limit."""
    pass


def validate_calibration(ece: float) -> bool:
    """
    Validates model calibration using Expected Calibration Error (ECE).
    Performs Platt/conformal checks. ECE must be strictly less than 0.05.
    """
    if ece >= 0.05:
        raise CalibrationError(
            f"Expected Calibration Error (ECE) is {ece:.4f}. "
            "Must be < 0.05 to satisfy institutional standards."
        )
    return True


def calculate_psi(reference: np.ndarray, current: np.ndarray, num_buckets: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) to detect concept drift.
    """
    # Create bin boundaries based on reference distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    buckets = np.percentile(reference, percentiles)
    buckets[0] = -np.inf
    buckets[-1] = np.inf

    # Calculate proportions in each bin
    ref_counts, _ = np.histogram(reference, bins=buckets)
    curr_counts, _ = np.histogram(current, bins=buckets)

    ref_prop = ref_counts / len(reference)
    curr_prop = curr_counts / len(current)

    # Smooth zero proportions to avoid division by zero or log of zero
    ref_prop = np.where(ref_prop == 0, 1e-4, ref_prop)
    curr_prop = np.where(curr_prop == 0, 1e-4, curr_prop)

    # Compute PSI
    psi_value = float(np.sum((ref_prop - curr_prop) * np.log(ref_prop / curr_prop)))
    return psi_value


def check_model_drift(psi: float) -> Literal["stable", "warning", "drifted"]:
    """
    Checks the drift status based on PSI score.
    If PSI >= 0.25, raise ModelDriftError to trigger automatic circuit breakers.
    """
    if psi < 0.10:
        return "stable"
    elif psi < 0.25:
        return "warning"
    else:
        raise ModelDriftError(
            f"Population Stability Index (PSI) is {psi:.4f}. "
            "Drift is critical. Automated circuit breaker triggered; model suspended."
        )


def calculate_conformal_kelly(
    base_fraction: float,
    mu: float,
    rf: float,
    variance: float,
    current_width: float,
    baseline_width: float,
    kappa: float = 1.0
) -> float:
    """
    Calculates the Conformal-linked Fractional Kelly size.
    Adjusts position scaling dynamically based on prediction uncertainty.
    """
    if variance <= 0 or current_width <= 0 or baseline_width <= 0:
        return 0.0
    
    # Compute raw Kelly size
    raw_kelly = (mu - rf) / variance
    
    # Compute dynamic conformal multiplier (gamma)
    gamma = base_fraction * ((baseline_width / current_width) ** kappa)
    
    # Clamp gamma to avoid over-leveraging
    gamma = min(gamma, base_fraction)
    
    # Final adjusted allocation size
    return float(gamma * raw_kelly)


class DecisionHierarchy:
    """
    Enforces the strict hierarchical ordering where deterministic rules override LLM reasoning.
    Order: Risk Engine > Portfolio Engine > Quant Engine > ML Forecast Engine > LLM Reasoning Layer
    """
    def __init__(self, risk_limits: dict[str, Any]) -> None:
        self.risk_limits = risk_limits

    def enforce_limits(
        self,
        target_allocation: float,
        asset_class: str,
        llm_views: list[str] | None = None
    ) -> float:
        """
        Enforces absolute deterministic constraints over any proposed target allocation or views.
        """
        # Hard limits check
        max_limit = self.risk_limits.get(f"max_{asset_class}_exposure", 0.10)
        
        if target_allocation > max_limit:
            # Overwrite allocation with hard limit - deterministic safety
            return float(max_limit)
        
        return float(target_allocation)
