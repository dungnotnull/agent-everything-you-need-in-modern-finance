import numpy as np
import pytest

from openbb_extensions.meynimf_risk.rules import (
    CalibrationError,
    DecisionHierarchy,
    ModelDriftError,
    calculate_conformal_kelly,
    calculate_psi,
    check_model_drift,
    validate_calibration,
)


def test_validate_calibration() -> None:
    # Under limit (pass)
    assert validate_calibration(0.03) is True
    assert validate_calibration(0.049) is True

    # Over limit (fail)
    with pytest.raises(CalibrationError):
        validate_calibration(0.05)
    with pytest.raises(CalibrationError):
        validate_calibration(0.12)


def test_calculate_psi() -> None:
    np.random.seed(42)
    reference = np.random.normal(0, 1, 1000)
    
    # Identical distribution should yield very low PSI
    current_same = np.random.normal(0, 1, 1000)
    psi_same = calculate_psi(reference, current_same)
    assert psi_same < 0.10

    # Shifted distribution should yield high PSI
    current_shifted = np.random.normal(0.8, 1.2, 1000)
    psi_shifted = calculate_psi(reference, current_shifted)
    assert psi_shifted > 0.25


def test_check_model_drift() -> None:
    assert check_model_drift(0.05) == "stable"
    assert check_model_drift(0.15) == "warning"
    
    with pytest.raises(ModelDriftError):
        check_model_drift(0.30)


def test_calculate_conformal_kelly() -> None:
    # Baseline scenario: no change in conformal width
    allocation_base = calculate_conformal_kelly(
        base_fraction=0.5,
        mu=0.08,
        rf=0.02,
        variance=0.04,
        current_width=2.0,
        baseline_width=2.0
    )
    # Raw Kelly: (0.08 - 0.02) / 0.04 = 1.5. Dynamic fraction: 0.5. Product = 0.75
    assert abs(allocation_base - 0.75) < 1e-6

    # Uncertainty increases: current width is double the baseline
    allocation_uncertain = calculate_conformal_kelly(
        base_fraction=0.5,
        mu=0.08,
        rf=0.02,
        variance=0.04,
        current_width=4.0,
        baseline_width=2.0
    )
    # Dynamic fraction: 0.5 * (2/4)^1 = 0.25. Final product: 0.25 * 1.5 = 0.375
    assert abs(allocation_uncertain - 0.375) < 1e-6

    # Uncertainty decreases: width is half the baseline. Multiplier scales up but capped at base_fraction (0.5)
    allocation_certain = calculate_conformal_kelly(
        base_fraction=0.5,
        mu=0.08,
        rf=0.02,
        variance=0.04,
        current_width=1.0,
        baseline_width=2.0
    )
    assert abs(allocation_certain - 0.75) < 1e-6


def test_decision_hierarchy() -> None:
    risk_limits = {
        "max_crypto_exposure": 0.15,
        "max_equities_exposure": 0.40
    }
    hierarchy = DecisionHierarchy(risk_limits)

    # Within limits - keep target allocation
    assert hierarchy.enforce_limits(0.10, "crypto") == 0.10
    assert hierarchy.enforce_limits(0.30, "equities") == 0.30

    # Outside limits - clamp to hard limit
    assert hierarchy.enforce_limits(0.25, "crypto") == 0.15
    assert hierarchy.enforce_limits(0.50, "equities") == 0.40


def test_calculate_conformal_kelly_invalid_inputs() -> None:
    # Zero or negative variance
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, 0.0, 2.0, 2.0) == 0.0
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, -0.01, 2.0, 2.0) == 0.0
    
    # Zero or negative current_width
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, 0.04, 0.0, 2.0) == 0.0
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, 0.04, -1.0, 2.0) == 0.0
    
    # Zero or negative baseline_width
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, 0.04, 2.0, 0.0) == 0.0
    assert calculate_conformal_kelly(0.5, 0.08, 0.02, 0.04, 2.0, -1.0) == 0.0

