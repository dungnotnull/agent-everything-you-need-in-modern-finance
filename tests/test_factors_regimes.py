import numpy as np
import pytest

from openbb_extensions.meynimf_quant.factors import CopulaTailRisk, FactorModel
from openbb_extensions.meynimf_quant.regimes import MarketRegimeHMM


def test_fama_french_factor_fit() -> None:
    np.random.seed(42)
    # Generate mock factor indices (N=100)
    mkt = np.random.normal(0.0005, 0.01, 100)
    smb = np.random.normal(0.0001, 0.005, 100)
    hml = np.random.normal(-0.0002, 0.006, 100)
    rmw = np.random.normal(0.0003, 0.004, 100)
    cma = np.random.normal(0.0001, 0.005, 100)
    
    # Generate asset return linear to factors + noise
    asset_excess = 0.0002 + 1.2 * mkt - 0.4 * smb + 0.3 * hml + 0.1 * rmw - 0.2 * cma + np.random.normal(0, 0.001, 100)

    fit_results = FactorModel.calculate_fama_french_5f(mkt, smb, hml, rmw, cma, asset_excess)
    
    assert abs(fit_results["beta_market"] - 1.2) < 0.1
    assert abs(fit_results["beta_smb"] - (-0.4)) < 0.1
    assert fit_results["r_squared"] > 0.90


def test_crypto_factors_fit() -> None:
    np.random.seed(42)
    mkt = np.random.normal(0.001, 0.02, 100)
    c_smb = np.random.normal(0.0002, 0.01, 100)
    c_mom = np.random.normal(0.0005, 0.015, 100)
    c_val = np.random.normal(-0.0001, 0.008, 100)
    c_net = np.random.normal(0.0004, 0.012, 100)
    
    asset_excess = 0.0005 + 1.5 * mkt + 0.8 * c_smb + 0.5 * c_mom - 0.3 * c_val + 0.6 * c_net + np.random.normal(0, 0.002, 100)

    fit_results = FactorModel.calculate_crypto_factors(mkt, c_smb, c_mom, c_val, c_net, asset_excess)
    
    assert abs(fit_results["beta_market"] - 1.5) < 0.1
    assert abs(fit_results["beta_c_net"] - 0.6) < 0.1
    assert fit_results["r_squared"] > 0.90


def test_copula_densities() -> None:
    u = np.array([0.1, 0.5, 0.9])
    v = np.array([0.15, 0.55, 0.85])
    
    # Clayton Copula
    clayton_dens = CopulaTailRisk.clayton_copula_density(u, v, theta=2.0)
    assert len(clayton_dens) == 3
    assert np.all(clayton_dens > 0)
    
    # Gumbel Copula
    gumbel_cdf = CopulaTailRisk.gumbel_copula_cdf(u, v, theta=1.5)
    assert len(gumbel_cdf) == 3
    assert np.all(gumbel_cdf >= 0) and np.all(gumbel_cdf <= 1)

    # Test error bounds
    with pytest.raises(ValueError):
        CopulaTailRisk.clayton_copula_density(u, v, theta=-0.5)
    with pytest.raises(ValueError):
        CopulaTailRisk.gumbel_copula_cdf(u, v, theta=0.8)


def test_hmm_regime_decoding() -> None:
    # Set up returns: Trending returns -> Crisis returns -> Mean reverting returns
    np.random.seed(42)
    chunk1 = np.random.normal(0.0005, 0.008, 20)  # State 0 (Trending)
    chunk2 = np.random.normal(-0.0015, 0.025, 20) # State 2 (Crisis)
    chunk3 = np.random.normal(-0.0002, 0.005, 20) # State 1 (Mean Reverting)

    returns = np.concatenate([chunk1, chunk2, chunk3])
    
    hmm = MarketRegimeHMM()
    regimes = hmm.decode_regimes(returns)
    
    assert len(regimes) == 60
    assert set(regimes).issubset({0, 1, 2})
    # The first elements are highly likely to be classified as State 0
    assert regimes[0] == 0


def test_factors_singular_matrix_error() -> None:
    # Constants produce a singular design matrix (not invertible)
    mkt = np.ones(10)
    smb = np.ones(10)
    hml = np.ones(10)
    rmw = np.ones(10)
    cma = np.ones(10)
    asset_excess = np.ones(10)

    # Fama French 5F fallback
    res_ff = FactorModel.calculate_fama_french_5f(mkt, smb, hml, rmw, cma, asset_excess)
    assert res_ff["beta_market"] == 0.0

    # Crypto Factors fallback
    res_cryp = FactorModel.calculate_crypto_factors(mkt, smb, hml, rmw, cma, asset_excess)
    assert res_cryp["beta_c_net"] == 0.0


def test_hmm_empty_sequence() -> None:
    hmm = MarketRegimeHMM()
    assert hmm.decode_regimes(np.array([])) == []
