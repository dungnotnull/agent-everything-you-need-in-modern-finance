"""
MEYNIMF Quantitative Factor Models and Tail-Risk Copulas.
Implements Fama-French, Crypto factors, and non-linear Archimedean Copulas.
"""

from typing import Any

import numpy as np


class FactorModel:
    @staticmethod
    def calculate_fama_french_5f(
        market_premium: np.ndarray,
        smb: np.ndarray,
        hml: np.ndarray,
        rmw: np.ndarray,
        cma: np.ndarray,
        asset_excess_returns: np.ndarray
    ) -> dict[str, Any]:
        """
        Runs ordinary least squares (OLS) regression to calculate Fama-French 5-Factor exposures.
        """
        # Design matrix including intercept
        X = np.vstack([np.ones_like(market_premium), market_premium, smb, hml, rmw, cma]).T
        y = asset_excess_returns

        # OLS regression formula: beta = (X^T * X)^-1 * X^T * y
        try:
            beta = np.linalg.inv(X.T @ X) @ X.T @ y
            residuals = y - X @ beta
            r_squared = 1.0 - (np.sum(residuals**2) / np.sum((y - np.mean(y))**2))
            
            return {
                "alpha": float(beta[0]),
                "beta_market": float(beta[1]),
                "beta_smb": float(beta[2]),
                "beta_hml": float(beta[3]),
                "beta_rmw": float(beta[4]),
                "beta_cma": float(beta[5]),
                "r_squared": float(r_squared)
            }
        except np.linalg.LinAlgError:
            return {"alpha": 0.0, "beta_market": 0.0, "beta_smb": 0.0, "beta_hml": 0.0, "beta_rmw": 0.0, "beta_cma": 0.0, "r_squared": 0.0}

    @staticmethod
    def calculate_crypto_factors(
        market_premium: np.ndarray,
        c_smb: np.ndarray,
        c_mom: np.ndarray,
        c_val: np.ndarray,
        c_net: np.ndarray,
        asset_excess_returns: np.ndarray
    ) -> dict[str, Any]:
        """
        Calculates crypto-specific factor exposures (CSMB, CMOM, CVAL, CNET).
        """
        X = np.vstack([np.ones_like(market_premium), market_premium, c_smb, c_mom, c_val, c_net]).T
        y = asset_excess_returns

        try:
            beta = np.linalg.inv(X.T @ X) @ X.T @ y
            residuals = y - X @ beta
            r_squared = 1.0 - (np.sum(residuals**2) / np.sum((y - np.mean(y))**2))

            return {
                "alpha": float(beta[0]),
                "beta_market": float(beta[1]),
                "beta_c_smb": float(beta[2]),
                "beta_c_mom": float(beta[3]),
                "beta_c_val": float(beta[4]),
                "beta_c_net": float(beta[5]),
                "r_squared": float(r_squared)
            }
        except np.linalg.LinAlgError:
            return {"alpha": 0.0, "beta_market": 0.0, "beta_c_smb": 0.0, "beta_c_mom": 0.0, "beta_c_val": 0.0, "beta_c_net": 0.0, "r_squared": 0.0}


class CopulaTailRisk:
    @staticmethod
    def clayton_copula_density(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
        """
        Computes Clayton Copula density (lower-tail dependency for financial panic).
        C_density = (1 + theta) * (u*v)^(-1-theta) * (u^-theta + v^-theta - 1)^(-2 - 1/theta)
        """
        if theta <= 0:
            raise ValueError("Theta parameter for Clayton Copula must be strictly positive.")
            
        u = np.clip(u, 1e-6, 1.0 - 1e-6)
        v = np.clip(v, 1e-6, 1.0 - 1e-6)
        
        term1 = 1 + theta
        term2 = (u * v) ** (-1 - theta)
        term3 = (u**(-theta) + v**(-theta) - 1) ** (-2 - 1 / theta)
        
        return term1 * term2 * term3

    @staticmethod
    def gumbel_copula_cdf(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
        """
        Computes Gumbel Copula CDF (upper-tail dependency for extreme market bubbles).
        C(u, v) = exp(-((-ln u)^theta + (-ln v)^theta)^(1/theta))
        """
        if theta < 1:
            raise ValueError("Theta parameter for Gumbel Copula must be >= 1.")
            
        u = np.clip(u, 1e-6, 1.0)
        v = np.clip(v, 1e-6, 1.0)
        
        log_u = -np.log(u)
        log_v = -np.log(v)
        
        sum_terms = (log_u ** theta) + (log_v ** theta)
        exponent = sum_terms ** (1 / theta)
        
        return np.exp(-exponent)
