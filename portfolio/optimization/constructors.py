"""
MEYNIMF Portfolio Construction Engine.
Implements Black-Litterman, Hierarchical Risk Parity, Mean-Variance, and Equal Risk Contribution.
"""

import numpy as np


class BlackLittermanOptimizer:
    """
    Combines market equilibrium returns with quantitative/LLM views to produce
    optimal posterior expected returns and weights.

    Formula:
        mu_BL = [(tau * Sigma)^-1 + P^T * Omega^-1 * P]^-1 * [(tau * Sigma)^-1 * Pi + P^T * Omega^-1 * Q]
    """

    def __init__(self, risk_aversion: float = 2.5, tau: float = 0.05):
        self.risk_aversion = risk_aversion
        self.tau = tau

    def compute_implied_returns(
        self, market_weights: np.ndarray, cov_matrix: np.ndarray
    ) -> np.ndarray:
        """Computes implied equilibrium returns: Pi = lambda * Sigma * w_mkt."""
        return self.risk_aversion * cov_matrix @ market_weights  # type: ignore[no-any-return]

    def optimize(
        self,
        cov_matrix: np.ndarray,
        market_weights: np.ndarray,
        views_P: np.ndarray,
        views_Q: np.ndarray,
        views_omega: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Runs Black-Litterman optimization.

        Args:
            cov_matrix: NxN covariance matrix of asset returns.
            market_weights: N-length market cap weights.
            views_P: KxN pick matrix linking views to assets.
            views_Q: K-length view expected return vector.
            views_omega: KxK diagonal uncertainty of views. If None, proportional to P @ (tau*Sigma) @ P^T.

        Returns:
            Dict with 'posterior_returns' and 'optimal_weights'.
        """
        len(market_weights)
        tau_sigma = self.tau * cov_matrix
        tau_sigma_inv = np.linalg.inv(tau_sigma)

        # Implied equilibrium returns
        pi = self.compute_implied_returns(market_weights, cov_matrix)

        # View uncertainty (if not provided, use proportional method)
        if views_omega is None:
            views_omega = np.diag(np.diag(views_P @ tau_sigma @ views_P.T))

        omega_inv = np.linalg.inv(views_omega)

        # Posterior precision matrix
        M = tau_sigma_inv + views_P.T @ omega_inv @ views_P

        # Posterior expected returns
        M_inv = np.linalg.inv(M)
        posterior_returns = M_inv @ (tau_sigma_inv @ pi + views_P.T @ omega_inv @ views_Q)

        # Optimal weights: w* = (lambda * Sigma)^-1 * mu_BL
        lam_sigma_inv = np.linalg.inv(self.risk_aversion * cov_matrix)
        optimal_weights = lam_sigma_inv @ posterior_returns

        # Normalize to sum to 1 (long-only constraint: clip negatives)
        optimal_weights = np.maximum(optimal_weights, 0.0)
        weight_sum = np.sum(optimal_weights)
        if weight_sum > 0:
            optimal_weights = optimal_weights / weight_sum

        return {
            "posterior_returns": posterior_returns,
            "optimal_weights": optimal_weights,
            "implied_returns": pi,
        }


class HierarchicalRiskParity:
    """
    Implements HRP based on quasi-diagonalization and recursive bisection.
    Bypasses unstable covariance matrix inversion.
    """

    @staticmethod
    def _correlation_distance(corr_matrix: np.ndarray) -> np.ndarray:
        """Computes correlation distance: d_ij = sqrt((1 - rho_ij) / 2)."""
        return np.sqrt((1 - corr_matrix) / 2.0)

    @staticmethod
    def _quasi_diag(dist_matrix: np.ndarray, n_assets: int) -> list[int]:
        """Sorts assets by hierarchical clustering order."""
        from scipy.cluster.hierarchy import (
            leaves_list,
            linkage as scipy_linkage,
        )
        from scipy.spatial.distance import squareform

        # Ensure perfect symmetry
        sym = (dist_matrix + dist_matrix.T) / 2.0
        np.fill_diagonal(sym, 0.0)
        sym = np.clip(sym, 0.0, None)

        condensed = squareform(sym, checks=False)
        Z = scipy_linkage(condensed, method="single")
        return list(leaves_list(Z))

    @staticmethod
    def _recursive_bisection(
        cov_matrix: np.ndarray,
        sorted_indices: list[int],
    ) -> np.ndarray:
        """Recursive bisection allocation on sorted covariance matrix."""
        n = len(sorted_indices)
        weights = np.ones(n)

        cluster_items = [sorted_indices]

        while cluster_items:
            new_clusters: list[list[int]] = []
            for cluster in cluster_items:
                if len(cluster) <= 1:
                    continue

                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                # Variance of each sub-cluster
                v_left = HierarchicalRiskParity._cluster_variance(cov_matrix, left)
                v_right = HierarchicalRiskParity._cluster_variance(cov_matrix, right)

                # Allocation factor
                alpha = 1.0 - v_left / (v_left + v_right) if (v_left + v_right) > 0 else 0.5

                # Apply weights
                for idx in left:
                    pos = sorted_indices.index(idx)
                    weights[pos] *= alpha
                for idx in right:
                    pos = sorted_indices.index(idx)
                    weights[pos] *= (1.0 - alpha)

                new_clusters.extend([left, right])

            cluster_items = [c for c in new_clusters if len(c) > 1]

        # Normalize
        total = np.sum(weights)
        if total > 0:
            weights = weights / total
        return weights

    @staticmethod
    def _cluster_variance(cov_matrix: np.ndarray, indices: list[int]) -> float:
        """Computes the variance of a cluster using inverse-variance portfolio."""
        sub_cov = cov_matrix[np.ix_(indices, indices)]
        diag = np.diag(sub_cov)
        diag = np.where(diag > 0, diag, 1e-8)
        inv_var = 1.0 / diag
        w = inv_var / np.sum(inv_var)
        return float(w @ sub_cov @ w)

    def optimize(self, returns: np.ndarray) -> dict[str, np.ndarray]:
        """
        Runs HRP optimization on historical return data.

        Args:
            returns: T x N matrix of historical returns (T periods, N assets).

        Returns:
            Dict with 'weights' and 'sorted_indices'.
        """
        corr = np.corrcoef(returns.T)
        cov = np.cov(returns.T)

        # Ensure valid correlation
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)

        dist = self._correlation_distance(corr)
        sorted_idx = self._quasi_diag(dist, returns.shape[1])
        weights = self._recursive_bisection(cov, sorted_idx)

        return {
            "weights": weights,
            "sorted_indices": np.array(sorted_idx),
        }


class MeanVarianceOptimizer:
    """
    Classic Markowitz Mean-Variance optimization.
    Minimizes portfolio variance for a target return.
    """

    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate

    def optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        target_return: float | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Computes minimum-variance or tangency portfolio weights.
        """
        n = len(expected_returns)
        cov_inv = np.linalg.inv(cov_matrix)
        ones = np.ones(n)

        if target_return is None:
            # Tangency (maximum Sharpe) portfolio
            excess = expected_returns - self.risk_free_rate
            raw_weights = cov_inv @ excess
        else:
            # Minimum variance for target return
            A = ones @ cov_inv @ expected_returns
            B = expected_returns @ cov_inv @ expected_returns
            C = ones @ cov_inv @ ones
            D = B * C - A * A

            lam = (B - A * target_return) / D if D != 0 else 0.0
            gamma = (C * target_return - A) / D if D != 0 else 0.0
            raw_weights = cov_inv @ (lam * ones + gamma * expected_returns)

        # Long-only normalization
        weights = np.maximum(raw_weights, 0.0)
        total = np.sum(weights)
        if total > 0:
            weights = weights / total

        portfolio_return = float(weights @ expected_returns)
        portfolio_vol = float(np.sqrt(weights @ cov_matrix @ weights))
        sharpe = (
            (portfolio_return - self.risk_free_rate) / portfolio_vol
            if portfolio_vol > 0
            else 0.0
        )

        return {
            "weights": weights,
            "portfolio_return": np.array([portfolio_return]),
            "portfolio_volatility": np.array([portfolio_vol]),
            "sharpe_ratio": np.array([sharpe]),
        }


class EqualRiskContribution:
    """
    Equal Risk Contribution (ERC) portfolio.
    Each asset contributes equally to total portfolio risk.
    """

    def optimize(
        self,
        cov_matrix: np.ndarray,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
    ) -> dict[str, np.ndarray]:
        """
        Computes ERC weights using iterative Newton-Raphson method.
        """
        n = cov_matrix.shape[0]
        weights = np.ones(n) / n

        for _ in range(max_iterations):
            port_var = weights @ cov_matrix @ weights
            port_vol = np.sqrt(port_var) if port_var > 0 else 1e-8

            # Marginal risk contribution
            marginal = cov_matrix @ weights
            risk_contrib = weights * marginal / port_vol

            # Target: each asset contributes equally
            target_rc = port_vol / n

            # Newton step
            delta = risk_contrib - target_rc
            weights = weights * (1.0 - delta / (port_vol + 1e-8))

            # Project to simplex (non-negative, sum to 1)
            weights = np.maximum(weights, 1e-10)
            weights = weights / np.sum(weights)

            if np.max(np.abs(delta)) < tolerance:
                break

        return {
            "weights": weights,
        }
