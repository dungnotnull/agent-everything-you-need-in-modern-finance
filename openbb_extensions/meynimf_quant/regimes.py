"""
MEYNIMF Hidden Markov Model (HMM) Regime Detection Engine.
Calculates state transition paths and solves market regimes (Viterbi decoding).
"""

import numpy as np


class MarketRegimeHMM:
    """
    Implements a Gaussian Hidden Markov Model for detecting structural market regimes.
    Regime mappings: 0 -> Trending, 1 -> Mean-Reverting, 2 -> Crisis (High Volatility)
    """
    def __init__(self, n_regimes: int = 3):
        self.n_regimes = n_regimes
        # Initial state distribution (pi)
        self.pi = np.ones(n_regimes) / n_regimes
        
        # State transition probability matrix (A)
        # Higher diagonal values represent state persistence (financial sticky markets)
        self.A = np.array([
            [0.90, 0.08, 0.02],
            [0.10, 0.85, 0.05],
            [0.05, 0.15, 0.80]
        ])
        
        # Emission parameters (Means and Standard Deviations)
        self.means = np.array([0.0005, -0.0002, -0.0015])  # Daily average return
        self.stds = np.array([0.008, 0.005, 0.025])        # Volatility index

    def log_gaussian_emission(self, x: float, state: int) -> float:
        """Computes the log emission probability under state's normal distribution parameters."""
        mu = self.means[state]
        sigma = self.stds[state]
        
        exponent = -0.5 * ((x - mu) / sigma) ** 2
        log_prob = -np.log(sigma * np.sqrt(2 * np.pi)) + exponent
        return float(log_prob)

    def decode_regimes(self, returns: np.ndarray) -> list[int]:
        """
        Solves the most likely sequence of market regimes using the Viterbi decoding algorithm.
        """
        T = len(returns)
        if T == 0:
            return []

        # trellis log matrices
        viterbi_log = np.zeros((self.n_regimes, T))
        backpointer = np.zeros((self.n_regimes, T), dtype=int)

        # 1. Initialization
        for s in range(self.n_regimes):
            viterbi_log[s, 0] = np.log(self.pi[s]) + self.log_gaussian_emission(returns[0], s)

        # 2. Recursion
        for t in range(1, T):
            for s in range(self.n_regimes):
                emission = self.log_gaussian_emission(returns[t], s)
                
                # Compute best transition from previous state s' -> s
                best_log_prob = -np.inf
                best_state = 0
                
                for s_prev in range(self.n_regimes):
                    trans_log = np.log(self.A[s_prev, s] + 1e-12)
                    candidate = viterbi_log[s_prev, t-1] + trans_log
                    if candidate > best_log_prob:
                        best_log_prob = candidate
                        best_state = s_prev
                
                viterbi_log[s, t] = best_log_prob + emission
                backpointer[s, t] = best_state

        # 3. Termination
        best_path: list[int] = []
        best_last_state = int(np.argmax(viterbi_log[:, T-1]))
        best_path.append(best_last_state)

        # 4. Backtracking
        curr_state = best_last_state
        for t in range(T - 1, 0, -1):
            curr_state = int(backpointer[curr_state, t])
            best_path.insert(0, curr_state)

        return best_path
