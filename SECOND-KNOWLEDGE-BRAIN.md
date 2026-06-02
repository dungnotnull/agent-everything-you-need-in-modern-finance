# SECOND KNOWLEDGE BRAIN (MEYNIMF)

> **Self-Improving Core Knowledge Base & Mathematical Reference for the MEYNIMF Platform.**
> *This document serves as the "second brain" of the MEYNIMF agent. It encapsulates mathematical derivations, quantitative algorithms, macro theories, and verified academic findings. It continuously updates and grows smarter over time through autonomous literature ingestion.*

---

## 👁️ The Self-Improving Paradigm

The MEYNIMF platform does not rely on static logic. It continuously enhances its cognitive accuracy and predictive capabilities by executing a closed-loop self-improving sequence:
1.  **Autonomous Scrape:** The daily research crawler fetches the latest working papers from arXiv (q-fin), SSRN, BIS, and major Federal Reserve research hubs.
2.  **Multi-Agent Extraction:** High-performance LLMs extract core math formulas, empirical conclusions, and algorithmic methods.
3.  **Contradiction & Validation Audit:** Newly scraped concepts are cross-referenced with this existing document using vector search (pgvector) to flag contradictions.
4.  **Integrative Growth:** Verified methods are appended here, and the underlying quant and ML models adapt their weights, calibration bounds, and feature networks.

---

## 🧬 Autonomous Ingestion & Multi-Agent Literature Synthesis

To prevent hallucinations and preserve absolute scientific accuracy, paper parsing is executed via a specialized multi-agent pipeline:

```mermaid
graph TD
    A[Academic Sources: arXiv, SSRN, BIS, FED] -->|Daily Scraper| B(PDF Parser & Structural Extractor)
    B --> C{Relevance Similarity Filter}
    C -->|Relevance < 0.75| D[Discard Paper]
    C -->|Relevance >= 0.75| E(Agent 1: Gemini 1.5 Flash - Context Ingestion)
    E -->|JSON Struct & Equations| F(Agent 2: Claude 3.5 Sonnet - Mathematical Critique)
    F -->|Critical Analysis| G{pgvector Contradiction Audit}
    G -->|No Contradiction| H[Generate Knowledge Markdown Patch]
    G -->|Contradiction Detected| I[Flag Contradiction & Alert User]
    H --> J[Auto-Inject into SECOND-KNOWLEDGE-BRAIN.md]
    I -->|User Manual Approval| J
    J --> K[Re-Index in pgvector Database]
```

### 1. Multi-Agent LLM Orchestration
*   **Google Gemini 1.5 Flash:** Ingests high-volume, multi-page PDFs using its 2M token context window. It acts as the parser, extracting the exact mathematical equations, tables, and raw conclusions into structured JSON schemas.
*   **Anthropic Claude 3.5 Sonnet:** Performs deep algorithmic analysis on Gemini's JSON output. It evaluates the scientific validity, translates raw formulas into Python prototypes, and creates structural updates for the Second Brain.
*   **DeepSeek-R1:** Dedicated to verifying mathematical proofs, derivation steps, and validating tail-risk formulas (e.g., Copula densities or stochastic differential equations) before they are approved for deployment.

---

## 🧮 Core Mathematical & Quantitative Foundations

---

### 📊 SECTION 1: Quantitative Factor Modeling & Pricing Engines

#### 1. Fama-French 5-Factor Asset Pricing Model
This model extends the traditional 3-factor model to explain the expected return of an asset by capturing five key systematic risk factors:

$$R_{it} - R_{ft} = \alpha_i + \beta_{i1}(R_{mt} - R_{ft}) + \beta_{i2}\text{SMB}_t + \beta_{i3}\text{HML}_t + \beta_{i4}\text{RMW}_t + \beta_{i5}\text{CMA}_t + \epsilon_{it}$$

Where:
*   $R_{it}$: Return of asset $i$ at time $t$.
*   $R_{ft}$: Risk-free rate of return.
*   $R_{mt} - R_{ft}$: Market Risk Premium.
*   $\text{SMB}$ (Small Minus Big): Size factor based on market capitalization.
*   $\text{HML}$ (High Minus Low): Value factor based on book-to-market ratio.
*   $\text{RMW}$ (Robust Minus Weak): Operating profitability factor.
*   $\text{CMA}$ (Conservative Minus Aggressive): Investment factor measuring the rate of asset growth.

#### 2. On-Chain Crypto Factor Pricing Model (MEYNIMF Extension)
Adapting asset pricing to crypto-assets, MEYNIMF introduces unique structural factors:

$$R_{crypto, t} - R_{ft} = \alpha + \beta_1(R_{market, t} - R_{ft}) + \beta_2\text{CSMB}_t + \beta_3\text{CMOM}_t + \beta_4\text{CVAL}_t + \beta_5\text{CNET}_t + \epsilon_t$$

Where:
*   $\text{CSMB}$ (Crypto Small Minus Big): Capitalization sizing factor.
*   $\text{CMOM}$ (Crypto Momentum): Price momentum based on trailing 7-day cumulative returns.
*   $\text{CVAL}$ (Crypto Value): Value factor based on the Market-Value-to-Realized-Value (MVRV) ratio or Spent Output Profit Ratio (SOPR).
*   $\text{CNET}$ (Crypto Network Growth): Network adoption factor based on Active Wallet Addresses and Gas usage growth rates.

#### 3. Tail-Risk Copula Models (New Project Improvement)
To model non-linear, tail dependencies during market crashes (which linear correlation fails to capture), we implement Bivariate Copulas. The joint distribution of two assets' return marginal distributions $U = F_1(X_1)$ and $V = F_2(X_2)$ is defined as:

$$H(X_1, X_2) = C(F_1(X_1), F_2(X_2))$$

MEYNIMF utilizes Archimedean Copulas to quantify asymmetric tail dependencies:
*   **Clayton Copula (Models lower-tail dependency, ideal for market crashes):**
    $$C_{\theta}^{Clayton}(u, v) = \left( u^{-\theta} + v^{-\theta} - 1 \right)^{-1/\theta}, \quad \theta > 0$$
*   **Gumbel Copula (Models upper-tail dependency, ideal for crypto momentum bubbles):**
    $$C_{\theta}^{Gumbel}(u, v) = \exp\left( - \left[ (-\ln u)^{\theta} + (-\ln v)^{\theta} \right]^{1/\theta} \right), \quad \theta \geq 1$$

---

### 🔄 SECTION 2: Hidden Markov Models (HMM) for Regime Detection

The market transitions through distinct regimes (Trending, Mean-Reverting, Volatile, Crisis). HMM infers these unobserved states from observed prices.

```
                    ┌──────────────┐         P(1|1)
                    │   Regime 1   ├──────────────┐
                    │ (Trending)   │◄─────────┐   │
                    └──────┬───────┘   P(1|2) │   │
                           │                  │   │
                    P(2|1) │                  │   │
                           ▼                  │   │
                    ┌──────────────┐          │   │
                    │   Regime 2   ├──────────┴───┘
                    │ (Mean-Revert)│◄─────────┐
                    └──────┬───────┘          │ P(2|2)
                           │                  │
                           └──────────────────┘
```

#### HMM Mathematical Framework:
Let $S_t \in \{1, 2, ..., K\}$ be the hidden state at time $t$. The state transition is modeled as a first-order Markov chain with Transition Probability Matrix $A$:

$$A = \{a_{ij}\}, \quad a_{ij} = P(S_t = j \mid S_{t-1} = i)$$

The observed return $X_t$ is assumed to be drawn from a conditional probability distribution (emission probability) dependent on the current hidden state $S_t$:

$$X_t \mid S_t = k \sim \mathcal{N}(\mu_k, \Sigma_k)$$

The system fits the model parameters $\{\pi, A, \mu, \Sigma\}$ using the **Baum-Welch algorithm** (an Expectation-Maximization subclass). The optimal hidden state path is solved at run-time using the **Viterbi algorithm**.

---

### 🎯 SECTION 3: Probabilistic Forecasting & Conformal Calibration

#### 1. Expected Calibration Error (ECE)
To ensure probabilistic forecasts (e.g., "80% confidence of an asset rising") match actual historical rates, we compute ECE by partitioning predictions into $M$ bins:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

Where:
*   $N$: Total number of prediction instances.
*   $B_m$: The set of samples falling in the $m$-th bin.
*   $\text{conf}(B_m)$: Mean predicted confidence score in bin $B_m$.
*   $\text{acc}(B_m)$: Observed empirical accuracy rate in bin $B_m$.

> [!IMPORTANT]
> MEYNIMF mandates that any forecasting model must achieve an **ECE < 0.05** to be approved for live paper or production trading.

#### 2. Platt Scaling (Probability Calibration)
Transforms raw model decision scores $f(x)$ into well-calibrated probabilities:

$$P(y=1 \mid x) = \frac{1}{1 + \exp(A \cdot f(x) + B)}$$

Parameters $A$ and $B$ are optimized using maximum likelihood on a dedicated validation dataset.

#### 3. Conformal Prediction (Nonparametric Intervals)
Generates prediction intervals $C(X) \subset \mathbb{R}$ that guarantee coverage of the true value $Y$ with probability $1-\alpha$ without assuming any underlying distribution:

$$P(Y \in C(X)) \geq 1 - \alpha$$

Algorithm for regression intervals:
1.  Compute nonconformity scores on a calibration dataset: $R_i = |Y_i - \hat{\mu}(X_i)|$, where $\hat{\mu}$ is the point prediction.
2.  Compute the $q$-th empirical quantile of $R$, denoted as $Q_{1-\alpha}(R)$, where $q = \frac{\lceil (n+1)(1-\alpha) \rceil}{n}$.
3.  Construct the prediction interval for a new observation $X_{n+1}$:
    $$C(X_{n+1}) = \left[ \hat{\mu}(X_{n+1}) - Q_{1-\alpha}(R), \quad \hat{\mu}(X_{n+1}) + Q_{1-\alpha}(R) \right]$$

#### 4. Active Model Drift Metrics (New Project Improvement)
To continuously monitor feature and output distribution shifts, MEYNIMF implements the **Population Stability Index (PSI)** on a sliding window:

$$\text{PSI} = \sum_{k=1}^{K} \left( P_k - Q_k \right) \times \ln\left( \frac{P_k}{Q_k} \right)$$

Where $P_k$ is the reference historical distribution proportion in bucket $k$, and $Q_k$ is the current window distribution proportion.
*   $\text{PSI} < 0.1$: No significant shift.
*   $0.1 \le \text{PSI} < 0.25$: Moderate shift; trigger log warnings.
*   $\text{PSI} \ge 0.25$: High shift; trigger a model recalibration event and execute circuit breakers.

---

### 💼 SECTION 4: Portfolio Optimization & Conformal Sizing

#### 1. The Black-Litterman Portfolio Model
Combines the neutral market capitalization-based equilibrium returns with quantitative predictor views to yield optimal expected asset returns.

The posterior expected return vector $\mu_{BL}$ is calculated as:

$$\mu_{BL} = \left[ (\tau \Sigma)^{-1} + P^T \Omega^{-1} P \right]^{-1} \left[ (\tau \Sigma)^{-1} \Pi + P^T \Omega^{-1} Q \right]$$

Where:
*   $\Pi$: Vector of implied equilibrium returns, defined as $\Pi = \lambda \Sigma w_{mkt}$.
*   $\lambda$: Risk aversion parameter of the market.
*   $\Sigma$: Covariance matrix of asset returns.
*   $\tau$: Scale factor adjusting the uncertainty of the market equilibrium.
*   $P$: Link matrix identifying the assets related to specific views.
*   $Q$: View vector representing expected returns for the views.
*   $\Omega$: Diagonal covariance matrix of the error terms of the views (representing view uncertainty).

#### 2. Hierarchical Risk Parity (HRP)
HRP bypasses the unstable step of inverting the covariance matrix in classical Mean-Variance optimization by grouping assets hierarchically.

1.  **Hierarchical Tree Clustering:** Define correlation distance:
    $$d_{ij} = \sqrt{\frac{1 - \rho_{ij}}{2}}$$
    Construct a dendrogram tree structure using single linkage.
2.  **Quasi-Diagonalization:** Reorder the covariance matrix rows/columns so that highly correlated assets are adjacent.
3.  **Recursive Bisection:** Partition the diagonal covariance matrix recursively. The allocation weight allocation factor $\alpha$ between left cluster $V_1$ and right cluster $V_2$ is:
    $$\alpha = 1 - \frac{V_1}{V_1 + V_2}, \quad w_1 = \alpha \cdot w^{old}, \quad w_2 = (1-\alpha) \cdot w^{old}$$

#### 3. Conformal Prediction-Linked Dynamic Kelly Sizing (New Project Improvement)
To systematically adjust position sizes based on model uncertainty, we link the optimal fractional Kelly vector $f^*$ directly to the width of the **Conformal Prediction** interval $\mathcal{W}_i = 2 \cdot Q_{1-\alpha}(R)$:

$$f_i^* = \gamma_i \times \frac{\mu_i - r_f}{\sigma_i^2}$$

$$\text{Where } \gamma_i = \gamma_{base} \times \left( \frac{\mathcal{W}_{baseline}}{\mathcal{W}_{current, i}} \right)^\kappa$$

Where:
*   $\gamma_i$: Dynamic fractional multiplier for asset $i$.
*   $\mathcal{W}_{current, i}$: The current width of the conformal prediction interval for asset $i$.
*   $\mathcal{W}_{baseline}$: The long-term historical mean width of the conformal interval.
*   $\kappa > 0$: Sensitivity exponent. When model prediction uncertainty rises (interval widens), $\gamma_i$ decreases exponentially, protecting the portfolio from highly confident but highly uncertain forecasts.

---

## 📂 Academic Literature & Ingestion Log

The Second Knowledge Brain maintains an immutable historical ledger of all ingested scientific documentation and methodologies:

| Reference ID | Source Publication / Title | Integration Date | Domain | Applied Methodology in MEYNIMF | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **REF-001** | *Fama & French (2015) - A Five-Factor Asset Pricing Model (JFE)* | 2026-06-02 | Quant Factors | Integrated Fama-French 5-factor regression analysis within pricing models. | `INTEGRATED` |
| **REF-002** | *Vovk et al. (2005) - Algorithmic Learning in a Random World* | 2026-06-02 | Calibration | Adopted Conformal Prediction to define robust, distribution-free confidence bands. | `INTEGRATED` |
| **REF-003** | *López de Prado (2016) - Building Diversified Portfolios (JPM)* | 2026-06-02 | Portfolio | Implemented Hierarchical Risk Parity (HRP) covariance recursive partitioning. | `INTEGRATED` |
| **REF-004** | *Nelsen (2006) - An Introduction to Copulas (Springer)* | 2026-06-02 | Risk & Cointegration | Introduced Clayton and Gumbel copulas to model non-linear asymmetric tail risks. | `INTEGRATED` |
| **REF-005** | *Autonomous Crawler Pipeline Check* | *Pending Trigger* | Scraper Core | Waiting for Phase 3 Research Scraper activation to ingest live papers on LLM Agents. | `PENDING` |

---
> [!TIP]
> **Instructions for the Agent:** Upon scraping high-validity financial literature or validating a new quant equation, edit this file via a Replacement Chunk. Add the mathematical derivation in the appropriate Section, update the Literature Log, and ensure all math is well-formed LaTeX.
