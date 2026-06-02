# PROJECT-DETAIL.md — Mr. Everything You Need in Modern Finance (MEYNIMF)

> Institutional-grade AI-native financial intelligence and quantitative research platform.
> Built on top of OpenBB, designed for probabilistic forecasting, scientific reasoning,
> continuous research ingestion, and autonomous market intelligence.

---

# 1. Vision

MEYNIMF is not a retail trading bot.

It is a:

* quantitative intelligence platform,
* AI-native financial research engine,
* probabilistic forecasting system,
* institutional-grade market analysis stack,
* continuously learning financial reasoning infrastructure.

The system is designed around a single principle:

> Every prediction must be evidence-backed, probabilistic, explainable, auditable, and scientifically grounded.

The platform focuses on:

* quant analysis,
* macro reasoning,
* crypto intelligence,
* factor modeling,
* probabilistic forecasting,
* research retrieval,
* market regime analysis,
* portfolio intelligence,
* uncertainty estimation,
* continuous evaluation.

The system does NOT rely on:

* emotional narratives,
* subjective sentiment,
* unsupported claims,
* AI hallucinations,
* blind LLM-generated opinions.

---

# 2. Core Philosophy

## 2.1 Deterministic Core First

LLMs are NOT the source of alpha.

Primary alpha sources:

* market structure,
* statistical edges,
* quantitative factors,
* execution quality,
* data quality,
* portfolio construction,
* regime adaptation.

LLMs are used for:

* reasoning,
* synthesis,
* explanation,
* contradiction detection,
* research summarization,
* evidence aggregation,
* probabilistic interpretation.

The system architecture is intentionally separated into:

| Layer                     | Purpose                    |
| ------------------------- | -------------------------- |
| Deterministic Quant Layer | Truth layer                |
| ML Forecast Layer         | Predictive modeling        |
| AI Reasoning Layer        | Interpretation & synthesis |
| Portfolio/Risk Layer      | Hard constraints           |

---

## 2.2 Scientific Grounding

Every prediction must contain:

* empirical evidence,
* quant signals,
* calibration scores,
* supporting citations,
* uncertainty estimation,
* confidence interval,
* risk disclosures.

Predictions without evidence are INVALID.

---

## 2.3 Continuous Evaluation > Continuous Hype

The platform optimizes for:

* long-term robustness,
* calibration quality,
* out-of-sample stability,
* regime adaptability,
* explainability,
* reliability.

NOT:

* short-term viral predictions,
* unrealistic win-rate claims,
* overfit historical performance.

---

# 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        External World                               │
│ Markets · News · On-chain · Macro · Research · Social · SEC         │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                    Event Streaming Layer                             │
│ Kafka / Redpanda / NATS                                             │
│ market_ticks · news_arrived · regime_changed · volatility_spike     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                    Data Ingestion Layer                              │
│ OpenBB ODP · Custom Crawlers · SEC · arXiv · SSRN                   │
│ Binance · Deribit · Glassnode · FRED · CoinGlass                    │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                      Data Validation Layer                           │
│ Missing Data Detection · Provider Consensus · Outlier Detection      │
│ Survivorship Bias Protection · Lookahead Prevention                  │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                  Time-Series & Knowledge Storage                     │
│ PostgreSQL + TimescaleDB + pgvector                                 │
│ Redis · Object Storage                                               │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                   Deterministic Quant Engine                         │
│ Factor Models · HMM Regimes · Cointegration · Volatility Models      │
│ Econometrics · Portfolio Optimization                                │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                       ML Forecast Engine                             │
│ LightGBM · TFT · XGBoost · Bayesian Models · Calibration             │
│ Conformal Prediction · SHAP                                          │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                     AI Reasoning Layer                               │
│ Claude · Gemini · GPT · Deepseek                                     │
│ Research RAG · Citation Binding · Contradiction Detection            │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                     Portfolio & Risk Layer                           │
│ Kelly · HRP · Black-Litterman · VaR · Exposure Limits                │
│ Liquidity Constraints · Circuit Breakers                             │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────────┐
│                     API Gateway & Clients                            │
│ FastAPI · WebSocket · Dashboard · CLI · MCP · SDK                    │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 4. OpenBB Integration Strategy

MEYNIMF uses OpenBB as the primary market data and analytics backbone.

We extend OpenBB instead of replacing it.

## 4.1 OpenBB Components Used Directly

| Domain               | OpenBB APIs                      |
| -------------------- | -------------------------------- |
| Equities             | obb.equity.*                     |
| Crypto               | obb.crypto.*                     |
| Options              | obb.derivatives.options.*        |
| Macro                | obb.economy.*                    |
| Technical Analysis   | obb.technical.*                  |
| Quantitative Metrics | obb.quantitative.*               |
| Econometrics         | obb.econometrics.*               |
| News                 | obb.news.*                       |
| Fixed Income         | obb.fixedincome.*                |
| SEC Filings          | obb.equity.fundamental.filings() |

---

## 4.2 Custom Extensions

| Extension         | Purpose                                    |
| ----------------- | ------------------------------------------ |
| meynimf_quant     | Advanced quantitative analytics            |
| meynimf_predict   | ML forecasting & probabilistic predictions |
| meynimf_sentiment | Real-time sentiment intelligence           |
| meynimf_research  | Academic research ingestion                |
| meynimf_portfolio | Portfolio optimization                     |
| meynimf_crypto    | On-chain analytics                         |
| meynimf_risk      | Risk engine & exposure control             |

---

# 5. Deterministic Quant Engine

This is the truth layer.

No LLM-generated signals are allowed here.

---

## 5.1 Factor Models

Supported models:

* Fama-French 3F
* Fama-French 5F
* Momentum
* Quality
* Low Volatility
* Betting Against Beta
* Liquidity
* Carry
* Term Structure
* Cross-sectional momentum
* Crypto-specific factor models

---

## 5.2 Market Regime Detection

Models:

* Hidden Markov Models
* Bayesian regime switching
* Volatility clustering
* Entropy-based transitions
* Correlation breakdown detection

Regime labels:

* trending
* mean-reverting
* volatile
* crisis
* low-liquidity
* risk-on
* risk-off

---

## 5.3 Statistical & Econometric Modules

* Cointegration
* Granger causality
* VAR/VECM
* Kalman filtering
* State-space models
* GARCH
* Stochastic volatility
* Cross-sectional regressions
* Event studies
* Causal impact analysis
* Bivariate Clayton & Gumbel Copulas (non-linear tail dependency modeling)

---

# 6. ML Forecast Engine

LLMs do NOT generate directional predictions directly.

Predictions originate from ML + quant layers.

---

## 6.1 Model Stack

### Baseline Models

* LightGBM
* XGBoost
* CatBoost

### Sequence Models

* LSTM
* Temporal Fusion Transformer
* N-BEATS
* PatchTST

### Probabilistic Models

* Bayesian forecasting
* Quantile regression
* Conformal prediction
* Distribution forecasting

---

## 6.2 Feature Engineering

Features include:

### Market Features

* returns
* volatility
* momentum
* liquidity
* skew
* kurtosis
* realized volatility

### Cross-Asset Features

* rates
* commodities
* DXY
* credit spreads
* bond volatility

### Macro Features

* CPI
* unemployment
* yield curve
* GDP nowcasts
* PMI
* liquidity conditions

### Crypto Features

* funding rates
* liquidation clusters
* exchange flows
* whale concentration
* stablecoin supply
* staking flows
* bridge activity
* active addresses
* gas metrics
* perp OI

### Sentiment Features

* news impact
* social sentiment
* earnings tone
* SEC filing language

---

## 6.3 Calibration Layer

All probabilities must be calibrated.

Methods:

* Platt scaling
* isotonic regression
* conformal calibration

Metrics:

* Brier score
* Expected Calibration Error (ECE)
* Reliability diagrams
* Probability sharpness
* Population Stability Index (PSI) (for active model drift tracking)
* Kolmogorov-Smirnov (KS) two-sample test (for statistical shift detection)

Uncalibrated models or models exceeding drift thresholds are blocked or suspended.

---

# 7. AI Reasoning Layer

LLMs are used as reasoning and synthesis engines.

NOT as raw prediction generators.

---

## 7.1 Model Routing

| Task                       | Preferred Model |
| -------------------------- | --------------- |
| Deep market analysis       | Claude Sonnet   |
| Fast extraction            | Gemini Flash    |
| Math-heavy derivation      | Deepseek-R1     |
| Cross-domain synthesis     | GPT             |
| Structured JSON extraction | Gemini Flash    |

---

## 7.2 Responsibilities

LLMs can:

* explain predictions,
* summarize macro context,
* connect academic evidence,
* identify contradictions,
* synthesize narratives,
* evaluate research,
* generate scenario analysis,
* summarize SEC filings,
* explain risk.

LLMs cannot:

* bypass quant constraints,
* override portfolio rules,
* fabricate confidence,
* generate unsupported claims.

---

## 7.3 Citation Requirements

Every reasoning output must include:

* supporting data,
* supporting factors,
* academic references,
* confidence disclosure,
* evidence ranking.

---

# 8. Autonomous Research System

The platform continuously learns from:

* academic papers,
* institutional research,
* macro reports,
* market outcomes,
* historical events.

---

## 8.1 Sources

| Source                   | Frequency |
| ------------------------ | --------- |
| arXiv                    | daily     |
| SSRN                     | daily     |
| Google Scholar           | weekly    |
| Journal of Finance       | weekly    |
| RFS                      | weekly    |
| JFE                      | weekly    |
| BIS papers               | weekly    |
| IMF reports              | weekly    |
| Federal Reserve research | weekly    |

---

## 8.2 Retrieval System

Pipeline:

```
Paper → Parser → Chunker → Embedder → pgvector → Retrieval
```

Metadata stored:

* DOI
* citations
* journal
* authors
* year
* methodology
* relevance score
* extracted findings

---

## 8.3 Multi-Agent Research Review & Contradiction Resolution

The system utilizes multiple LLMs to analyze incoming research papers before ingestion:

* **Gemini 1.5 Flash:** Ingests long PDF contents and extracts structured raw findings & equations into JSON.
* **Claude 3.5 Sonnet:** Analyzes methodological validity, creates code prototypes, and writes updates for the Second Brain.
* **DeepSeek-R1:** Verifies mathematical proofs and complex formula logic.
* **Contradiction Resolution:** Uses `pgvector` similarity search to compare new papers with stored knowledge. If a contradiction is detected, it is flagged for manual user review.

---

# 9. Crypto Intelligence Layer

Crypto analysis is treated as a first-class subsystem.

---

## 9.1 On-chain Analytics

Supported analytics:

* exchange inflows/outflows
* whale tracking
* stablecoin liquidity
* active addresses
* realized cap
* SOPR
* MVRV
* funding rates
* open interest
* liquidation heatmaps
* bridge flows
* staking concentration
* token unlock schedules

---

## 9.2 Market Microstructure

* order book imbalance
* liquidity depth
* slippage estimation
* perp basis
* liquidation cascades
* volatility surfaces

---

# 10. Portfolio & Risk Engine

This is a hard-rule deterministic layer.

LLMs cannot override it.

---

## 10.1 Portfolio Construction

Supported methods:

* Black-Litterman
* Mean-Variance Optimization
* Hierarchical Risk Parity
* Volatility Targeting
* Equal Risk Contribution
* Regime-aware allocation
* Conformal Prediction-Linked Dynamic Kelly Sizing (linking prediction width directly to fractional Kelly scaling)

---

## 10.2 Risk Controls

### Hard Limits

* max leverage
* max single-position exposure
* max sector exposure
* max drawdown
* max portfolio VaR
* liquidity constraints

### Dynamic Controls

* volatility scaling
* regime-based de-risking
* circuit breakers (automated model suspension if drift exceeds PSI threshold)
* prediction confidence thresholds
* conformal-risk dynamic sizing

---

## 10.3 Transaction Cost Modeling

The system models:

* slippage,
* commissions,
* market impact,
* liquidity decay,
* borrow costs,
* funding costs.

Backtests without realistic execution costs are INVALID.

---

# 11. Data Infrastructure

---

## 11.1 Databases

| Component      | Technology       |
| -------------- | ---------------- |
| Time-series    | TimescaleDB      |
| Vector Store   | pgvector         |
| Cache          | Redis            |
| Object Storage | S3-compatible    |
| Event Stream   | Kafka / Redpanda |

---

## 11.2 Data Quality Layer

Critical safeguards:

### Validation

* stale data detection
* anomaly detection
* provider disagreement scoring
* schema validation

### Bias Prevention

* survivorship bias protection
* lookahead bias prevention
* timestamp alignment
* timezone normalization

### Reliability

* multi-provider redundancy
* feed reconciliation
* freshness scoring

---

# 12. Continuous Learning System

The platform continuously evaluates itself.

It does NOT autonomously rewrite trading logic.

---

## 12.1 Learning Scope

Allowed:

* calibration updates
* confidence adjustment
* signal weighting
* model retraining
* prompt benchmarking

Forbidden:

* autonomous strategy invention
* unrestricted self-modifying prompts
* uncapped self-optimization loops

---

## 12.2 Evaluation Dimensions

* by regime
* by asset class
* by confidence band
* by horizon
* by volatility environment
* by macro state
* by liquidity condition

---

# 13. Explainability & Auditability

Every prediction must be reproducible.

---

## 13.1 Prediction Audit Trail

Stored metadata:

* feature vector hash
* model version
* prompt hash
* provider versions
* retrieved citations
* exact data snapshot
* calibration version
* inference latency
* token usage

---

## 13.2 Explainability

Supported methods:

* SHAP
* feature importance
* signal decomposition
* confidence attribution
* scenario sensitivity analysis

---

# 14. Event-Driven Architecture

The system is event-native.

Examples:

* news_arrived
* regime_changed
* volatility_spike
* earnings_released
* liquidation_cluster_detected
* macro_data_published

This enables:

* async inference,
* realtime updates,
* streaming alerts,
* adaptive pipelines.

---

# 15. Performance Targets

| Metric                   | Target            |
| ------------------------ | ----------------- |
| API latency (p95)        | < 8s              |
| News-to-analysis latency | < 30s             |
| Data freshness           | < 5 min           |
| Calibration ECE          | < 0.05            |
| Reliability stability    | > 90% consistency |
| Infrastructure uptime    | > 99.5%           |
| Drift detection latency  | < 24h             |

---

# 16. Security & Compliance

---

## 16.1 Guardrails

| Rule                            | Implementation             |
| ------------------------------- | -------------------------- |
| No live trading by default      | ENABLE_LIVE_TRADING=false  |
| Mandatory disclaimers           | injected into all outputs  |
| Prediction uncertainty required | confidence + warning_flags |
| API key isolation               | vault/secrets manager      |
| RBAC                            | enforced at gateway        |
| Audit logs                      | immutable storage          |

---

## 16.2 Financial Compliance Philosophy

The system provides:

* analytical intelligence,
* probabilistic forecasts,
* research assistance.

It does NOT provide guaranteed financial advice.

---

# 17. Tech Stack

| Layer            | Technology                   |
| ---------------- | ---------------------------- |
| Data backbone    | OpenBB Platform              |
| Primary language | Python 3.11                  |
| API              | FastAPI                      |
| ML               | PyTorch + LightGBM + sklearn |
| Quant            | statsmodels + scipy          |
| Time-series DB   | PostgreSQL + TimescaleDB     |
| Vector DB        | pgvector                     |
| Cache            | Redis                        |
| Event Streaming  | Kafka / Redpanda             |
| Task Queue       | Celery                       |
| Monitoring       | Prometheus + Grafana         |
| Dashboard        | React + Tailwind             |
| CI/CD            | GitHub Actions               |
| Infra            | Docker + Kubernetes          |

---

# 18. Strategic Roadmap

## Phase 1 — Core Infrastructure

* OpenBB integration
* TimescaleDB
* pgvector
* event streaming
* quant engine
* API layer

## Phase 2 — Forecasting

* factor models
* ML models
* calibration
* backtesting
* regime detection

## Phase 3 — AI Intelligence

* research ingestion
* RAG
* citation binding
* reasoning agents
* explainability

## Phase 4 — Portfolio Intelligence

* optimizer
* VaR engine
* exposure management
* allocation models

## Phase 5 — Production Scale

* realtime streaming
* observability
* distributed inference
* advanced monitoring
* institutional APIs

---

# 19. Final Principle

The system must:

* think probabilistically,
* reason scientifically,
* explain transparently,
* adapt cautiously,
* evaluate continuously.

The system must NEVER:

* claim certainty,
* hide uncertainty,
* fabricate evidence,
* bypass risk controls,
* optimize blindly.

---


