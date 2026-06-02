#  Mr. Everything You Need in Modern Finance

This file is the authoritative guide for Claude Code (and any AI agent) working in this
repository. Read it fully before touching any file. Update it whenever a convention changes.

---

# 1. Project Identity

## Name: mr-everything-you-need-in-modern-finance (MEYNIMF)
Tagline: An autonomous, multi-model AI trading intelligence platform — built on top of OpenBB,
not instead of it.
Philosophy: Don't reinvent the wheel. Fork OpenBB's Open Data Platform (ODP) as the data
backbone, then extend it with AI orchestration, predictive analytics, continuous learning, and
scientific-research ingestion layers.

---

## Mission

Build an institutional-grade AI-native financial intelligence platform focused on:

* quantitative research,
* probabilistic forecasting,
* market intelligence,
* scientific reasoning,
* portfolio analytics,
* explainable AI.

---

# 2. Engineering Philosophy

## 2.1 Core Principle

Do NOT reinvent what already exists.

We:

* fork OpenBB,
* extend OpenBB,
* integrate specialized systems,
* focus engineering effort on differentiation.

---

## 2.2 Deterministic Core Rule

Deterministic systems always override LLM reasoning.

Priority order:

```text
Risk Engine
    > Portfolio Engine
        > Quant Engine
            > ML Forecast Engine
                > LLM Reasoning Layer
```

LLMs may explain.
LLMs may synthesize.
LLMs may summarize.

LLMs may NOT override deterministic constraints.

---

# 3. Repository Structure

```text
mr-everything-you-need-in-modern-finance/
├── CLAUDE.md
├── PROJECT-DETAIL.md
├── pyproject.toml
├── docker-compose.yml
├── Makefile
│
├── openbb_extensions/
│   ├── meynimf_quant/
│   ├── meynimf_predict/
│   ├── meynimf_sentiment/
│   ├── meynimf_research/
│   ├── meynimf_portfolio/
│   ├── meynimf_crypto/
│   └── meynimf_risk/
│
├── agents/
│   ├── orchestrator.py
│   ├── prompts/
│   ├── evaluations/
│   ├── reasoning/
│   └── models/
│
├── ml/
│   ├── features/
│   ├── forecasting/
│   ├── calibration/
│   ├── backtest/
│   └── explainability/
│
├── portfolio/
│   ├── optimization/
│   ├── risk/
│   └── execution/
│
├── data/
│   ├── ingestion/
│   ├── validation/
│   ├── providers/
│   ├── streaming/
│   └── storage/
│
├── knowledge/
│   ├── ingestion/
│   ├── retrieval/
│   ├── embeddings/
│   └── citations/
│
├── infra/
│   ├── monitoring/
│   ├── observability/
│   ├── kubernetes/
│   └── security/
│
├── api/
├── ui/
└── tests/
```

---

# 4. OpenBB Extension Rules

Always use the OpenBB extension architecture. Do not reinvent the wheel.

Fork here: https://github.com/OpenBB-finance/OpenBB

Never modify OpenBB core directly unless absolutely necessary.

---

## Extension Requirements

Every extension must:

* return OBBject,
* expose REST endpoints,
* support SDK usage,
* support async execution,
* include type hints,
* include tests,
* include calibration/evaluation if predictive.

---

## Correct Pattern

```python
from openbb_core.app.router import Router
from openbb_core.app.model.obbject import OBBject

router = Router(prefix="/meynimf_quant")

@router.command(model="RegimeDetectionData")
def detect_regime(symbol: str) -> OBBject:
    ...
```

---

# 5. AI Agent Operating Rules

---

## 5.1 General AI Agent Constraints

AI agents must:

* preserve scientific rigor,
* avoid hallucinations,
* maintain deterministic safety,
* produce reproducible outputs,
* preserve auditability.

AI agents must NEVER:

* fabricate financial claims,
* fabricate citations,
* bypass validation,
* hardcode predictions,
* bypass risk rules.

---

## 5.2 Prompt Rules

All prompts:

* versioned,
* immutable after release,
* benchmarked,
* evaluated continuously.

Prompt storage:

```text
agents/prompts/<role>_v<N>.md
```

Every prompt must contain:

* role definition,
* output schema,
* forbidden behaviors,
* uncertainty disclosure,
* evidence requirements.

---

# 6. Prediction Contract

Every prediction object must follow this exact schema.

```python
@dataclass
class PredictionResult:
    symbol: str
    horizon: str
    direction: Literal["bull", "bear", "neutral"]
    confidence: float
    confidence_interval: tuple[float, float]
    price_target: float | None
    stop_loss: float | None
    rationale: list[str]
    citations: list[Citation]
    quant_signals: dict
    sentiment_score: float
    regime: str
    portfolio_context: dict
    uncertainty_sources: list[str]
    model_used: str
    generated_at: datetime
    warning_flags: list[str]
```

Predictions without:

* citations,
* quant signals,
* uncertainty disclosure,
* calibration,

must NEVER be returned.

---

# 7. Data Engineering Standards

---

## 7.1 Data Validation Mandatory

Every ingestion pipeline must include:

* stale feed detection,
* missing data checks,
* outlier detection,
* schema validation,
* timezone normalization,
* provider reconciliation.

---

## 7.2 Bias Prevention

Mandatory safeguards:

* survivorship bias prevention,
* lookahead bias prevention,
* timestamp integrity,
* historical constituent tracking.

Backtests violating these rules are INVALID.

---

# 8. ML & Quant Standards

---

## 8.1 Calibration Required

All probabilistic models must support:

* Platt scaling,
* isotonic regression,
* conformal prediction.

Required metrics & monitors:

* Brier score,
* ECE (Expected Calibration Error < 0.05 mandatory),
* reliability curves,
* Population Stability Index (PSI) (for active model drift monitoring),
* Kolmogorov-Smirnov (KS) statistical drift testing.

---

## 8.2 Explainability Required

All predictive systems must expose:

* SHAP values,
* feature importance,
* signal attribution,
* confidence decomposition.

---

## 8.3 Backtesting Standards

Mandatory:

* walk-forward validation,
* realistic transaction costs,
* slippage modeling,
* liquidity constraints,
* out-of-sample evaluation.

Forbidden:

* random train/test split for time series,
* lookahead leakage,
* survivorship-biased datasets.

---

# 9. Portfolio & Risk Rules

Portfolio and risk systems are deterministic.

LLMs cannot override them.

---

## Mandatory Risk Constraints

* max leverage
* max drawdown
* max position size
* max exposure per sector
* volatility targeting
* liquidity thresholds
* VaR thresholds
* conformal prediction-linked dynamic Kelly sizing (linking conformal width directly to fractional Kelly scale)

---

## Circuit Breakers

The system must automatically suspend:

* unstable models,
* drifted models (suspend trading immediately if PSI >= 0.25),
* high-volatility predictions,
* stale-data predictions.

---

# 10. Crypto-Specific Standards

Crypto analytics must include:

* on-chain flows,
* funding rates,
* liquidation heatmaps,
* exchange balances,
* whale concentration,
* stablecoin liquidity,
* perp open interest.

OHLCV-only crypto analysis is insufficient.

---

# 11. Event-Driven Architecture Rules

The system is event-native.

Use:

* Kafka,
* Redpanda,
* or NATS.

Events:

* news_arrived
* regime_changed
* macro_release
* prediction_invalidated
* liquidation_cluster_detected

Avoid tightly coupled synchronous architectures.

---

# 12. Infrastructure Standards

---

## Databases

| Purpose       | Technology     |
| ------------- | -------------- |
| Time-series   | TimescaleDB    |
| Vector Search | pgvector       |
| Cache         | Redis          |
| Event Stream  | Kafka/Redpanda |

---

## Observability

Mandatory:

* Prometheus
* Grafana
* OpenTelemetry
* structured logging
* distributed tracing

Every prediction request must log:

* latency,
* provider usage,
* token cost,
* model version,
* feature snapshot hash.

---

# 13. Coding Standards

---

## Python

* Python 3.11
* Ruff
* mypy
* pytest
* strict typing

---

## Formatting

```bash
ruff format .
ruff check .
mypy .
pytest
```

---

## Type Hints

Mandatory for:

* public functions,
* APIs,
* models,
* services.

---

## Async Rules

Never block the event loop.

Use:

```python
await asyncio.to_thread(...)
```

for blocking IO.

---

# 14. Anti-Patterns

Never:

* hardcode tickers,
* hardcode predictions,
* fabricate confidence,
* fabricate citations,
* bypass calibration,
* bypass risk checks,
* use private OpenBB internals,
* deploy uncalibrated models,
* merge untested experimental branches.

---

# 15. Continuous Learning Rules

Continuous learning is allowed ONLY for:

* calibration,
* confidence tuning,
* signal weighting,
* retraining pipelines,
* prompt benchmarking.

Forbidden:

* unrestricted self-modifying systems,
* autonomous strategy invention,
* self-generated production prompts.

---

# 16. Knowledge Base Rules

All AI reasoning must retrieve evidence from:

* academic papers,
* historical market events,
* macro datasets,
* internal research.

Reasoning without evidence retrieval is discouraged.

## Knowledge Ingestion Pipeline Rules

* Ingestion must use the multi-agent review flow: Gemini 1.5 Flash for PDF extraction, Claude 3.5 Sonnet for critiquing methodology and drafting patches, DeepSeek-R1 for proving equations.
* Every newly parsed paper must run `pgvector` contradiction audits against existing knowledge base records. Contradictions must be flagged for manual approval.

---

# 17. Testing Standards

| Layer               | Minimum Requirement |
| ------------------- | ------------------- |
| Unit Tests          | 80% coverage        |
| Integration Tests   | all API routes      |
| Forecast Evaluation | rolling OOS         |
| Prompt Evaluation   | promptfoo           |
| Drift Detection     | mandatory           |
| Stress Testing      | crisis periods      |

---

# 18. Crisis Testing Requirements

Every model must be evaluated against:

* 2008 GFC
* COVID crash
* 2022 inflation regime
* crypto collapses
* banking stress events
* volatility spikes

Models failing crisis stability must not be production approved.

---

# 19. Security Standards

Mandatory:

* RBAC
* audit logging
* secret isolation
* environment separation
* encrypted credentials
* immutable logs

Never commit secrets.

---

# 20. Final Operating Principle

The system exists to:

* reason scientifically,
* forecast probabilistically,
* explain transparently,
* evaluate continuously,
* adapt cautiously.

The system must never:

* claim certainty,
* optimize blindly,
* ignore uncertainty,
* bypass deterministic safeguards.

---