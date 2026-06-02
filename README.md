# MEYNIMF — Mr. Everything You Need in Modern Finance

> An autonomous, AI-native quantitative intelligence platform for probabilistic forecasting, deterministic risk management, and self-improving financial research.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-158%20passed-brightgreen.svg)](#testing)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**MEYNIMF** is not a retail trading bot. It is an institutional-grade, full-stack platform for probabilistic market forecasting, deterministic quantitative analysis, scientific reasoning, portfolio construction, and continuously self-improving knowledge ingestion. It optionally leverages [OpenBB](https://github.com/OpenBB-finance/OpenBB) for live market data.

---

## Architecture

```
 Risk Engine >> Portfolio Engine >> Quant Engine >> ML Forecast Engine >> LLM Reasoning Layer
```

Deterministic math always overrides probabilistic models. LLMs explain, synthesize, and reason — but never bypass risk limits.

```
 External Data (Markets, News, Research, On-chain)
         |
 Event Streaming (Redpanda/Kafka)
         |
 Data Ingestion (OpenBB + Scrapers) -> Validation -> Storage (TimescaleDB + pgvector + Redis)
         |
 Quant Engine (Fama-French, Copulas, HMM Regimes, GARCH)
         |
 ML Forecasting (LightGBM/XGBoost, Chronos, Conformal Prediction, SHAP)
         |
 AI Reasoning (Multi-LLM RAG, Citation Binding, Contradiction Detection)
         |
 Portfolio & Risk (Black-Litterman, HRP, Kelly Sizing, VaR/ES, Circuit Breakers)
         |
 API Gateway (FastAPI REST + WebSocket, RBAC)
```

---

## Key Features

**Quantitative Engine**
- Fama-French 5-Factor and Crypto-specific factor models with OLS regression
- Clayton and Gumbel Copulas for non-linear tail-dependency modeling
- Hidden Markov Models (HMM) with Viterbi decoding for regime detection (Trending / Mean-Reverting / Crisis)

**Machine Learning & Calibration**
- Tabular ensemble models (LightGBM, XGBoost, CatBoost) with standardized interface
- Foundation time-series model scaffold (Chronos/TFT) for multi-horizon probabilistic forecasting
- Split Conformal Prediction for distribution-free confidence intervals
- Platt Scaling calibration with KS-test and PSI drift detection
- SHAP explainability with natural-language generation

**Autonomous Research Pipeline**
- Multi-source academic crawlers: arXiv (q-fin), SSRN, BIS, Federal Reserve
- PDF parser with structural section and LaTeX equation extraction
- Multi-agent review: Gemini (extraction) + Claude (critique) + contradiction detection
- Hybrid vector search (pgvector + BM25) with citation binding and enforcement

**Portfolio Optimization**
- Black-Litterman (market equilibrium + quantitative views)
- Hierarchical Risk Parity (quasi-diagonalization + recursive bisection)
- Mean-Variance (Markowitz tangency and target-return)
- Equal Risk Contribution via Newton-Raphson solver
- Conformal-Kelly dynamic sizing linked to prediction uncertainty

**Risk Controls**
- Hard deterministic limits: max leverage, position caps, sector exposure
- Value-at-Risk: historical simulation, parametric Gaussian, GARCH(1,1)
- Expected Shortfall (CVaR)
- Circuit breakers: model drift (PSI), volatility (HMM regime), stale feed

**Production Infrastructure**
- FastAPI gateway with REST + WebSocket endpoints
- Role-Based Access Control (Admin / Analyst / Viewer)
- Prometheus-compatible metrics (latency, ECE, PSI, Sharpe, drawdown)
- Immutable hash-chained audit logs for every trade decision
- Live recalibration trigger connecting drift detection to retraining
- Kubernetes deployment manifests

---

## Quick Start

### Prerequisites

- Python 3.11+
- Poetry (dependency management)
- Docker & Docker Compose (for infrastructure)

### Installation

```bash
# Clone the repository
git clone https://github.com/dungnotnull/agent-everything-you-need-in-modern-finance.git
cd agent-everything-you-need-in-modern-finance

# Install dependencies
poetry install

# Start infrastructure (TimescaleDB, Redis, Redpanda)
docker compose up -d
```

### Optional: OpenBB Integration

```bash
# Install OpenBB for live market data
pip install openbb
```

When OpenBB is installed, the wrapper automatically uses real `obb.*` providers. Without it, the platform operates with structured mock data for development and testing.

### Running

```bash
# Start the API server
uvicorn api.gateway:app --host 0.0.0.0 --port 8000

# Or use the Makefile
make start-infra   # Start Docker services
make test          # Run all tests
make lint          # Run Ruff linter
make typecheck     # Run Mypy type checking
make format        # Auto-format code
```

### API Endpoints

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | No | System health check |
| `/predict` | POST | Analyst+ | ML predictions with confidence intervals |
| `/portfolio` | POST | Analyst+ | Portfolio optimization (BL, HRP, MVO, ERC) |
| `/research/status` | GET | Analyst+ | Research pipeline status |
| `/risk/status` | GET | Viewer+ | Circuit breaker and risk status |
| `/ws/stream` | WS | Yes | Real-time event streaming |

```bash
# Example: Get predictions
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer meynimf-analyst-key-001" \
  -H "Content-Type: application/json" \
  -d '{"symbol": "AAPL", "horizon": 5, "model_type": "lightgbm"}'

# Example: Optimize portfolio
curl -X POST http://localhost:8000/portfolio \
  -H "Authorization: Bearer meynimf-admin-key-001" \
  -H "Content-Type: application/json" \
  -d '{"assets": ["AAPL", "MSFT", "GOOG"], "expected_returns": [0.10, 0.08, 0.12], "method": "black_litterman"}'
```

---

## Project Structure

```
meynimf/
├── api/                          # FastAPI gateway
│   └── gateway.py                # REST + WebSocket endpoints, RBAC
├── agents/                       # AI orchestration
│   └── reasoning/
│       └── multi_agent_review.py # Gemini + Claude + contradiction pipeline
├── data/                         # Data layer
│   ├── ingestion/
│   │   ├── pipeline.py           # Fetch -> validate -> store -> publish
│   │   └── crawler.py            # (see knowledge/)
│   ├── storage/db.py             # TimescaleDB + pgvector + Redis
│   ├── streaming/events.py       # Event broker (Redpanda + in-memory)
│   └── validation/quality.py     # Data quality and bias protection
├── infra/                        # Infrastructure
│   ├── kubernetes/manifests.py   # K8s deployment manifests
│   ├── monitoring/metrics.py     # Prometheus-compatible metrics
│   ├── observability/
│   │   ├── audit.py              # Hash-chained audit logs
│   │   └── recalibration.py      # Live recalibration trigger
│   └── security/rbac.py          # RBAC and API key management
├── knowledge/                    # Research & RAG
│   ├── citations/citation_binding.py  # Citation verification
│   ├── ingestion/
│   │   ├── crawler.py            # arXiv, SSRN, BIS, Fed scrapers
│   │   └── pdf_parser.py         # PDF text/equation extraction
│   └── retrieval/vector_search.py    # Hybrid BM25 + semantic search
├── ml/                           # Machine learning
│   ├── calibration/calibrator.py # Platt, Conformal, KS drift
│   ├── explainability/explainer.py   # SHAP + NL generation
│   ├── features/generator.py     # Feature engineering
│   └── forecasting/models.py     # Tabular + foundation models
├── openbb_extensions/            # OpenBB integration layer
│   ├── meynimf_quant/            # Factor models, copulas, HMM
│   ├── meynimf_risk/             # Risk rules, ECE, PSI, Kelly
│   └── openbb_wrapper.py         # OpenBB API wrapper (real + mock)
├── portfolio/                    # Portfolio & risk
│   ├── optimization/constructors.py  # BL, HRP, MVO, ERC
│   └── risk/
│       ├── circuit_breakers.py   # Drift, vol, feed breakers
│       ├── conformal_sizing.py   # Conformal-Kelly sizing
│       └── controls.py           # VaR, ES, position limits
├── tests/                        # Comprehensive test suite (158 tests)
├── docker-compose.yml            # TimescaleDB, Redis, Redpanda
├── pyproject.toml                # Poetry, Ruff, Mypy, Pytest config
└── PROJECT-DEVELOPMENT-PHASE-TRACKING.md  # Development roadmap
```

---

## Testing

```bash
# Run all tests
poetry run pytest

# Run with verbose output
poetry run pytest -v

# Run specific test file
poetry run pytest tests/test_portfolio_optimization.py -v

# Run with coverage report
poetry run pytest --cov=openbb_extensions --cov-report=term-missing
```

**Test Results:** 158 tests passing across 18 test files covering all modules.

---

## Decision Hierarchy

MEYNIMF enforces a strict deterministic override hierarchy:

```
Risk Engine (absolute veto)
    >> Portfolio Engine (allocation constraints)
        >> Quant Engine (factor/regime signals)
            >> ML Forecast Engine (probabilistic predictions)
                >> LLM Reasoning Layer (explanation only)
```

LLMs are restricted to explanation, macro synthesis, and scenario analysis. They **never** bypass deterministic safety limits, portfolio constraints, or risk rules.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://meynimf_user:meynimf_secure_pass@localhost:5432/meynimf_db` | TimescaleDB connection |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis cache connection |
| `REDPANDA_BROKERS` | `localhost:9092` | Kafka-compatible event broker |

### Risk Limits

Default risk boundaries (configurable in `portfolio/risk/controls.py`):

| Parameter | Default | Description |
|---|---|---|
| Max Leverage | 2.0x | Maximum portfolio leverage |
| Max Single Position | 10% | Maximum allocation per asset |
| Max Sector Exposure | 30% | Maximum allocation per sector |
| Max Crypto Exposure | 15% | Maximum allocation to crypto |
| PSI Drift Threshold | 0.25 | Model drift circuit breaker trigger |
| ECE Calibration Limit | 0.05 | Maximum acceptable calibration error |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| API Framework | FastAPI + Uvicorn |
| ML/DL | PyTorch, LightGBM, XGBoost, CatBoost, scikit-learn |
| Statistics | scipy, statsmodels, NumPy |
| Database | PostgreSQL + TimescaleDB + pgvector |
| Cache | Redis |
| Event Streaming | Redpanda (Kafka-compatible) |
| Data Provider | OpenBB Platform (optional) |
| Linting | Ruff |
| Type Checking | Mypy (strict) |
| Testing | pytest + pytest-cov |
| Containerization | Docker Compose + Kubernetes |

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`poetry run pytest`)
4. Run linter (`poetry run ruff check .`)
5. Run type checker (`poetry run mypy .`)
6. Commit your changes
7. Push to the branch
8. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [OpenBB](https://github.com/OpenBB-finance/OpenBB) for the open-source financial data platform
- [Lopez de Prado](https://github.com/AdityaLab) for Advances in Financial Machine Learning
- The academic community for foundational quantitative research (Fama-French, Conformal Prediction, HRP)
