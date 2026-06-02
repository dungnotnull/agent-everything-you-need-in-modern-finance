# Mr. Everything You Need in Modern Finance (MEYNIMF) Makefile

.PHONY: help init-dirs init-venv start-infra stop-infra clean lint format test typecheck status

# Print help by default
help:
	@echo "MEYNIMF Command Line Interface Help"
	@echo "==================================="
	@echo "init-dirs    - Initialize boilerplate directory structure"
	@echo "init-venv    - Install Python dependencies via poetry"
	@echo "start-infra  - Spin up Docker development environment (TimescaleDB, Redis, Redpanda)"
	@echo "stop-infra   - Shut down Docker development environment"
	@echo "format       - Auto-format code using Ruff"
	@echo "lint         - Run Ruff static code analysis and linter checks"
	@echo "typecheck    - Run Mypy static type checking"
	@echo "test         - Run unit and integration tests via pytest"
	@echo "clean        - Clean up compiled files and caches"
	@echo "status       - Check status of background Docker services"

# Create standard directories as defined in CLAUDE.md
init-dirs:
	@powershell -Command "New-Item -ItemType Directory -Force -Path openbb_extensions/meynimf_quant, openbb_extensions/meynimf_predict, openbb_extensions/meynimf_sentiment, openbb_extensions/meynimf_research, openbb_extensions/meynimf_portfolio, openbb_extensions/meynimf_crypto, openbb_extensions/meynimf_risk"
	@powershell -Command "New-Item -ItemType Directory -Force -Path agents/prompts, agents/evaluations, agents/reasoning, agents/models"
	@powershell -Command "New-Item -ItemType Directory -Force -Path ml/features, ml/forecasting, ml/calibration, ml/backtest, ml/explainability"
	@powershell -Command "New-Item -ItemType Directory -Force -Path portfolio/optimization, portfolio/risk, portfolio/execution"
	@powershell -Command "New-Item -ItemType Directory -Force -Path data/ingestion, data/validation, data/providers, data/streaming, data/storage"
	@powershell -Command "New-Item -ItemType Directory -Force -Path knowledge/ingestion, knowledge/retrieval, knowledge/embeddings, knowledge/citations"
	@powershell -Command "New-Item -ItemType Directory -Force -Path infra/monitoring, infra/observability, infra/kubernetes, infra/security"
	@powershell -Command "New-Item -ItemType Directory -Force -Path api, ui, tests"
	@powershell -Command "Get-ChildItem -Directory -Recurse | Where-Object { (Get-ChildItem $_.FullName).Count -eq 0 } | ForEach-Object { New-Item -ItemType File -Path (Join-Path $_.FullName '__init__.py') -Force }"
	@echo "Directory layout successfully established."

# Install environment dependencies
init-venv:
	poetry install

# Start infrastructure
start-infra:
	docker compose up -d

# Stop infrastructure
stop-infra:
	docker compose down

# Check services
status:
	docker compose ps

# Ruff Formatting
format:
	poetry run ruff format .

# Ruff Linter
lint:
	poetry run ruff check .

# Static Typecheck
typecheck:
	poetry run mypy .

# Test Execution
test:
	poetry run pytest

# Clean compilation files
clean:
	@powershell -Command "Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .pytest_cache, .ruff_cache, .mypy_cache, dist, build, *.egg-info"
	@powershell -Command "Get-ChildItem -Recurse -Filter *.pyc | Remove-Item -Force"
	@powershell -Command "Get-ChildItem -Recurse -Filter __pycache__ | Remove-Item -Recurse -Force"
	@echo "Cleaned up cache directories and compilation files."
