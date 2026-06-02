import pytest

from api.gateway import RBACMiddleware, Role, create_app


@pytest.fixture
def app():
    return create_app()


def test_health_endpoint(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "uptime_seconds" in data


def test_predict_requires_auth(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.post("/predict", json={"symbol": "AAPL", "horizon": 5})
    assert resp.status_code == 401


def test_predict_with_analyst_key(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={"symbol": "AAPL", "horizon": 5},
        headers={"Authorization": "Bearer meynimf-analyst-key-001"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "AAPL"
    assert len(data["predictions"]) == 5


def test_predict_viewer_forbidden(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={"symbol": "AAPL", "horizon": 5},
        headers={"Authorization": "Bearer meynimf-viewer-key-001"},
    )
    assert resp.status_code == 403


def test_portfolio_endpoint(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.post(
        "/portfolio",
        json={"assets": ["AAPL", "MSFT", "GOOG"], "expected_returns": [0.10, 0.08, 0.12]},
        headers={"Authorization": "Bearer meynimf-admin-key-001"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["weights"]) == 3


def test_research_status(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.get(
        "/research/status",
        headers={"Authorization": "Bearer meynimf-analyst-key-001"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "papers_ingested" in data


def test_risk_status(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.get(
        "/risk/status",
        headers={"Authorization": "Bearer meynimf-viewer-key-001"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "circuit_breakers" in data
    assert data["trading_allowed"] is True


def test_invalid_api_key(app) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app)
    resp = client.get(
        "/research/status",
        headers={"Authorization": "Bearer invalid-key"},
    )
    assert resp.status_code == 401


def test_rbac_validation() -> None:
    assert RBACMiddleware.validate_api_key("meynimf-admin-key-001") is not None
    assert RBACMiddleware.validate_api_key("invalid") is None


def test_rbac_permissions() -> None:
    assert RBACMiddleware.check_permission(Role.ADMIN, "admin") is True
    assert RBACMiddleware.check_permission(Role.ANALYST, "predict") is True
    assert RBACMiddleware.check_permission(Role.VIEWER, "write") is False
    assert RBACMiddleware.check_permission(Role.VIEWER, "read") is True
