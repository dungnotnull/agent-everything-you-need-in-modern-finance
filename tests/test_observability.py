from infra.kubernetes.manifests import generate_all_manifests
from infra.monitoring.metrics import MetricsCollector
from infra.observability.audit import AuditLogger
from infra.observability.recalibration import LiveRecalibrationTrigger, RecalibrationStatus
from infra.security.rbac import APIKeyManager, RBACGuard, Role, VaultKeyManager

# ===== MetricsCollector Tests =====

def test_counter_increment() -> None:
    mc = MetricsCollector()
    mc.increment_counter("requests", 1.0)
    mc.increment_counter("requests", 2.0)
    assert mc.get_counter("requests") == 3.0


def test_gauge_set() -> None:
    mc = MetricsCollector()
    mc.set_gauge("cpu_usage", 0.75)
    assert mc.get_gauge("cpu_usage") == 0.75


def test_histogram_summary() -> None:
    mc = MetricsCollector()
    for v in [10, 20, 30, 40, 50]:
        mc.observe_histogram("latency", v)

    summary = mc.get_histogram_summary("latency")
    assert summary["count"] == 5
    assert summary["avg"] == 30.0


def test_prometheus_export() -> None:
    mc = MetricsCollector()
    mc.increment_counter("requests_total")
    mc.set_gauge("model_ece", 0.03)

    output = mc.export_prometheus()
    assert "requests_total" in output
    assert "model_ece" in output


def test_financial_kpi_recording() -> None:
    mc = MetricsCollector()
    mc.record_ece(0.03)
    mc.record_psi(0.15, model="lgbm")
    mc.record_sharpe(1.5)
    mc.record_max_drawdown(0.12)

    assert mc.get_gauge("meynimf_model_ece") == 0.03
    assert mc.get_gauge("meynimf_model_psi", {"model": "lgbm"}) == 0.15


def test_labeled_metrics() -> None:
    mc = MetricsCollector()
    mc.set_gauge("model_metric", 0.5, {"model": "lgbm"})
    mc.set_gauge("model_metric", 0.3, {"model": "xgb"})

    assert mc.get_gauge("model_metric", {"model": "lgbm"}) == 0.5
    assert mc.get_gauge("model_metric", {"model": "xgb"}) == 0.3


# ===== AuditLogger Tests =====

def test_audit_log_prediction() -> None:
    al = AuditLogger()
    record = al.log_prediction(
        symbol="AAPL",
        features={"returns": 0.05, "vol": 0.02},
        prediction=[100.5, 101.0],
        model_version="lgbm-v1",
    )
    assert record.decision_type == "prediction"
    assert record.audit_id.startswith("pred_")
    assert al.total_records == 1


def test_audit_log_portfolio_rebalance() -> None:
    al = AuditLogger()
    record = al.log_portfolio_rebalance(
        weights={"AAPL": 0.5, "MSFT": 0.5},
        method="black_litterman",
        risk_metrics={"sharpe": 1.2},
    )
    assert record.decision_type == "portfolio_rebalance"
    assert al.total_records == 1


def test_audit_hash_chain_integrity() -> None:
    al = AuditLogger()
    al.log_prediction("AAPL", {"f": 1}, [100], "v1")
    al.log_prediction("MSFT", {"f": 2}, [200], "v1")
    al.log_prediction("GOOG", {"f": 3}, [300], "v1")

    assert al.verify_chain_integrity() is True
    assert al.total_records == 3


def test_audit_filter_by_type() -> None:
    al = AuditLogger()
    al.log_prediction("AAPL", {"f": 1}, [100], "v1")
    al.log_portfolio_rebalance({"AAPL": 1.0}, "mvo", {})

    preds = al.get_records(decision_type="prediction")
    assert len(preds) == 1
    assert preds[0].decision_type == "prediction"


def test_audit_research_ingest() -> None:
    al = AuditLogger()
    record = al.log_research_ingest("paper_001", "ML Finance", "approved", 5)
    assert record.decision_type == "research_ingest"


# ===== Recalibration Tests =====

def test_recalibration_trigger_on_psi() -> None:
    trigger = LiveRecalibrationTrigger(psi_threshold=0.25, ece_threshold=0.05, cooldown_seconds=0)
    job = trigger.check_and_trigger(psi=0.30, ece=0.02, model_name="lgbm")
    assert job is not None
    assert job.status == RecalibrationStatus.TRIGGERED
    assert "PSI" in job.trigger_reason


def test_recalibration_trigger_on_ece() -> None:
    trigger = LiveRecalibrationTrigger(psi_threshold=0.25, ece_threshold=0.05, cooldown_seconds=0)
    job = trigger.check_and_trigger(psi=0.10, ece=0.08, model_name="xgb")
    assert job is not None
    assert "ECE" in job.trigger_reason


def test_recalibration_no_trigger() -> None:
    trigger = LiveRecalibrationTrigger(psi_threshold=0.25, ece_threshold=0.05)
    job = trigger.check_and_trigger(psi=0.05, ece=0.02)
    assert job is None


def test_recalibration_cooldown() -> None:
    trigger = LiveRecalibrationTrigger(psi_threshold=0.25, cooldown_seconds=100)
    job1 = trigger.check_and_trigger(psi=0.30, ece=0.02)
    assert job1 is not None

    job2 = trigger.check_and_trigger(psi=0.30, ece=0.02)
    assert job2 is None  # In cooldown


def test_recalibration_complete_job() -> None:
    trigger = LiveRecalibrationTrigger(psi_threshold=0.25, cooldown_seconds=0)
    job = trigger.check_and_trigger(psi=0.30, ece=0.02)
    assert job is not None

    completed = trigger.complete_job(job.job_id, "lgbm-v2")
    assert completed is True
    assert trigger.get_job_history()[-1].status == RecalibrationStatus.COMPLETED


# ===== RBAC Tests =====

def test_api_key_create_and_validate() -> None:
    km = APIKeyManager()
    raw_key, record = km.create_key("test_user", Role.ANALYST)
    assert raw_key.startswith("meynimf_")

    validated = km.validate_key(raw_key)
    assert validated is not None
    assert validated.role == Role.ANALYST


def test_api_key_revoke() -> None:
    km = APIKeyManager()
    raw_key, record = km.create_key("temp_user", Role.VIEWER)
    assert km.validate_key(raw_key) is not None

    km.revoke_key(record.key_id)
    assert km.validate_key(raw_key) is None


def test_api_key_expiration() -> None:
    km = APIKeyManager()
    raw_key, _ = km.create_key("expires", Role.VIEWER, expires_in_seconds=-1)
    assert km.validate_key(raw_key) is None


def test_rbac_guard_authenticate() -> None:
    km = APIKeyManager()
    raw_key, _ = km.create_key("analyst_1", Role.ANALYST)
    guard = RBACGuard(km)

    ctx = guard.authenticate(raw_key)
    assert ctx is not None
    assert ctx["role"] == Role.ANALYST


def test_rbac_guard_authorize() -> None:
    km = APIKeyManager()
    raw_key, _ = km.create_key("viewer_1", Role.VIEWER)
    guard = RBACGuard(km)

    ctx = guard.authenticate(raw_key)
    assert guard.authorize(ctx, "/health") is True
    assert guard.authorize(ctx, "/predict") is False


def test_vault_key_manager() -> None:
    vkm = VaultKeyManager()
    vkm.store_secret("db_pass", "secret123")
    assert vkm.get_secret("db_pass") == "secret123"
    assert "db_pass" in vkm.list_keys()

    vkm.delete_secret("db_pass")
    assert vkm.get_secret("db_pass") is None


# ===== Kubernetes Manifests Tests =====

def test_k8s_manifests_generation() -> None:
    manifests = generate_all_manifests()
    assert "api-deployment.yaml" in manifests
    assert "api-service.yaml" in manifests
    assert "worker-deployment.yaml" in manifests
    assert "monitoring-deployment.yaml" in manifests
    assert "configmap.yaml" in manifests

    # Verify content
    assert "meynimf-api" in manifests["api-deployment.yaml"]
    assert "LoadBalancer" in manifests["api-service.yaml"]
    assert "replicas: 2" in manifests["worker-deployment.yaml"]
