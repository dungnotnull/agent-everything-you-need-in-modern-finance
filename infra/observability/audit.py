"""
MEYNIMF Immutable Audit Logging.
Records feature snapshots, prompt hashes, and model versions for every trade decision.
"""

import hashlib
import json
import time
from typing import Any

from pydantic import BaseModel


class AuditRecord(BaseModel):
    """An immutable audit log entry."""
    audit_id: str
    timestamp: float
    decision_type: str  # "prediction", "portfolio_rebalance", "risk_override", "research_ingest"
    model_version: str
    feature_snapshot_hash: str
    prompt_hash: str | None = None
    input_summary: dict[str, Any] = {}
    output_summary: dict[str, Any] = {}
    user_id: str | None = None
    metadata: dict[str, Any] = {}


class AuditLogger:
    """
    Immutable audit trail for all platform decisions.
    Every prediction, portfolio change, and risk event is logged with
    cryptographic hashes for reproducibility and compliance.
    """

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._hash_chain: list[str] = []  # Tamper-evident chain

    @staticmethod
    def hash_data(data: Any) -> str:
        """Computes SHA-256 hash of any serializable data."""
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()[:16]

    def log_prediction(
        self,
        symbol: str,
        features: dict[str, Any],
        prediction: list[float],
        model_version: str,
        confidence_intervals: list[list[float]] | None = None,
        user_id: str | None = None,
    ) -> AuditRecord:
        """Logs a prediction decision."""
        feature_hash = self.hash_data(features)
        audit_id = f"pred_{int(time.time() * 1000)}_{feature_hash[:8]}"

        record = AuditRecord(
            audit_id=audit_id,
            timestamp=time.time(),
            decision_type="prediction",
            model_version=model_version,
            feature_snapshot_hash=feature_hash,
            input_summary={"symbol": symbol, "feature_count": len(features)},
            output_summary={
                "predictions": prediction,
                "confidence_intervals": confidence_intervals,
            },
            user_id=user_id,
        )

        self._append(record)
        return record

    def log_portfolio_rebalance(
        self,
        weights: dict[str, float],
        method: str,
        risk_metrics: dict[str, float],
        user_id: str | None = None,
    ) -> AuditRecord:
        """Logs a portfolio rebalance decision."""
        feature_hash = self.hash_data(weights)
        audit_id = f"rebal_{int(time.time() * 1000)}_{feature_hash[:8]}"

        record = AuditRecord(
            audit_id=audit_id,
            timestamp=time.time(),
            decision_type="portfolio_rebalance",
            model_version=method,
            feature_snapshot_hash=feature_hash,
            input_summary={"assets": list(weights.keys()), "method": method},
            output_summary={"weights": weights, "risk_metrics": risk_metrics},
            user_id=user_id,
        )

        self._append(record)
        return record

    def log_risk_override(
        self,
        breaker_name: str,
        reason: str,
        original_allocation: dict[str, float],
        overridden_allocation: dict[str, float],
    ) -> AuditRecord:
        """Logs a risk override event."""
        audit_id = f"risk_{int(time.time() * 1000)}_{breaker_name}"

        record = AuditRecord(
            audit_id=audit_id,
            timestamp=time.time(),
            decision_type="risk_override",
            model_version="deterministic_v1",
            feature_snapshot_hash=self.hash_data(original_allocation),
            input_summary={"breaker": breaker_name, "reason": reason},
            output_summary={
                "original": original_allocation,
                "overridden": overridden_allocation,
            },
        )

        self._append(record)
        return record

    def log_research_ingest(
        self,
        paper_id: str,
        title: str,
        verdict: str,
        facts_count: int,
    ) -> AuditRecord:
        """Logs a research paper ingestion event."""
        audit_id = f"research_{int(time.time() * 1000)}_{paper_id[:16]}"

        record = AuditRecord(
            audit_id=audit_id,
            timestamp=time.time(),
            decision_type="research_ingest",
            model_version="multi_agent_v1",
            feature_snapshot_hash=self.hash_data({"paper_id": paper_id, "title": title}),
            input_summary={"paper_id": paper_id, "title": title},
            output_summary={"verdict": verdict, "facts_extracted": facts_count},
        )

        self._append(record)
        return record

    def _append(self, record: AuditRecord) -> None:
        """Appends a record and updates the hash chain."""
        self._records.append(record)

        # Compute chain hash: H(previous_hash + current_record_hash)
        prev_hash = self._hash_chain[-1] if self._hash_chain else "genesis"
        record_hash = self.hash_data(record.model_dump())
        chain_hash = hashlib.sha256(f"{prev_hash}{record_hash}".encode()).hexdigest()[:16]
        self._hash_chain.append(chain_hash)

    def get_records(
        self,
        decision_type: str | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]:
        """Retrieves audit records with optional filtering."""
        records = self._records
        if decision_type:
            records = [r for r in records if r.decision_type == decision_type]
        return records[-limit:]

    def verify_chain_integrity(self) -> bool:
        """Verifies the hash chain has not been tampered with."""
        if len(self._records) != len(self._hash_chain):
            return False

        prev_hash = "genesis"
        for i, record in enumerate(self._records):
            record_hash = self.hash_data(record.model_dump())
            expected_chain = hashlib.sha256(f"{prev_hash}{record_hash}".encode()).hexdigest()[:16]
            if self._hash_chain[i] != expected_chain:
                return False
            prev_hash = expected_chain

        return True

    @property
    def total_records(self) -> int:
        return len(self._records)


# Global singleton
audit_logger = AuditLogger()
