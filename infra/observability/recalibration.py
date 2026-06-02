"""
MEYNIMF Live Recalibration Trigger.
Connects model drift detection events to automated retraining pipelines.
"""

import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum


class RecalibrationStatus(StrEnum):
    """Status of a recalibration job."""
    IDLE = "idle"
    TRIGGERED = "triggered"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RecalibrationJob:
    """A model recalibration job."""
    job_id: str
    model_name: str
    trigger_reason: str
    status: RecalibrationStatus = RecalibrationStatus.TRIGGERED
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    new_model_version: str | None = None
    error_message: str | None = None


class LiveRecalibrationTrigger:
    """
    Monitors drift events and automatically triggers model recalibration.
    In production, dispatches to Celery/Kubeflow pipelines.
    """

    def __init__(
        self,
        psi_threshold: float = 0.25,
        ece_threshold: float = 0.05,
        cooldown_seconds: float = 3600,
    ):
        self.psi_threshold = psi_threshold
        self.ece_threshold = ece_threshold
        self.cooldown_seconds = cooldown_seconds
        self._jobs: list[RecalibrationJob] = []
        self._last_trigger_time: float = 0.0
        self._handlers: list[Callable[[RecalibrationJob], None]] = []
        self._job_counter: int = 0

    def register_handler(self, handler: Callable[[RecalibrationJob], None]) -> None:
        """Registers a handler to execute on recalibration trigger."""
        self._handlers.append(handler)

    def check_and_trigger(
        self,
        psi: float,
        ece: float,
        model_name: str = "default",
    ) -> RecalibrationJob | None:
        """
        Checks drift metrics and triggers recalibration if thresholds exceeded.
        """
        trigger_reason = ""

        if psi >= self.psi_threshold:
            trigger_reason = f"PSI {psi:.4f} exceeds threshold {self.psi_threshold}"
        elif ece >= self.ece_threshold:
            trigger_reason = f"ECE {ece:.4f} exceeds threshold {self.ece_threshold}"

        if not trigger_reason:
            return None

        # Cooldown check
        now = time.time()
        if now - self._last_trigger_time < self.cooldown_seconds:
            return None

        # Create job
        self._job_counter += 1
        job = RecalibrationJob(
            job_id=f"recal_{self._job_counter}_{int(now)}",
            model_name=model_name,
            trigger_reason=trigger_reason,
        )

        self._jobs.append(job)
        self._last_trigger_time = now

        # Notify handlers
        for handler in self._handlers:
            with contextlib.suppress(Exception):
                handler(job)

        return job

    def complete_job(self, job_id: str, new_version: str) -> bool:
        """Marks a recalibration job as completed."""
        for job in self._jobs:
            if job.job_id == job_id:
                job.status = RecalibrationStatus.COMPLETED
                job.completed_at = time.time()
                job.new_model_version = new_version
                return True
        return False

    def fail_job(self, job_id: str, error: str) -> bool:
        """Marks a recalibration job as failed."""
        for job in self._jobs:
            if job.job_id == job_id:
                job.status = RecalibrationStatus.FAILED
                job.completed_at = time.time()
                job.error_message = error
                return True
        return False

    def get_active_jobs(self) -> list[RecalibrationJob]:
        """Returns currently active (non-terminal) jobs."""
        return [
            j for j in self._jobs
            if j.status in (RecalibrationStatus.TRIGGERED, RecalibrationStatus.IN_PROGRESS)
        ]

    def get_job_history(self, limit: int = 50) -> list[RecalibrationJob]:
        """Returns recent job history."""
        return self._jobs[-limit:]

    @property
    def total_jobs(self) -> int:
        return len(self._jobs)
