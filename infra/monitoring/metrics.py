"""
MEYNIMF Observability & Metrics Layer.
Prometheus-compatible metrics collection for system and financial KPIs.
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class MetricPoint:
    """A single metric data point."""
    name: str
    value: float
    labels: dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    metric_type: str = "gauge"  # gauge, counter, histogram


class MetricsCollector:
    """
    Collects and exposes Prometheus-compatible metrics.
    Tracks system metrics (latency, CPU) and financial KPIs (ECE, PSI, Sharpe, Max Drawdown).
    """

    def __init__(self) -> None:
        self._counters: dict[str, float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)
        self._metric_history: list[MetricPoint] = []

    def increment_counter(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        """Increments a counter metric."""
        key = self._make_key(name, labels)
        self._counters[key] += value
        self._record(name, self._counters[key], labels or {}, "counter")

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """Sets a gauge metric value."""
        key = self._make_key(name, labels)
        self._gauges[key] = value
        self._record(name, value, labels or {}, "gauge")

    def observe_histogram(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """Records a histogram observation."""
        key = self._make_key(name, labels)
        self._histograms[key].append(value)
        self._record(name, value, labels or {}, "histogram")

    def get_counter(self, name: str, labels: dict[str, str] | None = None) -> float:
        """Returns the current counter value."""
        return self._counters.get(self._make_key(name, labels), 0.0)

    def get_gauge(self, name: str, labels: dict[str, str] | None = None) -> float | None:
        """Returns the current gauge value."""
        return self._gauges.get(self._make_key(name, labels))

    def get_histogram_summary(self, name: str, labels: dict[str, str] | None = None) -> dict[str, float]:
        """Returns histogram summary statistics."""
        key = self._make_key(name, labels)
        values = self._histograms.get(key, [])
        if not values:
            return {"count": 0, "sum": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}

        import numpy as np
        arr = np.array(values)
        return {
            "count": float(len(values)),
            "sum": float(np.sum(arr)),
            "avg": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
        }

    def export_prometheus(self) -> str:
        """Exports all metrics in Prometheus text format."""
        lines: list[str] = []

        for key, value in self._counters.items():
            name, label_str = self._parse_key(key)
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name}{label_str} {value}")

        for key, value in self._gauges.items():
            name, label_str = self._parse_key(key)
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name}{label_str} {value}")

        for key, values in self._histograms.items():
            if values:
                name, label_str = self._parse_key(key)
                lines.append(f"# TYPE {name} histogram")
                lines.append(f"{name}_count{label_str} {len(values)}")
                lines.append(f"{name}_sum{label_str} {sum(values)}")

        return "\n".join(lines) + "\n"

    def _record(self, name: str, value: float, labels: dict[str, str], metric_type: str) -> None:
        """Records a metric point in history."""
        self._metric_history.append(MetricPoint(
            name=name, value=value, labels=labels, metric_type=metric_type,
        ))

    @staticmethod
    def _make_key(name: str, labels: dict[str, str] | None = None) -> str:
        """Creates a unique key from metric name and labels."""
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"

    @staticmethod
    def _parse_key(key: str) -> tuple[str, str]:
        """Parses a key back into name and label string."""
        if "{" in key:
            name = key.split("{")[0]
            label_content = key.split("{")[1].rstrip("}")
            pairs = [p.split("=") for p in label_content.split(",")]
            label_str = ",".join(f'{k}="{v}"' for k, v in pairs)
            return name, "{" + label_str + "}"
        return key, ""

    # Financial KPI convenience methods
    def record_prediction_latency(self, latency_ms: float) -> None:
        """Records prediction API latency."""
        self.observe_histogram("meynimf_prediction_latency_ms", latency_ms)

    def record_ece(self, ece: float) -> None:
        """Records Expected Calibration Error."""
        self.set_gauge("meynimf_model_ece", ece)

    def record_psi(self, psi: float, model: str = "default") -> None:
        """Records Population Stability Index."""
        self.set_gauge("meynimf_model_psi", psi, {"model": model})

    def record_sharpe(self, sharpe: float, portfolio: str = "main") -> None:
        """Records portfolio Sharpe ratio."""
        self.set_gauge("meynimf_portfolio_sharpe", sharpe, {"portfolio": portfolio})

    def record_max_drawdown(self, drawdown: float, portfolio: str = "main") -> None:
        """Records maximum drawdown."""
        self.set_gauge("meynimf_portfolio_max_drawdown", drawdown, {"portfolio": portfolio})

    def record_circuit_breaker(self, breaker_name: str, status: str) -> None:
        """Records circuit breaker status change."""
        self.increment_counter("meynimf_circuit_breaker_trips", 1.0, {"breaker": breaker_name, "status": status})


# Global singleton
metrics = MetricsCollector()
