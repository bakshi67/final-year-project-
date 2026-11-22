"""
Communication Metrics and PII-Sanitized Telemetry Logging.
Tracks delivery latency, payload footprints, duplicate filtration, and error rates.
Ensures zero exposure of direct patient identifiers, clinical explanations, or waveform samples.
"""

import threading
import time
from typing import Dict, List, Any, Optional


class TransportMetricsTracker:
    """
    Thread-safe metrics accumulator for MQTT semantic communication.
    Tracks throughput, delivery latency, duplicate suppression, and reliability statistics.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.messages_enqueued: int = 0
        self.messages_published: int = 0
        self.broker_pubacks_received: int = 0
        self.application_acks_received: int = 0
        self.application_nacks_received: int = 0
        self.retries_attempted: int = 0
        self.duplicates_filtered: int = 0
        self.dead_letters_recorded: int = 0
        self.reconnections_count: int = 0
        self.total_bytes_sent: int = 0
        self.total_bytes_received: int = 0
        self.latencies_ms: List[float] = []

    def record_enqueue(self, size_bytes: int) -> None:
        with self._lock:
            self.messages_enqueued += 1

    def record_publish(self, size_bytes: int) -> None:
        with self._lock:
            self.messages_published += 1
            self.total_bytes_sent += size_bytes

    def record_puback(self) -> None:
        with self._lock:
            self.broker_pubacks_received += 1

    def record_app_ack(self, latency_ms: Optional[float] = None) -> None:
        with self._lock:
            self.application_acks_received += 1
            if latency_ms is not None and latency_ms >= 0.0:
                self.latencies_ms.append(latency_ms)

    def record_app_nack(self) -> None:
        with self._lock:
            self.application_nacks_received += 1

    def record_retry(self) -> None:
        with self._lock:
            self.retries_attempted += 1

    def record_duplicate(self) -> None:
        with self._lock:
            self.duplicates_filtered += 1

    def record_dead_letter(self) -> None:
        with self._lock:
            self.dead_letters_recorded += 1

    def record_reconnection(self) -> None:
        with self._lock:
            self.reconnections_count += 1

    def record_receive(self, size_bytes: int) -> None:
        with self._lock:
            self.total_bytes_received += size_bytes

    def get_summary(self) -> Dict[str, Any]:
        """Returns consolidated communication performance metrics."""
        with self._lock:
            n_lats = len(self.latencies_ms)
            if n_lats > 0:
                s_lats = sorted(self.latencies_ms)
                mean_lat = sum(s_lats) / n_lats
                min_lat = s_lats[0]
                max_lat = s_lats[-1]
                p95_lat = s_lats[int(0.95 * n_lats)] if n_lats >= 20 else s_lats[-1]
            else:
                mean_lat = min_lat = max_lat = p95_lat = 0.0

            success_rate = (
                (self.application_acks_received / self.messages_enqueued * 100.0)
                if self.messages_enqueued > 0 else 100.0
            )

            return {
                "messages_enqueued": self.messages_enqueued,
                "messages_published": self.messages_published,
                "broker_pubacks_received": self.broker_pubacks_received,
                "application_acks_received": self.application_acks_received,
                "application_nacks_received": self.application_nacks_received,
                "retries_attempted": self.retries_attempted,
                "duplicates_filtered": self.duplicates_filtered,
                "dead_letters_recorded": self.dead_letters_recorded,
                "reconnections_count": self.reconnections_count,
                "total_bytes_sent": self.total_bytes_sent,
                "total_bytes_received": self.total_bytes_received,
                "avg_payload_bytes_sent": (
                    round(self.total_bytes_sent / self.messages_published, 1)
                    if self.messages_published > 0 else 0.0
                ),
                "delivery_success_rate_pct": round(success_rate, 2),
                "latency_ms": {
                    "count": n_lats,
                    "mean": round(mean_lat, 2),
                    "min": round(min_lat, 2),
                    "max": round(max_lat, 2),
                    "p95": round(p95_lat, 2),
                }
            }

    def reset(self) -> None:
        with self._lock:
            self.messages_enqueued = 0
            self.messages_published = 0
            self.broker_pubacks_received = 0
            self.application_acks_received = 0
            self.application_nacks_received = 0
            self.retries_attempted = 0
            self.duplicates_filtered = 0
            self.dead_letters_recorded = 0
            self.reconnections_count = 0
            self.total_bytes_sent = 0
            self.total_bytes_received = 0
            self.latencies_ms.clear()
