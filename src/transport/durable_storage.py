"""
Durable SQLite-backed storage for MQTT Semantic Telemetry.
Provides crash-resilient publisher outbox, persistent receiver deduplication tracking,
and dead-letter recording for invalid or unprocessable health events.
"""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

from src.transport.mqtt_config import DeadLetterRecord, ApplicationAck, AckStatus


class DurableOutbox:
    """
    Persistent, crash-resilient publisher outbox backed by SQLite.
    Stores unacknowledged ESHE events across application restarts.
    Enforces CAESP 4-key priority ordering during retrieval.
    Events are removed ONLY upon receiving a verified application-level ACK.
    """

    def __init__(self, db_path: str = ":memory:", max_capacity: int = 10000):
        self.db_path = db_path
        self.max_capacity = max_capacity
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_db(self) -> None:
        with self._lock:
            conn = self._get_connection()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS outbox_events (
                    event_id TEXT PRIMARY KEY,
                    tier_rank INTEGER NOT NULL,
                    composite_score REAL,
                    timestamp_iso TEXT NOT NULL,
                    sequence_id INTEGER NOT NULL,
                    payload_str TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    status TEXT NOT NULL, -- 'PENDING', 'IN_FLIGHT', 'ACKNOWLEDGED', 'FAILED'
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at_iso TEXT NOT NULL,
                    last_attempt_at_iso TEXT
                );
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_outbox_schedule 
                ON outbox_events(status, tier_rank DESC, composite_score DESC, timestamp_iso ASC, event_id ASC);
            """)
            conn.commit()

    def enqueue(
        self,
        event_id: str,
        tier_rank: int,
        composite_score: Optional[float],
        timestamp_iso: str,
        sequence_id: int,
        payload_str: str,
        topic: str
    ) -> bool:
        """
        Durable insert of a new event into the outbox.
        Rejects enqueue with backpressure if max_capacity is reached.
        """
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT COUNT(*) as count FROM outbox_events WHERE status IN ('PENDING', 'IN_FLIGHT');")
                count = cur.fetchone()["count"]
                if count >= self.max_capacity:
                    raise OverflowError(f"Durable outbox capacity reached ({self.max_capacity} pending events). Backpressure engaged.")

                now_iso = datetime.now(timezone.utc).isoformat()
                score_val = composite_score if composite_score is not None else -1.0
                conn.execute("""
                    INSERT OR REPLACE INTO outbox_events (
                        event_id, tier_rank, composite_score, timestamp_iso, sequence_id,
                        payload_str, topic, status, attempts, created_at_iso, last_attempt_at_iso
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, ?, NULL);
                """, (event_id, tier_rank, score_val, timestamp_iso, sequence_id, payload_str, topic, now_iso))
                conn.commit()
                return True

    def get_next_pending(self) -> Optional[Dict[str, Any]]:
        """
        Fetches the highest-priority PENDING event according to the deterministic CAESP 4-key hierarchy:
        1. tier_rank DESC
        2. composite_score DESC
        3. timestamp_iso ASC
        4. event_id ASC
        """
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("""
                    SELECT event_id, tier_rank, composite_score, timestamp_iso, sequence_id,
                           payload_str, topic, attempts
                    FROM outbox_events
                    WHERE status = 'PENDING'
                    ORDER BY tier_rank DESC, composite_score DESC, timestamp_iso ASC, event_id ASC
                    LIMIT 1;
                """)
                row = cur.fetchone()
                if row:
                    return dict(row)
                return None

    def mark_in_flight(self, event_id: str) -> None:
        """Marks event as in-flight during active network dispatch."""
        with self._lock:
            with self._get_connection() as conn:
                now_iso = datetime.now(timezone.utc).isoformat()
                conn.execute("""
                    UPDATE outbox_events
                    SET status = 'IN_FLIGHT',
                        attempts = attempts + 1,
                        last_attempt_at_iso = ?
                    WHERE event_id = ?;
                """, (now_iso, event_id))
                conn.commit()

    def requeue_in_flight(self) -> int:
        """
        Requeues all IN_FLIGHT events back to PENDING.
        Invoked upon reconnect or timeout, restoring original CAESP priority.
        """
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("UPDATE outbox_events SET status = 'PENDING' WHERE status = 'IN_FLIGHT';")
                conn.commit()
                return cur.rowcount

    def mark_acknowledged(self, event_id: str) -> bool:
        """
        Removes or marks event as ACKNOWLEDGED upon receiving a valid ApplicationAck.
        PUBACK alone does NOT remove an event.
        """
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("DELETE FROM outbox_events WHERE event_id = ?;", (event_id,))
                conn.commit()
                return cur.rowcount > 0

    def mark_failed(self, event_id: str) -> None:
        """Marks event as permanently failed after exhausting retry attempts."""
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("UPDATE outbox_events SET status = 'FAILED' WHERE event_id = ?;", (event_id,))
                conn.commit()

    def get_pending_count(self) -> int:
        """Returns total count of events awaiting transmission or application ACK."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT COUNT(*) as count FROM outbox_events WHERE status IN ('PENDING', 'IN_FLIGHT');")
                return cur.fetchone()["count"]

    def get_all_pending_ids(self) -> List[str]:
        """Returns list of pending event IDs in deterministic priority order."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("""
                    SELECT event_id
                    FROM outbox_events
                    WHERE status IN ('PENDING', 'IN_FLIGHT')
                    ORDER BY tier_rank DESC, composite_score DESC, timestamp_iso ASC, event_id ASC;
                """)
                return [r["event_id"] for r in cur.fetchall()]

    def clear(self) -> None:
        """Clears all records in outbox (testing utility)."""
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM outbox_events;")
                conn.commit()


class DurableReceiverStore:
    """
    Persistent receiver-side store for deduplication tracking and dead-letter capture.
    Guarantees duplicate QoS 1 deliveries are idempotently recognized and rejected
    even across process restarts.
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_db(self) -> None:
        with self._lock:
            conn = self._get_connection()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS processed_events (
                    event_id TEXT PRIMARY KEY,
                    received_at_iso TEXT NOT NULL,
                    status TEXT NOT NULL, -- 'SUCCESS' or 'FAILED_VALIDATION'
                    topic TEXT NOT NULL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS dead_letters (
                    record_id TEXT PRIMARY KEY,
                    raw_payload_str TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    error_reason TEXT NOT NULL,
                    received_at_iso TEXT NOT NULL
                );
            """)
            conn.commit()

    def is_processed(self, event_id: str) -> bool:
        """Checks if event has already been successfully processed."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT 1 FROM processed_events WHERE event_id = ? AND status = 'SUCCESS';", (event_id,))
                return cur.fetchone() is not None

    def record_success(self, event_id: str, topic: str) -> None:
        """Durably records an event as successfully validated and processed."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO processed_events (event_id, received_at_iso, status, topic)
                    VALUES (?, ?, 'SUCCESS', ?);
                """, (event_id, now_iso, topic))
                conn.commit()

    def record_dead_letter(self, record_id: str, raw_payload_str: str, topic: str, error_reason: str) -> None:
        """Durably preserves an unparseable or schema-violating payload for auditing."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO dead_letters (record_id, raw_payload_str, topic, error_reason, received_at_iso)
                    VALUES (?, ?, ?, ?, ?);
                """, (record_id, raw_payload_str, topic, error_reason, now_iso))
                conn.commit()

    def get_processed_count(self) -> int:
        """Returns total count of processed unique events."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT COUNT(*) as count FROM processed_events WHERE status = 'SUCCESS';")
                return cur.fetchone()["count"]

    def get_dead_letters(self) -> List[DeadLetterRecord]:
        """Returns all recorded dead-letter payloads."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT record_id, topic, raw_payload_str, error_reason, received_at_iso FROM dead_letters;")
                return [DeadLetterRecord(**dict(row)) for row in cur.fetchall()]

    def clear(self) -> None:
        """Clears all records (testing utility)."""
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM processed_events;")
                conn.execute("DELETE FROM dead_letters;")
                conn.commit()
