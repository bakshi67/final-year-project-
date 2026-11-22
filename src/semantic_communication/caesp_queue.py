"""
CAESP (Confidence-Aware Explainable Semantic Prioritization) Queue.
Implements deterministic four-key priority queueing, baseline policy queues
(FIFO, Confidence-Only, Severity-Only, CAESP), and guarantees 100% event preservation.
"""

from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field, ConfigDict

from src.semantic_communication.eshe_schema import ESHEEvent
from src.semantic_communication.caesp_scorer import (
    CAESPScorer,
    CAESPScoreResult,
    CAESPConfig,
    CAESPTier,
)


class PrioritizedESHEEvent(BaseModel):
    """
    Container packaging the original, unmodified ESHEEvent with its
    deterministic CAESP score result and enqueue provenance.
    """
    model_config = ConfigDict(extra="forbid")

    event: ESHEEvent
    score_result: CAESPScoreResult
    enqueued_at_iso: str
    sequence_id: int = Field(..., ge=0, description="Monotonic enqueue counter for stable FIFO tie-breaking")


class CAESPEventQueue:
    """
    Deterministic Priority Queue implementing the approved 4-key sort hierarchy:
    1. Tier Rank descending (MANUAL_REVIEW_REQUIRED: 3 > HIGH: 2 > NORMAL: 1 > DEFERRED: 0)
    2. Composite Priority Score descending
    3. Timestamp ascending (FIFO preservation)
    4. Event ID lexicographical ascending (deterministic edge tie-break)

    Preservation Guarantee: Every event is preserved; zero events are dropped or merged.
    """

    def __init__(self, scorer: Optional[CAESPScorer] = None):
        self.scorer = scorer or CAESPScorer()
        self._events: List[PrioritizedESHEEvent] = []
        self._seq_counter: int = 0

    def enqueue(
        self,
        event: ESHEEvent,
        baseline_rr: Optional[float] = None
    ) -> PrioritizedESHEEvent:
        """Scores and enqueues an ESHEEvent without modifying the original event."""
        score_res = self.scorer.score_event(event, baseline_rr=baseline_rr)
        now_iso = datetime.now(timezone.utc).isoformat()

        prioritized = PrioritizedESHEEvent(
            event=event,
            score_result=score_res,
            enqueued_at_iso=now_iso,
            sequence_id=self._seq_counter
        )
        self._seq_counter += 1
        self._events.append(prioritized)
        self._reorder()
        return prioritized

    def enqueue_batch(
        self,
        events: List[ESHEEvent],
        baseline_rr: Optional[float] = None
    ) -> List[PrioritizedESHEEvent]:
        """Enqueues a batch of events and sorts them deterministically."""
        added = []
        for ev in events:
            score_res = self.scorer.score_event(ev, baseline_rr=baseline_rr)
            now_iso = datetime.now(timezone.utc).isoformat()
            prioritized = PrioritizedESHEEvent(
                event=ev,
                score_result=score_res,
                enqueued_at_iso=now_iso,
                sequence_id=self._seq_counter
            )
            self._seq_counter += 1
            self._events.append(prioritized)
            added.append(prioritized)
        self._reorder()
        return added

    def _reorder(self) -> None:
        """
        Sorts internal event list using the deterministic 4-key hierarchy:
        - Key 1: -tier_rank (descending)
        - Key 2: -(composite_score if not None else -1.0) (descending)
        - Key 3: event.timestamp (ascending ISO 8601 string)
        - Key 4: event.event_id (lexicographical ascending)
        - Tie-break: sequence_id (monotonic ascending)
        """
        def sort_key(item: PrioritizedESHEEvent):
            tier_rank = item.score_result.tier_rank
            score = item.score_result.composite_score
            score_val = score if score is not None else -1.0
            ts = item.event.timestamp
            eid = item.event.event_id
            seq = item.sequence_id
            return (-tier_rank, -score_val, ts, eid, seq)

        self._events.sort(key=sort_key)

    def peek(self) -> Optional[PrioritizedESHEEvent]:
        """Returns the highest priority event without removing it."""
        return self._events[0] if self._events else None

    def dequeue(self) -> Optional[PrioritizedESHEEvent]:
        """Removes and returns the highest priority event from the queue."""
        return self._events.pop(0) if self._events else None

    def to_ordered_list(self) -> List[PrioritizedESHEEvent]:
        """Returns a snapshot of currently queued events in priority order."""
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def clear(self) -> None:
        """Clears all events from the queue."""
        self._events.clear()
        self._seq_counter = 0


# =====================================================================
# Comparative Baseline Queues for Empirical Benchmark Experiments
# =====================================================================

class FIFOEventQueue:
    """Standard sequential FIFO queue (ordered strictly by timestamp, then sequence_id)."""

    def __init__(self):
        self._events: List[Tuple[ESHEEvent, int]] = []
        self._seq: int = 0

    def enqueue(self, event: ESHEEvent) -> None:
        self._events.append((event, self._seq))
        self._seq += 1
        self._events.sort(key=lambda x: (x[0].timestamp, x[1]))

    def to_ordered_list(self) -> List[ESHEEvent]:
        return [x[0] for x in self._events]

    def dequeue(self) -> Optional[ESHEEvent]:
        return self._events.pop(0)[0] if self._events else None

    def __len__(self) -> int:
        return len(self._events)


class ConfidenceOnlyEventQueue:
    """Confidence-only queue (orders by lowest uncertainty sigma ascending / highest confidence first)."""

    def __init__(self):
        self._events: List[Tuple[ESHEEvent, int]] = []
        self._seq: int = 0

    def enqueue(self, event: ESHEEvent) -> None:
        self._events.append((event, self._seq))
        self._seq += 1
        # Sort by: sigma ascending (lowest uncertainty first). If sigma is None, sort last (+inf).
        def sort_key(x):
            sig = x[0].model_uncertainty_sigma
            sig_val = sig if (sig is not None and sig >= 0.0) else 9999.0
            return (sig_val, x[0].timestamp, x[1])

        self._events.sort(key=sort_key)

    def to_ordered_list(self) -> List[ESHEEvent]:
        return [x[0] for x in self._events]

    def dequeue(self) -> Optional[ESHEEvent]:
        return self._events.pop(0)[0] if self._events else None

    def __len__(self) -> int:
        return len(self._events)


class SeverityOnlyEventQueue:
    """Severity-only queue (orders strictly by rate deviation from 16 bpm descending)."""

    def __init__(self):
        self._events: List[Tuple[ESHEEvent, int]] = []
        self._seq: int = 0

    def enqueue(self, event: ESHEEvent) -> None:
        self._events.append((event, self._seq))
        self._seq += 1
        # Sort by: |rr - 16| descending. If rr is None, sort last (-1.0).
        def sort_key(x):
            rr = x[0].predicted_rr_bpm
            dev = abs(rr - 16.0) if rr is not None else -1.0
            return (-dev, x[0].timestamp, x[1])

        self._events.sort(key=sort_key)

    def to_ordered_list(self) -> List[ESHEEvent]:
        return [x[0] for x in self._events]

    def dequeue(self) -> Optional[ESHEEvent]:
        return self._events.pop(0)[0] if self._events else None

    def __len__(self) -> int:
        return len(self._events)
