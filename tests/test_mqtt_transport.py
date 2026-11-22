"""
Comprehensive Unit and Integration Tests for Milestone 8: MQTT Semantic Telemetry Transport.
Covers:
1. Topic derivation & opaque pseudonymization (no raw patient IDs in topics).
2. Serialization round-trips over MQTT (Canonical, Compact, Compressed).
3. CAESP priority-ordered transmission.
4. Stop-and-wait single in-flight deterministic ordering.
5. Persistent outbox preservation across simulated restarts.
6. True Application-level ACK separation (PUBACK alone does not clear outbox).
7. Persistent receiver deduplication & idempotency.
8. Broker disconnect and reconnection resilience with zero event loss.
9. Dead-letter queue capture and invalid payload rejection.
10. Strict Live vs. Research privacy boundary enforcement.
11. Zero raw waveform leakage check.
12. Urgent vs. routine telemetry topic routing.
"""

import json
import pytest
from datetime import datetime, timezone
from pathlib import Path

from src.semantic_communication.eshe_schema import (
    ESHEEvent,
    ESHEEventType,
    SignalQualitySummary,
    XAIEvidenceSummary,
    OriginalSignalReference,
    ESHEResearchMetadata,
)
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.semantic_communication.caesp_scorer import CAESPScorer, CAESPTier
from src.transport.mqtt_config import (
    MQTTTransportConfig,
    TransportQoS,
    ApplicationAck,
    AckStatus,
    generate_patient_pseudonym,
)
from src.transport.durable_storage import DurableOutbox, DurableReceiverStore
from src.transport.mock_broker import MockMQTTBroker, topic_matches
from src.transport.telemetry_metrics import TransportMetricsTracker
from src.transport.mqtt_publisher import CAESPMQTTPublisher
from src.transport.mqtt_subscriber import ESHEMQTTSubscriber


def _make_test_event(
    event_id: str = "eshe_test_001",
    patient_id: str = "s29125",
    pipeline_mode: str = "LIVE_INFERENCE",
    rr: float = 16.0,
    sigma: float = 1.4,
    ecg_sqi: float = 0.95,
    ppg_sqi: float = 0.90,
    requires_review: bool = False,
    is_ood: bool = False,
    include_research_metadata: bool = False
) -> ESHEEvent:
    """Helper to construct a validated ESHEEvent for transport tests."""
    sq = SignalQualitySummary(
        ecg_composite_sqi=ecg_sqi,
        ecg_quality_tier="OPTIMAL" if ecg_sqi >= 0.70 else "DEGRADED",
        ppg_composite_sqi=ppg_sqi,
        ppg_quality_tier="OPTIMAL" if ppg_sqi >= 0.70 else "DEGRADED",
        is_usable=(ecg_sqi >= 0.50 and ppg_sqi >= 0.50),
        quality_alert=None if (ecg_sqi >= 0.50 and ppg_sqi >= 0.50) else "COMPROMISED",
        thresholds_note="Test note"
    )

    xai = XAIEvidenceSummary(
        ecg_rpeak_concentration_factor=3.5,
        ecg_peak_energy_ratio=0.82,
        ppg_pulse_concentration_factor=1.3,
        ppg_pulse_energy_ratio=0.28,
        completeness_residual_bpm=0.001,
        baseline_type="zero",
        attribution_summary="Test XAI attribution"
    )

    sig_ref = OriginalSignalReference(
        recording_id="bidmc43",
        patient_id=patient_id,
        window_index=6,
        sampling_rate_hz=125.0,
        duration_sec=30.0,
        storage_uri="telemetry://bidmc/bidmc43/w6.npz",
        waveform_checksum_sha256="abc123sha256"
    )

    rmd = ESHEResearchMetadata(
        reference_rr_bpm=16.2,
        annotator_id="ANN_A",
        prediction_error_bpm=0.2,
        is_high_error_window=False,
        reference_pause_flag=False,
        prolonged_intervals_sec=[],
        research_disclaimer="RESEARCH ONLY"
    ) if include_research_metadata else None

    return ESHEEvent(
        event_id=event_id,
        schema_version="1.0.0",
        pipeline_mode=pipeline_mode,
        timestamp="2026-11-20T21:00:00+00:00",
        window_start_sec=90.0,
        window_end_sec=120.0,
        event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE,
        predicted_rr_bpm=rr,
        model_uncertainty_sigma=sigma,
        uncertainty_status="LOW",
        signal_quality=sq,
        available_modalities=["ECG", "PPG"],
        modality_status={"ECG": "NORMAL", "PPG": "NORMAL"},
        is_out_of_distribution=is_ood,
        validated_unimodal_model=False,
        explanation="Standard clinical explanation text.",
        xai_evidence=xai,
        requires_review=requires_review,
        review_reasons=["MANUAL_REVIEW_TRIGGER"] if requires_review else [],
        priority_inputs=["ECG"],
        source_model="CardioRespNet_v1",
        original_signal_reference=sig_ref,
        research_metadata=rmd
    )


# ---------------------------------------------------------------------
# 1. Privacy, Pseudonymization & Topic Routing Tests
# ---------------------------------------------------------------------

def test_opaque_patient_pseudonymization():
    """1. Verify raw patient IDs (e.g., s29125) are never exposed in plaintext topics."""
    raw_id = "s29125"
    pseudo = generate_patient_pseudonym(raw_id)

    # Must not contain raw ID substring
    assert raw_id not in pseudo
    assert pseudo.startswith("pt_")
    assert len(pseudo) == 15  # "pt_" + 12 hex chars

    # Determinism: same ID and salt produces same pseudonym
    assert generate_patient_pseudonym(raw_id) == pseudo

    # Different ID produces different pseudonym
    assert generate_patient_pseudonym("s29126") != pseudo


def test_topic_generation_and_routing():
    """2. Verify topic taxonomy separates urgent review from routine telemetry."""
    cfg = MQTTTransportConfig()

    telemetry_topic = cfg.get_telemetry_topic("LIVE_INFERENCE", "s29125")
    urgent_topic = cfg.get_urgent_topic("LIVE_INFERENCE", "s29125")

    assert "s29125" not in telemetry_topic
    assert "s29125" not in urgent_topic
    assert telemetry_topic.startswith("cardioresp/v1/live/patients/pt_")
    assert telemetry_topic.endswith("/telemetry")
    assert urgent_topic.endswith("/urgent")

    # Research mode topic prefix
    rsch_topic = cfg.get_telemetry_topic("RESEARCH_EVALUATION", "s29125")
    assert "/research/" in rsch_topic


def test_mqtt_wildcard_matching():
    """3. Verify MQTT wildcard topic matching for '+' and '#'."""
    pattern_all = "cardioresp/v1/+/patients/+/#"
    pattern_urgent = "cardioresp/v1/+/patients/+/urgent"

    pub_telemetry = "cardioresp/v1/live/patients/pt_abc123/telemetry"
    pub_urgent = "cardioresp/v1/live/patients/pt_abc123/urgent"
    pub_rsch_urgent = "cardioresp/v1/research/patients/pt_xyz789/urgent"

    assert topic_matches(pattern_all, pub_telemetry)
    assert topic_matches(pattern_all, pub_urgent)
    assert topic_matches(pattern_all, pub_rsch_urgent)

    assert topic_matches(pattern_urgent, pub_urgent)
    assert topic_matches(pattern_urgent, pub_rsch_urgent)
    assert not topic_matches(pattern_urgent, pub_telemetry)


# ---------------------------------------------------------------------
# 2. Persistence and Outbox Restart Resilience
# ---------------------------------------------------------------------

def test_durable_outbox_restart_persistence(tmp_path: Path):
    """4. Verify pending events survive publisher application restart."""
    db_file = str(tmp_path / "test_outbox.db")
    outbox_1 = DurableOutbox(db_path=db_file)

    outbox_1.enqueue(
        event_id="ev_001",
        tier_rank=3,
        composite_score=85.0,
        timestamp_iso="2026-11-20T21:00:00+00:00",
        sequence_id=0,
        payload_str='{"eid":"ev_001"}',
        topic="cardioresp/v1/live/patients/pt_01/urgent"
    )
    outbox_1.enqueue(
        event_id="ev_002",
        tier_rank=1,
        composite_score=45.0,
        timestamp_iso="2026-11-20T21:00:01+00:00",
        sequence_id=1,
        payload_str='{"eid":"ev_002"}',
        topic="cardioresp/v1/live/patients/pt_01/telemetry"
    )

    assert outbox_1.get_pending_count() == 2
    outbox_1.close()

    # Simulate application restart: instantiate a new DurableOutbox on same SQLite file
    outbox_2 = DurableOutbox(db_path=db_file)
    assert outbox_2.get_pending_count() == 2

    # Verify retrieval preserves CAESP 4-key sort order: Rank 3 before Rank 1
    next_ev = outbox_2.get_next_pending()
    assert next_ev is not None
    assert next_ev["event_id"] == "ev_001"
    assert next_ev["tier_rank"] == 3
    outbox_2.close()


def test_durable_outbox_backpressure():
    """5. Verify durable outbox triggers OverflowError on capacity exhaustion."""
    outbox = DurableOutbox(max_capacity=3)
    outbox.enqueue("e1", 1, 10.0, "ts", 0, "p1", "t1")
    outbox.enqueue("e2", 1, 10.0, "ts", 1, "p2", "t1")
    outbox.enqueue("e3", 1, 10.0, "ts", 2, "p3", "t1")

    with pytest.raises(OverflowError, match="Durable outbox capacity reached"):
        outbox.enqueue("e4", 1, 10.0, "ts", 3, "p4", "t1")


# ---------------------------------------------------------------------
# 3. Application-Level ACK vs. Broker PUBACK Separation
# ---------------------------------------------------------------------

def test_puback_alone_does_not_clear_outbox():
    """6. Verify broker-level PUBACK alone does NOT remove an event; ApplicationAck is required."""
    broker = MockMQTTBroker()
    outbox = DurableOutbox()
    metrics = TransportMetricsTracker()
    publisher = CAESPMQTTPublisher(mock_broker=broker, outbox=outbox, metrics=metrics)

    ev = _make_test_event(event_id="ev_puback_test")
    publisher.enqueue_event(ev)
    assert outbox.get_pending_count() == 1

    # Step transmission: publishes to broker, triggers broker on_publish (PUBACK)
    dispatched_id = publisher.step_transmission()
    assert dispatched_id == "ev_puback_test"

    # Broker PUBACK was recorded
    assert metrics.broker_pubacks_received == 1

    # CRITICAL: Event must STILL be in outbox (IN_FLIGHT) because ApplicationAck has not arrived!
    assert outbox.get_pending_count() == 1

    # Now deliver ApplicationAck from receiver
    ack = ApplicationAck(
        event_id="ev_puback_test",
        status=AckStatus.RECEIVED_AND_VALIDATED,
        receiver_id="test_rx",
        timestamp_iso=datetime.now(timezone.utc).isoformat()
    )
    publisher.handle_application_ack(ack.model_dump_json().encode("utf-8"))

    # Only now is event cleared from outbox
    assert outbox.get_pending_count() == 0
    assert metrics.application_acks_received == 1


def test_exact_application_ack_lifecycle_contract():
    """6b. Verify exact Milestone 8 ACK contract: RECEIVED_AND_VALIDATED, DUPLICATE_IGNORED, and failure states."""
    broker = MockMQTTBroker()
    outbox = DurableOutbox()
    metrics = TransportMetricsTracker()
    store = DurableReceiverStore()
    publisher = CAESPMQTTPublisher(mock_broker=broker, outbox=outbox, metrics=metrics)

    emitted_acks = []
    processed_events = []
    subscriber = ESHEMQTTSubscriber(
        mock_broker=broker,
        store=store,
        on_telemetry_event=lambda ev, t: processed_events.append(ev.event_id)
    )
    # Intercept _send_ack to record emitted ACKs
    orig_send_ack = subscriber._send_ack
    def recording_send_ack(eid, status, error_detail=None):
        emitted_acks.append((eid, status, error_detail))
        return orig_send_ack(eid, status, error_detail)
    subscriber._send_ack = recording_send_ack

    ev = _make_test_event(event_id="ev_ack_lifecycle_1")
    publisher.enqueue_event(ev)
    assert outbox.get_pending_count() == 1

    # 1. Step transmission: delivers through mock broker to subscriber, which emits RECEIVED_AND_VALIDATED
    # and publisher synchronously receives the correlated ACK, clearing the outbox.
    dispatched_id = publisher.step_transmission()
    assert dispatched_id == "ev_ack_lifecycle_1"
    assert len(processed_events) == 1
    assert processed_events[0] == "ev_ack_lifecycle_1"
    assert len(emitted_acks) == 1
    assert emitted_acks[0][0] == "ev_ack_lifecycle_1"
    assert emitted_acks[0][1] == AckStatus.RECEIVED_AND_VALIDATED
    assert emitted_acks[0][1].value == "RECEIVED_AND_VALIDATED"
    # Event successfully acknowledged and removed from outbox
    assert outbox.get_pending_count() == 0

    # 2. Duplicate delivery: deliver the same payload again
    topic = "cardioresp/v1/live/patients/pt_test/telemetry"
    payload = ESHESerializer.to_compact_json(ev).encode("utf-8")
    res_dup = subscriber.process_incoming_payload(topic, payload)
    assert res_dup is True
    # Downstream callback was NOT called a second time
    assert len(processed_events) == 1
    # Duplicate ACK emitted with DUPLICATE_IGNORED
    assert len(emitted_acks) == 2
    assert emitted_acks[1][0] == "ev_ack_lifecycle_1"
    assert emitted_acks[1][1] == AckStatus.DUPLICATE_IGNORED
    assert emitted_acks[1][1].value == "DUPLICATE_IGNORED"

    # Publisher handling DUPLICATE_IGNORED ack safely acknowledges
    ack_dup = ApplicationAck(
        event_id="ev_ack_lifecycle_1",
        status=AckStatus.DUPLICATE_IGNORED,
        receiver_id="test_rx",
        timestamp_iso=datetime.now(timezone.utc).isoformat()
    )
    # Stale/duplicate ACK doesn't crash or resurrect
    assert publisher.handle_application_ack(ack_dup.model_dump_json().encode("utf-8")) is False

    # 3. Invalid payload delivery: corrupt payload produces DEAD_LETTER and records dead-letter
    corrupt_payload = b'{"event_id": "ev_corrupt", "broken": true}'
    res_bad = subscriber.process_incoming_payload(topic, corrupt_payload)
    assert res_bad is False
    assert len(emitted_acks) == 3
    assert emitted_acks[2][0] == "unknown_event"
    assert emitted_acks[2][1] == AckStatus.DEAD_LETTER
    assert len(store.get_dead_letters()) == 1

    # 4. Publisher handling negative ACK (VALIDATION_FAILED): marks outbox failed, NOT acknowledged
    ev_failed = _make_test_event(event_id="ev_failed_test")
    # Temporarily disconnect subscriber so message stays in-flight waiting for ACK
    broker.disconnect_client(subscriber.config.client_id)
    publisher.enqueue_event(ev_failed)
    publisher.step_transmission()
    assert outbox.get_pending_count() == 1

    nack = ApplicationAck(
        event_id="ev_failed_test",
        status=AckStatus.VALIDATION_FAILED,
        receiver_id="test_rx",
        timestamp_iso=datetime.now(timezone.utc).isoformat(),
        error_detail="Validation error"
    )
    assert publisher.handle_application_ack(nack.model_dump_json().encode("utf-8")) is False
    assert outbox.get_pending_count() == 0  # No longer in-flight pending
    with outbox._get_connection() as conn:
        row = conn.execute("SELECT status FROM outbox_events WHERE event_id = ?", ("ev_failed_test",)).fetchone()
        assert row is not None
        assert row["status"] == "FAILED"




# ---------------------------------------------------------------------
# 4. Stop-and-Wait Single In-Flight Deterministic Priority Ordering
# ---------------------------------------------------------------------

def test_caesp_priority_ordered_transmission():
    """7. Verify CAESP priority determines transmission order (urgent Rank 3 before Rank 1/0)."""
    broker = MockMQTTBroker()
    outbox = DurableOutbox()
    publisher = CAESPMQTTPublisher(mock_broker=broker, outbox=outbox)

    # Subscribe receiver to track order of arrival
    dispatched_order = []
    subscriber = ESHEMQTTSubscriber(
        mock_broker=broker,
        on_telemetry_event=lambda ev, t: dispatched_order.append(ev.event_id),
        on_urgent_event=lambda ev, t: dispatched_order.append(ev.event_id)
    )

    # Enqueue in reverse priority order:
    # 1. Nominal event -> DEFERRED (Rank 0)
    ev_deferred = _make_test_event(event_id="ev_deferred", rr=16.0)
    # 2. Moderate event -> NORMAL_PRIORITY (Rank 1)
    ev_normal = _make_test_event(event_id="ev_normal", rr=21.0, sigma=1.5)
    # 3. Urgent event -> MANUAL_REVIEW_REQUIRED (Rank 3)
    ev_urgent = _make_test_event(event_id="ev_urgent", rr=16.0, requires_review=True)

    publisher.enqueue_event(ev_deferred)
    publisher.enqueue_event(ev_normal)
    publisher.enqueue_event(ev_urgent)

    # Step 1: Must dispatch ev_urgent first!
    p1 = publisher.step_transmission()
    assert p1 == "ev_urgent"

    # Step 2: Next highest priority is ev_normal
    p2 = publisher.step_transmission()
    assert p2 == "ev_normal"

    # Step 3: Lowest priority is ev_deferred
    p3 = publisher.step_transmission()
    assert p3 == "ev_deferred"

    assert dispatched_order == ["ev_urgent", "ev_normal", "ev_deferred"]


# ---------------------------------------------------------------------
# 5. Persistent Deduplication and Idempotency
# ---------------------------------------------------------------------

def test_persistent_receiver_deduplication():
    """8. Verify duplicate QoS 1 deliveries are idempotently ignored by receiver store."""
    broker = MockMQTTBroker()
    store = DurableReceiverStore()
    metrics = TransportMetricsTracker()

    processed_calls = []
    subscriber = ESHEMQTTSubscriber(
        mock_broker=broker,
        store=store,
        metrics=metrics,
        on_telemetry_event=lambda ev, t: processed_calls.append(ev.event_id)
    )

    ev = _make_test_event(event_id="ev_dup_test")
    payload = ESHESerializer.to_compact_json(ev).encode("utf-8")
    topic = "cardioresp/v1/live/patients/pt_test/telemetry"

    # First delivery: should process successfully
    res1 = subscriber.process_incoming_payload(topic, payload)
    assert res1 is True
    assert len(processed_calls) == 1
    assert store.is_processed("ev_dup_test")

    # Second delivery (network duplicate): must NOT invoke callback again
    res2 = subscriber.process_incoming_payload(topic, payload)
    assert res2 is True
    assert len(processed_calls) == 1  # Still 1, NOT 2
    assert metrics.duplicates_filtered == 1


# ---------------------------------------------------------------------
# 6. Reconnection and Backlog Recovery
# ---------------------------------------------------------------------

def test_reconnection_and_backlog_recovery():
    """9. Verify publisher connection drop requeues in-flight events and delivers upon reconnect."""
    broker = MockMQTTBroker()
    outbox = DurableOutbox()
    publisher = CAESPMQTTPublisher(mock_broker=broker, outbox=outbox)

    rx_events = []
    subscriber = ESHEMQTTSubscriber(
        mock_broker=broker,
        on_telemetry_event=lambda ev, t: rx_events.append(ev.event_id)
    )

    ev = _make_test_event(event_id="ev_reconnect_test")
    publisher.enqueue_event(ev)

    # Disconnect client
    publisher.disconnect()
    assert not publisher.is_connected()

    # Transmission step while disconnected must return None
    res = publisher.step_transmission()
    assert res is None
    assert len(rx_events) == 0

    # Reconnect
    publisher.connect()
    assert publisher.is_connected()

    # Step transmission after reconnect: should successfully dispatch
    res = publisher.step_transmission()
    assert res == "ev_reconnect_test"
    assert len(rx_events) == 1


# ---------------------------------------------------------------------
# 7. Dead-Letter Recording & Invalid Payload Rejection
# ---------------------------------------------------------------------

def test_invalid_payload_dead_letter_recording():
    """10. Verify malformed or schema-violating payloads enter dead-letter queue without crashing."""
    store = DurableReceiverStore()
    metrics = TransportMetricsTracker()
    subscriber = ESHEMQTTSubscriber(store=store, metrics=metrics)

    # 1. Completely corrupt non-JSON payload
    res1 = subscriber.process_incoming_payload(
        topic="cardioresp/v1/live/patients/pt_01/telemetry",
        payload_bytes=b"MALFORMED_GARBAGE_BYTES_12345"
    )
    assert res1 is False
    assert metrics.dead_letters_recorded == 1
    dead_letters = store.get_dead_letters()
    assert len(dead_letters) == 1
    assert "DeserializationError" in dead_letters[0].error_reason

    # 2. Schema-violating payload (missing required schema_version and timestamp)
    res2 = subscriber.process_incoming_payload(
        topic="cardioresp/v1/live/patients/pt_01/telemetry",
        payload_bytes=b'{"event_id": "bad_ev"}'
    )
    assert res2 is False
    assert metrics.dead_letters_recorded == 2


# ---------------------------------------------------------------------
# 8. Privacy Boundary and Waveform Exclusion Guardrails
# ---------------------------------------------------------------------

def test_live_inference_privacy_boundary_guardrail():
    """11. Verify Live inference events containing research metadata are rejected before transmission."""
    publisher = CAESPMQTTPublisher()
    # 1. Pydantic schema validation rejects direct instantiation
    with pytest.raises(Exception):
        _make_test_event(
            event_id="ev_illegal_direct",
            pipeline_mode="LIVE_INFERENCE",
            include_research_metadata=True
        )

    # 2. If bypassed via model_copy, publisher enqueue guardrail rejects it
    ev_rsch = _make_test_event(
        event_id="ev_illegal_live",
        pipeline_mode="RESEARCH_EVALUATION",
        include_research_metadata=True
    )
    ev_illegal = ev_rsch.model_copy(update={"pipeline_mode": "LIVE_INFERENCE"})

    with pytest.raises(ValueError, match="Privacy violation: Live inference event"):
        publisher.enqueue_event(ev_illegal)


def test_zero_raw_waveform_leakage_guardrail():
    """12. Verify ordinary semantic telemetry packets never contain raw waveform arrays."""
    ev = _make_test_event()
    dumped = ev.model_dump()

    # Waveform arrays must not exist anywhere in the payload
    assert "raw_ecg_waveform" not in dumped
    assert "raw_ppg_waveform" not in dumped
    assert "signals" not in dumped

    # Only the original signal reference metadata (URI and SHA-256) is permitted
    assert ev.original_signal_reference is not None
    assert ev.original_signal_reference.waveform_checksum_sha256 == "abc123sha256"


# ---------------------------------------------------------------------
# 9. Serialization Round-Trip Integrity over MQTT
# ---------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["canonical_json", "compact_json", "compact_bytes"])
def test_all_serialization_formats_round_trip(fmt: str):
    """13. Verify full end-to-end MQTT delivery across all 3 serialization formats."""
    broker = MockMQTTBroker()
    publisher = CAESPMQTTPublisher(mock_broker=broker, serialization_format=fmt)

    received_list = []
    subscriber = ESHEMQTTSubscriber(
        mock_broker=broker,
        on_telemetry_event=lambda ev, t: received_list.append(ev)
    )

    ev_orig = _make_test_event(event_id=f"ev_fmt_{fmt}")
    publisher.enqueue_event(ev_orig)
    publisher.step_transmission()

    assert len(received_list) == 1
    ev_recv = received_list[0]
    assert ev_recv.event_id == f"ev_fmt_{fmt}"
    assert ev_recv.predicted_rr_bpm == pytest.approx(ev_orig.predicted_rr_bpm, abs=0.01)
    assert ev_recv.original_signal_reference.recording_id == "bidmc43"
