"""
Integration Test Suite for Milestone 9B End-to-End Semantic Telemetry.
Verifies:
1. Authorized recording whitelist enforcement (quarantining internal test and CapnoBase).
2. In-memory window extraction parity (30s windows = 3,750 samples at 125 Hz).
3. Frozen CardioRespNet checkpoint integrity and forward pass validity.
4. Audited 60-step Gauss-Legendre Integrated Gradients attribution and peak grounding.
5. Live-inference clinical NLP safety (zero reference annotations or pause flags).
6. Deterministic ESHE event building and waveform exclusion.
7. CAESP 7-dimension prioritization and independent safety escalation.
8. Complete MQTT transport lifecycle (QoS 1, outbox persistence, receiver validation, application ACK outbox clearing).
9. Original waveform resolution and SHA-256 hash verification.
10. Duplicate delivery idempotency.
11. Multi-window sequential execution.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multimodal_rr_net import CardioRespNet
from src.integration.pipeline_adapter import (
    is_recording_authorized,
    get_authorized_recordings,
    extract_window_from_signals,
    generate_live_xai_evidence,
    resolve_original_waveform,
    WaveformResolutionResult,
)
from src.integration.telemetry_runner import (
    TelemetryRunner,
    TelemetryRunResult,
)
from src.transport.mqtt_config import AckStatus


@pytest.fixture(scope="module")
def checkpoint_path():
    ckpt = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
    assert ckpt.exists(), f"Checkpoint not found at {ckpt}"
    return ckpt


@pytest.fixture(scope="module")
def runner(checkpoint_path):
    """Initializes a TelemetryRunner with in-memory stores for testing."""
    return TelemetryRunner(
        checkpoint_path=checkpoint_path,
        use_mock_broker=True,
        outbox_db_path=":memory:",
        receiver_db_path=":memory:"
    )


def test_authorized_recordings_whitelist():
    """1. Test that Train and Validation recordings are authorized while internal test & CapnoBase are quarantined."""
    # Authorized recordings
    assert is_recording_authorized("bidmc01") is True  # Train
    assert is_recording_authorized("bidmc43") is True  # Validation
    assert is_recording_authorized("bidmc02") is True  # Validation

    # Quarantined internal test partition recordings (must be rejected)
    assert is_recording_authorized("bidmc12") is False
    assert is_recording_authorized("bidmc15") is False
    assert is_recording_authorized("bidmc27") is False
    assert is_recording_authorized("bidmc49") is False

    # External CapnoBase benchmark recordings (must be rejected)
    assert is_recording_authorized("0009_8min") is False
    assert is_recording_authorized("capnobase01") is False


def test_in_memory_window_extraction():
    """2. Test in-memory window extraction preserves 3,750 samples at 125 Hz."""
    fs = 125.0
    duration_s = 60.0
    n_samples = int(duration_s * fs)
    dummy_ecg = np.sin(np.linspace(0, 10, n_samples)).astype(np.float32)
    dummy_ppg = np.cos(np.linspace(0, 10, n_samples)).astype(np.float32)

    win = extract_window_from_signals(
        filtered_ecg=dummy_ecg,
        filtered_ppg=dummy_ppg,
        rec_id="bidmc43",
        window_index=0,
        window_duration_sec=30.0,
        overlap_ratio=0.50,
        target_fs=fs
    )

    assert win["recording_id"] == "bidmc43"
    assert win["window_index"] == 0
    assert win["start_sample"] == 0
    assert win["end_sample"] == 3750
    assert win["start_time_s"] == 0.0
    assert win["end_time_s"] == 30.0
    assert win["ecg_input"].shape == (3750,)
    assert win["ppg_input"].shape == (3750,)
    assert "composite_sqi" in win["window_ecg_sqi"]
    assert "composite_sqi" in win["window_ppg_sqi"]


def test_frozen_checkpoint_integrity(checkpoint_path):
    """3. Test checkpoint loading integrity, frozen evaluation mode, and parameter count."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    assert model.count_parameters() == 353059
    assert ckpt["epoch"] == 4
    assert not model.training, "CardioRespNet must be strictly in evaluation mode"


def test_60_step_integrated_gradients_and_grounding(checkpoint_path):
    """4. Test that dynamic XAI generation preserves the audited 60-step Gauss-Legendre configuration."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # Create dummy 30s window (3,750 samples)
    torch.manual_seed(42)
    ecg_t = torch.randn(1, 1, 3750)
    ppg_t = torch.randn(1, 1, 3750)

    xai_entry, raw_attr = generate_live_xai_evidence(
        model=model,
        ecg_tensor=ecg_t,
        ppg_tensor=ppg_t,
        n_steps=60,  # Audited Milestone 4 configuration
        sampling_rate=125.0
    )

    assert "grounding_ecg" in xai_entry
    assert "grounding_ppg" in xai_entry
    assert "completeness_zero" in xai_entry
    assert xai_entry["baseline_type"] == "zero"

    # Completeness residual under 60 Gauss-Legendre steps must be small
    assert abs(xai_entry["completeness_zero"]["residual_joint"]) < 0.05
    assert raw_attr["attr_ecg"].shape == (3750,)
    assert raw_attr["attr_ppg"].shape == (3750,)
    assert np.all(np.isfinite(raw_attr["attr_ecg"]))
    assert np.all(np.isfinite(raw_attr["attr_ppg"]))


def test_end_to_end_telemetry_runner_execution(runner):
    """5. Test full 18-step end-to-end execution for an authorized validation recording (bidmc43, w6)."""
    res = runner.run_telemetry_window(rec_id="bidmc43", window_index=6)

    # 1. Identity & Window Alignment
    assert res.recording_id == "bidmc43"
    assert res.window_index == 6
    assert res.start_time_s == 90.0
    assert res.end_time_s == 120.0
    assert res.patient_pseudonym.startswith("pt_")

    # 2. Waveforms (3,750 samples at 125 Hz)
    assert len(res.filtered_ecg) == 3750
    assert len(res.filtered_ppg) == 3750

    # 3. Model Predictions & Estimated Aleatoric Uncertainty
    assert 4.0 <= res.predicted_rr_bpm <= 60.0
    assert res.estimated_aleatoric_uncertainty_sigma > 0.0
    assert res.uncertainty_tier in ("LOW", "MODERATE", "ELEVATED")

    # 4. Independent Signal Quality
    assert 0.0 <= res.ecg_composite_sqi <= 1.0
    assert 0.0 <= res.ppg_composite_sqi <= 1.0
    assert res.ecg_quality_tier in ("OPTIMAL", "ACCEPTABLE", "DEGRADED", "UNUSABLE")
    assert res.ppg_quality_tier in ("OPTIMAL", "ACCEPTABLE", "DEGRADED", "UNUSABLE")

    # 5. Live NLP Explanation Safety Guardrail
    assert res.clinical_explanation.pipeline_mode == "LIVE_INFERENCE"
    assert res.clinical_explanation.research_evaluation is None
    assert res.clinical_explanation.prolonged_pause_evidence.reference_pause_flag is None

    # 6. ESHE Event & Waveform Exclusion
    assert res.eshe_event.pipeline_mode == "LIVE_INFERENCE"
    assert res.eshe_event.research_metadata is None
    event_dict = res.eshe_event.model_dump()
    for forbidden in ["raw_ecg_waveform", "raw_ppg_waveform", "samples", "signals"]:
        assert forbidden not in event_dict

    # 7. CAESP Prioritization
    assert res.caesp_score.priority_tier.value in ("MANUAL_REVIEW_REQUIRED", "HIGH_PRIORITY", "NORMAL_PRIORITY", "DEFERRED")
    assert res.caesp_score.tier_rank in (0, 1, 2, 3)

    # 8. MQTT Transport & Application ACK Lifecycle
    assert res.broker_receipt_confirmed is True
    assert res.application_ack is not None
    assert res.application_ack.status == AckStatus.SUCCESS
    assert res.outbox_status == "CLEARED_BY_APPLICATION_ACK"

    # 9. Empirical Bandwidth Reduction Metrics
    assert res.wire_payload_bytes < res.raw_waveform_baseline_bytes
    assert res.bandwidth_reduction_vs_raw_pct > 85.0  # Approx 91% reduction


def test_quarantined_recording_rejection(runner):
    """6. Test that attempting to execute telemetry on a quarantined internal test recording raises PermissionError."""
    with pytest.raises(PermissionError) as exc_info:
        runner.run_telemetry_window(rec_id="bidmc12", window_index=0)
    assert "Safety violation" in str(exc_info.value)
    assert "quarantined" in str(exc_info.value)


def test_original_waveform_resolution_and_hash_verification(runner):
    """7. Test safe local waveform resolution conforming to Mandatory Safeguard A."""
    res = runner.run_telemetry_window(rec_id="bidmc43", window_index=6)
    sig_ref = res.eshe_event.original_signal_reference

    # 1. Resolve legitimate waveform reference
    resolved = resolve_original_waveform(sig_ref)
    assert resolved.status == "RESOLVED"
    assert resolved.recording_id == "bidmc43"
    assert resolved.window_index == 6
    assert len(resolved.filtered_ecg) == 3750
    assert len(resolved.filtered_ppg) == 3750
    assert resolved.computed_checksum == resolved.expected_checksum

    # 2. Test tampering / checksum mismatch detection
    tampered_ref = sig_ref.model_copy(update={"waveform_checksum_sha256": "bad_hash_0123456789abcdef"})
    tampered_res = resolve_original_waveform(tampered_ref)
    assert tampered_res.status == "HASH_MISMATCH"

    # 3. Test unauthorized partition rejection
    unauth_res = resolve_original_waveform(None, rec_id="bidmc12", window_index=0)
    assert unauth_res.status == "UNAUTHORIZED_PARTITION"

    # 4. Test explicit storage_uri=None handling
    none_uri_ref = sig_ref.model_copy(update={"storage_uri": None})
    none_uri_res = resolve_original_waveform(none_uri_ref)
    assert none_uri_res.status == "RESOLVED"
    assert none_uri_res.computed_checksum == sig_ref.waveform_checksum_sha256

    # 5. Test out-of-bounds / unavailable window handling
    oob_ref = sig_ref.model_copy(update={"window_index": 9999})
    oob_res = resolve_original_waveform(oob_ref)
    assert oob_res.status == "UNAVAILABLE"
    assert "out of bounds" in oob_res.error_message


def test_duplicate_retransmission_handling(runner):
    """8. Test persistent receiver deduplication suppresses duplicate callbacks and emits DUPLICATE_IGNORED."""
    # Execute first time
    res1 = runner.run_telemetry_window(rec_id="bidmc43", window_index=7)
    eid = res1.eshe_event.event_id

    # Simulate retransmission of the exact same event
    compact_payload = runner.publisher.serialization_format
    from src.semantic_communication.eshe_serializer import ESHESerializer
    payload_str = ESHESerializer.to_compact_json(res1.eshe_event)
    payload_bytes = payload_str.encode("utf-8")

    initial_confirmed_count = len(runner.confirmed_events)

    # Directly feed duplicate payload into subscriber
    processed = runner.subscriber.process_incoming_payload(
        topic="/eshe/v1/patient/pt_test/telemetry",
        payload_bytes=payload_bytes
    )

    assert processed is True
    # Downstream confirmed events list must NOT have incremented
    assert len(runner.confirmed_events) == initial_confirmed_count
    # Application ACK should be DUPLICATE_IGNORED
    assert runner.last_received_ack.status == AckStatus.DUPLICATE_IGNORED
    assert runner.last_received_ack.event_id == eid


def test_multi_window_simulation(runner):
    """9. Test sequential multi-window telemetry simulation for demonstration mode."""
    windows = [0, 1, 2]
    results = runner.run_multi_window_simulation(rec_id="bidmc43", window_indices=windows)

    assert len(results) == 3
    for i, enumerate_res in enumerate(results):
        assert enumerate_res.window_index == windows[i]
        assert enumerate_res.outbox_status == "CLEARED_BY_APPLICATION_ACK"
        assert enumerate_res.broker_receipt_confirmed is True


def test_dashboard_session_state_duplicate_suppression(runner):
    """10. Test that dashboard session state deduplication suppresses duplicate event entries."""
    import streamlit as st
    from src.dashboard.state.session_state import add_confirmed_result

    # Mock session state dictionary
    st.session_state.event_history = []
    st.session_state.current_result = None

    res = runner.run_telemetry_window(rec_id="bidmc43", window_index=8)
    add_confirmed_result(res)
    assert len(st.session_state.event_history) == 1
    assert st.session_state.current_result.eshe_event.event_id == res.eshe_event.event_id

    # Feed identical event again
    add_confirmed_result(res)
    assert len(st.session_state.event_history) == 1  # Still 1, duplicate suppressed
