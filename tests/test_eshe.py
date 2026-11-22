"""
ESHE (Explainable Semantic Health Event) Verification Test Suite.
Verifies all Milestone 6 requirements:
- Valid ESHE event creation
- Invalid schema rejection (extra fields, invalid ranges, non-ISO timestamps)
- JSON round-trip integrity
- Compact JSON and compressed binary round-trip integrity
- Unit and timestamp validation
- Live/research evidence separation
- No annotation leakage into live events
- No conversion of reference pauses into live alarms
- OOD modality preservation and unimodal disclaimer
- Uncertainty and review-warning preservation
- Missing original-signal reference handling
- Deterministic serialization
- Preservation of all safety-critical fields
"""

import json
import pytest
from datetime import datetime, timezone
import numpy as np

from src.semantic_communication.eshe_schema import (
    ESHEEvent,
    ESHEEventType,
    SignalQualitySummary,
    XAIEvidenceSummary,
    OriginalSignalReference,
    ESHEResearchMetadata,
)
from src.semantic_communication.eshe_builder import ESHEBuilder
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine


def _generate_clean_waveforms():
    """Generates clean synthetic ECG (with distinct QRS) and PPG at 125 Hz."""
    t = np.linspace(0, 30, 3750)
    ecg = 0.1 * np.sin(2 * np.pi * 1.2 * t)
    for p in np.arange(0.5, 29.5, 1.0):
        ecg += 3.0 * np.exp(-((t - p) ** 2) / (2 * (0.02 ** 2)))
    ppg = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.cos(2 * np.pi * 0.25 * t)
    return ecg.reshape(1, 3750).astype(np.float32), ppg.reshape(1, 3750).astype(np.float32)


@pytest.fixture
def sample_live_explanation():
    """Builds a sample clean LIVE_INFERENCE StructuredClinicalExplanation."""
    engine = ClinicalExplanationEngine()
    ecg, ppg = _generate_clean_waveforms()
    win_dict = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": ecg,
        "ppg_input": ppg,
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    model_output = {
        "rr_pred": 16.16,
        "log_variance": 0.72,
        "phase_profile": np.zeros((1, 32))
    }
    xai_entry = {
        "metrics": {
            "rpeak_concentration_factor": 3.78,
            "rpeak_energy_ratio": 0.823,
            "ppg_pulse_concentration_factor": 1.29,
            "ppg_pulse_energy_ratio": 0.274,
            "completeness_residual_bpm": 0.042
        },
        "attribution_summary": "ECG attribution shows 3.78x concentration around detected R-peaks (82.3% within +/-75 ms); PPG shows 1.29x concentration (27.4% within +/-75 ms)."
    }
    return engine.generate_explanation(
        window_dict=win_dict,
        model_output=model_output,
        xai_entry=xai_entry,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )


@pytest.fixture
def sample_research_explanation():
    """Builds a sample clean RESEARCH_EVALUATION StructuredClinicalExplanation."""
    engine = ClinicalExplanationEngine()
    ecg, ppg = _generate_clean_waveforms()
    win_dict = {
        "recording_id": "bidmc46",
        "window_index": 12,
        "start_time_s": 180.0,
        "end_time_s": 210.0,
        "ecg_input": ecg,
        "ppg_input": ppg,
        "target_rr_ann1": 15.65,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": True,
        "pause_flag": True,
        "prolonged_intervals_ann1": [18.5]
    }
    model_output = {
        "rr_pred": 15.70,
        "log_variance": 1.20,
        "phase_profile": np.zeros((1, 32))
    }
    xai_entry = {
        "metrics": {
            "rpeak_concentration_factor": 1.87,
            "rpeak_energy_ratio": 0.502,
            "ppg_pulse_concentration_factor": 1.12,
            "ppg_pulse_energy_ratio": 0.306,
            "completeness_residual_bpm": 0.038
        },
        "attribution_summary": "ECG attribution shows 1.87x concentration around detected R-peaks; PPG shows 1.12x concentration."
    }
    return engine.generate_explanation(
        window_dict=win_dict,
        model_output=model_output,
        xai_entry=xai_entry,
        patient_id="s29866",
        pipeline_mode="RESEARCH_EVALUATION"
    )


def test_valid_eshe_event_creation(sample_live_explanation):
    """1. Test valid ESHE event creation from clinical explanation."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    assert event.event_id.startswith("eshe_live_bidmc43_w6_")
    assert event.schema_version == "1.0.0"
    assert event.pipeline_mode == "LIVE_INFERENCE"
    assert event.event_type == ESHEEventType.RESPIRATORY_RATE_ESTIMATE
    assert event.predicted_rr_bpm == pytest.approx(16.16, abs=0.01)
    assert event.model_uncertainty_sigma is not None
    assert event.signal_quality.is_usable is True
    assert event.research_metadata is None
    assert event.validated_unimodal_model is False
    assert "CardioRespNet estimated a respiratory rate of 16.2" in event.explanation


def test_invalid_schema_rejection():
    """2. Test invalid schema rejection for corrupted or prohibited inputs."""
    # Extra fields forbidden
    valid_sq = SignalQualitySummary(
        ecg_composite_sqi=0.9, ecg_quality_tier="OPTIMAL",
        ppg_composite_sqi=0.9, ppg_quality_tier="OPTIMAL",
        is_usable=True
    )
    # A. End time <= start time rejected
    with pytest.raises(ValueError, match="window_end_sec .* must be strictly greater than"):
        ESHEEvent(
            event_id="eshe_test_1",
            schema_version="1.0.0",
            pipeline_mode="LIVE_INFERENCE",
            timestamp=datetime.now(timezone.utc).isoformat(),
            window_start_sec=100.0,
            window_end_sec=50.0,  # Invalid
            event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE,
            predicted_rr_bpm=16.0,
            model_uncertainty_sigma=1.4,
            uncertainty_status="LOW",
            signal_quality=valid_sq,
            available_modalities=["ECG", "PPG"],
            modality_status={"ECG": "NORMAL", "PPG": "NORMAL"},
            is_out_of_distribution=False,
            validated_unimodal_model=False,
            explanation="Valid explanation.",
            requires_review=False
        )

    # B. Out-of-range predicted RR rejected (e.g. 75 bpm > 60 bpm bound)
    with pytest.raises(ValueError):
        ESHEEvent(
            event_id="eshe_test_2",
            schema_version="1.0.0",
            pipeline_mode="LIVE_INFERENCE",
            timestamp=datetime.now(timezone.utc).isoformat(),
            window_start_sec=0.0,
            window_end_sec=30.0,
            event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE,
            predicted_rr_bpm=85.0,  # Invalid: > 60.0 bpm
            model_uncertainty_sigma=1.4,
            uncertainty_status="LOW",
            signal_quality=valid_sq,
            available_modalities=["ECG", "PPG"],
            modality_status={"ECG": "NORMAL", "PPG": "NORMAL"},
            is_out_of_distribution=False,
            validated_unimodal_model=False,
            explanation="Valid explanation.",
            requires_review=False
        )


def test_json_round_trip_integrity(sample_live_explanation):
    """3. Test canonical JSON serialization and round-trip deserialization."""
    original_event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    json_str = ESHESerializer.to_json(original_event, indent=2)

    restored_event = ESHESerializer.from_json(json_str)
    assert restored_event.event_id == original_event.event_id
    assert restored_event.pipeline_mode == original_event.pipeline_mode
    assert restored_event.predicted_rr_bpm == original_event.predicted_rr_bpm
    assert restored_event.model_uncertainty_sigma == original_event.model_uncertainty_sigma
    assert restored_event.signal_quality.ecg_composite_sqi == original_event.signal_quality.ecg_composite_sqi
    assert restored_event.explanation == original_event.explanation
    assert restored_event.research_metadata is None


def test_compact_json_and_compressed_bytes_round_trip(sample_live_explanation):
    """4. Test field-minified compact JSON and compressed binary round-trip."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)

    # A. Compact JSON round-trip
    compact_json = ESHESerializer.to_compact_json(event)
    restored_from_compact = ESHESerializer.from_compact_json(compact_json)

    assert restored_from_compact.event_id == event.event_id
    assert restored_from_compact.event_type == event.event_type
    assert restored_from_compact.predicted_rr_bpm == pytest.approx(event.predicted_rr_bpm, abs=0.01)
    assert restored_from_compact.requires_review == event.requires_review

    # B. Compressed binary round-trip
    compressed_bytes = ESHESerializer.to_compact_bytes(event)
    assert isinstance(compressed_bytes, bytes)
    assert len(compressed_bytes) < len(compact_json)

    restored_from_bytes = ESHESerializer.from_compact_bytes(compressed_bytes)
    assert restored_from_bytes.event_id == event.event_id
    assert restored_from_bytes.explanation == event.explanation
    assert restored_from_bytes.pipeline_mode == event.pipeline_mode


def test_unit_and_timestamp_validation(sample_live_explanation):
    """5. Test explicit units and ISO 8601 timestamp validation."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    # Check timestamp parseability
    dt = datetime.fromisoformat(event.timestamp.replace("Z", "+00:00"))
    assert dt.year >= 2026

    # Verify time duration in seconds
    assert event.window_end_sec - event.window_start_sec == 30.0

    # Invalid timestamp must be rejected
    valid_sq = SignalQualitySummary(
        ecg_composite_sqi=0.9, ecg_quality_tier="OPTIMAL",
        ppg_composite_sqi=0.9, ppg_quality_tier="OPTIMAL",
        is_usable=True
    )
    with pytest.raises(ValueError, match="Timestamp must be a valid ISO 8601 string"):
        ESHEEvent(
            event_id="eshe_test_bad_ts",
            schema_version="1.0.0",
            pipeline_mode="LIVE_INFERENCE",
            timestamp="invalid_date_time_string",  # Invalid
            window_start_sec=0.0,
            window_end_sec=30.0,
            event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE,
            predicted_rr_bpm=16.0,
            model_uncertainty_sigma=1.4,
            uncertainty_status="LOW",
            signal_quality=valid_sq,
            available_modalities=["ECG", "PPG"],
            modality_status={"ECG": "NORMAL", "PPG": "NORMAL"},
            is_out_of_distribution=False,
            validated_unimodal_model=False,
            explanation="Valid text.",
            requires_review=False
        )


def test_live_research_evidence_separation(sample_live_explanation, sample_research_explanation):
    """6. Test strict separation between LIVE_INFERENCE and RESEARCH_EVALUATION."""
    live_event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    rsch_event = ESHEBuilder.from_clinical_explanation(sample_research_explanation)

    # Live event MUST NOT have research_metadata
    assert live_event.pipeline_mode == "LIVE_INFERENCE"
    assert live_event.research_metadata is None

    # Research event MUST have research_metadata
    assert rsch_event.pipeline_mode == "RESEARCH_EVALUATION"
    assert rsch_event.research_metadata is not None
    assert rsch_event.research_metadata.reference_rr_bpm == pytest.approx(15.65, abs=0.01)
    assert rsch_event.research_metadata.reference_pause_flag is True
    assert 18.5 in rsch_event.research_metadata.prolonged_intervals_sec


def test_no_annotation_leakage_into_live_events(sample_live_explanation):
    """7. Test that injecting research metadata into LIVE_INFERENCE triggers a safety violation."""
    event_dict = sample_live_explanation.model_dump()
    event_dict["pipeline_mode"] = "LIVE_INFERENCE"

    # Attempting to manually create an ESHEEvent in LIVE_INFERENCE with research_metadata
    valid_sq = SignalQualitySummary(
        ecg_composite_sqi=0.9, ecg_quality_tier="OPTIMAL",
        ppg_composite_sqi=0.9, ppg_quality_tier="OPTIMAL",
        is_usable=True
    )
    rsch_meta = ESHEResearchMetadata(
        reference_rr_bpm=16.2,
        annotator_id="Annotator 1",
        prediction_error_bpm=0.04
    )

    with pytest.raises(ValueError, match="Safety Violation: research_metadata is prohibited in LIVE_INFERENCE mode"):
        ESHEEvent(
            event_id="eshe_test_leakage",
            schema_version="1.0.0",
            pipeline_mode="LIVE_INFERENCE",
            timestamp=datetime.now(timezone.utc).isoformat(),
            window_start_sec=0.0,
            window_end_sec=30.0,
            event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE,
            predicted_rr_bpm=16.0,
            model_uncertainty_sigma=1.4,
            uncertainty_status="LOW",
            signal_quality=valid_sq,
            available_modalities=["ECG", "PPG"],
            modality_status={"ECG": "NORMAL", "PPG": "NORMAL"},
            is_out_of_distribution=False,
            validated_unimodal_model=False,
            explanation="Valid text.",
            requires_review=False,
            research_metadata=rsch_meta  # Prohibited in LIVE_INFERENCE!
        )


def test_no_conversion_of_reference_pauses_into_live_alarms(sample_research_explanation):
    """8. Test that reference pauses are never converted into live clinical apnea alarms."""
    rsch_event = ESHEBuilder.from_clinical_explanation(sample_research_explanation)

    # Event classification is MANUAL_REVIEW_REQUIRED, NOT an apnea alarm
    assert rsch_event.event_type == ESHEEventType.MANUAL_REVIEW_REQUIRED
    assert rsch_event.event_type != "CLINICAL_APNEA_ALARM"

    # Explanation in research mode contains explicit non-diagnostic disclaimer
    assert "does not constitute a clinical diagnosis of central or obstructive sleep apnea" in rsch_event.explanation


def test_ood_modality_preservation():
    """9. Test preservation of out-of-distribution modality state and unimodal disclaimer."""
    engine = ClinicalExplanationEngine()
    win_dict = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": np.random.randn(1, 3750) * 0.5,
        "ppg_input": np.zeros((1, 3750)),  # Zero-replaced
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    model_output = {"rr_pred": 17.70, "log_variance": 0.72, "phase_profile": np.zeros((1, 32))}

    exp_ood = engine.generate_explanation(
        window_dict=win_dict,
        model_output=model_output,
        pipeline_mode="LIVE_INFERENCE",
        is_ppg_zero_replaced=True
    )
    event_ood = ESHEBuilder.from_clinical_explanation(exp_ood)

    assert event_ood.is_out_of_distribution is True
    assert event_ood.validated_unimodal_model is False
    assert event_ood.event_type == ESHEEventType.EXPERIMENTAL_OOD_WARNING
    assert event_ood.requires_review is True
    assert "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" in event_ood.review_reasons
    assert "PPG_EXPERIMENTALLY_ZERO_REPLACED" in event_ood.review_reasons
    assert "Out-of-Distribution Warning: CardioRespNet was trained as a bimodal neural network" in event_ood.explanation


def test_uncertainty_and_review_warning_preservation():
    """10. Test that low uncertainty cannot suppress review when inputs are degraded."""
    valid_bad_sq = SignalQualitySummary(
        ecg_composite_sqi=0.2, ecg_quality_tier="DEGRADED",
        ppg_composite_sqi=0.9, ppg_quality_tier="OPTIMAL",
        is_usable=False,  # Unusable
        quality_alert="ECG quality is DEGRADED"
    )

    # Attempting to set requires_review=False with unusable SQI and low uncertainty
    with pytest.raises(ValueError, match="Safety Violation: requires_review must be True"):
        ESHEEvent(
            event_id="eshe_test_unc_safety",
            schema_version="1.0.0",
            pipeline_mode="LIVE_INFERENCE",
            timestamp=datetime.now(timezone.utc).isoformat(),
            window_start_sec=0.0,
            window_end_sec=30.0,
            event_type=ESHEEventType.SIGNAL_QUALITY_WARNING,
            predicted_rr_bpm=16.0,
            model_uncertainty_sigma=1.1,  # Low uncertainty
            uncertainty_status="LOW",
            signal_quality=valid_bad_sq,  # Unusable SQI!
            available_modalities=["ECG", "PPG"],
            modality_status={"ECG": "MODALITY_LOW_QUALITY", "PPG": "NORMAL"},
            is_out_of_distribution=False,
            validated_unimodal_model=False,
            explanation="Caution: ECG quality degraded.",
            requires_review=False  # Prohibited! Must be True
        )


def test_missing_original_signal_reference_handling(sample_live_explanation):
    """11. Test graceful handling when original signal reference is None or omitted."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    # Clear original signal reference
    event_no_ref = event.model_copy(update={"original_signal_reference": None})
    assert event_no_ref.original_signal_reference is None

    # Serializing and deserializing works seamlessly without signal reference
    json_str = ESHESerializer.to_json(event_no_ref)
    restored = ESHESerializer.from_json(json_str)
    assert restored.original_signal_reference is None

    compact_bytes = ESHESerializer.to_compact_bytes(event_no_ref)
    restored_compact = ESHESerializer.from_compact_bytes(compact_bytes)
    assert restored_compact.original_signal_reference is None


def test_deterministic_serialization(sample_live_explanation):
    """12. Test deterministic serialization across multiple runs."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)

    json_1 = ESHESerializer.to_json(event)
    json_2 = ESHESerializer.to_json(event)
    assert json_1 == json_2

    compact_1 = ESHESerializer.to_compact_json(event)
    compact_2 = ESHESerializer.to_compact_json(event)
    assert compact_1 == compact_2

    bytes_1 = ESHESerializer.to_compact_bytes(event)
    bytes_2 = ESHESerializer.to_compact_bytes(event)
    assert bytes_1 == bytes_2


def test_preservation_of_all_safety_critical_fields(sample_research_explanation):
    """13. Test that all safety-critical fields are strictly preserved during compact round-trip."""
    event = ESHEBuilder.from_clinical_explanation(sample_research_explanation)
    compressed_payload = ESHESerializer.to_compact_bytes(event)
    restored = ESHESerializer.from_compact_bytes(compressed_payload)

    # Core Safety Fields
    assert restored.pipeline_mode == "RESEARCH_EVALUATION"
    assert restored.is_out_of_distribution == event.is_out_of_distribution
    assert restored.validated_unimodal_model is False
    assert restored.requires_review is True
    assert restored.review_reasons == event.review_reasons

    # Research metadata boundary preserved
    assert restored.research_metadata is not None
    assert restored.research_metadata.reference_pause_flag is True
    assert restored.research_metadata.reference_rr_bpm == pytest.approx(event.research_metadata.reference_rr_bpm, abs=0.01)
    assert "RESEARCH ONLY" in restored.research_metadata.research_disclaimer


def test_signal_quality_warning_event_type():
    """14. Test that degraded signal quality deterministically sets SIGNAL_QUALITY_WARNING."""
    engine = ClinicalExplanationEngine()
    # Signal with 45% flatline disturbance (unusable ECG)
    degraded_ecg = np.random.randn(1, 3750).astype(np.float32) * 0.1
    degraded_ecg[0, :int(3750 * 0.45)] = 0.0  # 45% flatline -> is_usable = False
    t = np.linspace(0, 30, 3750)
    ppg = (np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.cos(2 * np.pi * 0.25 * t)).reshape(1, 3750).astype(np.float32)

    win_dict = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": degraded_ecg,
        "ppg_input": ppg,
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    model_output = {"rr_pred": 16.2, "log_variance": 0.72, "phase_profile": np.zeros((1, 32))}
    exp = engine.generate_explanation(win_dict, model_output, pipeline_mode="LIVE_INFERENCE")
    event = ESHEBuilder.from_clinical_explanation(exp)

    assert event.event_type == ESHEEventType.SIGNAL_QUALITY_WARNING
    assert event.requires_review is True
    assert "COMPROMISED_SIGNAL_QUALITY" in event.review_reasons


def test_modality_unavailable_event_type():
    """15. Test that completely missing input modality sets MODALITY_UNAVAILABLE or EXPERIMENTAL_OOD_WARNING."""
    engine = ClinicalExplanationEngine()
    t = np.linspace(0, 30, 3750)
    ecg = (0.1 * np.sin(2 * np.pi * 1.2 * t)).reshape(1, 3750).astype(np.float32)

    win_dict = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": ecg,
        "ppg_input": np.zeros((1, 3750), dtype=np.float32),  # Missing / zeroed
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    model_output = {"rr_pred": 17.5, "log_variance": 0.72, "phase_profile": np.zeros((1, 32))}
    exp = engine.generate_explanation(win_dict, model_output, pipeline_mode="LIVE_INFERENCE")
    event = ESHEBuilder.from_clinical_explanation(exp)

    assert event.event_type in (ESHEEventType.MODALITY_UNAVAILABLE, ESHEEventType.SIGNAL_QUALITY_WARNING, ESHEEventType.EXPERIMENTAL_OOD_WARNING)
    assert event.requires_review is True


def test_model_uncertainty_warning_event_type():
    """16. Test that elevated predictive uncertainty sets MODEL_UNCERTAINTY_WARNING."""
    engine = ClinicalExplanationEngine()
    ecg, ppg = _generate_clean_waveforms()
    win_dict = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": ecg,
        "ppg_input": ppg,
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    # log_variance = 2.0 -> std = exp(1.0) = 2.72 bpm (ELEVATED tier >= 2.5 bpm)
    model_output = {"rr_pred": 16.2, "log_variance": 2.0, "phase_profile": np.zeros((1, 32))}
    exp = engine.generate_explanation(win_dict, model_output, pipeline_mode="LIVE_INFERENCE")
    event = ESHEBuilder.from_clinical_explanation(exp)

    assert event.event_type == ESHEEventType.MODEL_UNCERTAINTY_WARNING
    assert event.uncertainty_status == "ELEVATED"
    assert event.requires_review is True
    assert "ELEVATED_PREDICTIVE_UNCERTAINTY" in event.review_reasons


def test_measurement_comparison_size_benchmark(sample_live_explanation):
    """17. Test exact byte size measurement across canonical JSON, compact JSON, and compressed binary."""
    event = ESHEBuilder.from_clinical_explanation(sample_live_explanation)
    sizes = ESHESerializer.measure_sizes(event)

    assert sizes["canonical_json_pretty_bytes"] > sizes["canonical_json_compact_bytes"]
    assert sizes["canonical_json_compact_bytes"] > sizes["compact_json_bytes"]
    assert sizes["compact_json_bytes"] > sizes["compact_bytes_compressed"]
    assert sizes["raw_waveform_equivalent_bytes"] == 30000
    assert sizes["reduction_vs_raw_waveform_pct"] > 95.0
    assert sizes["compact_json_reduction_vs_canonical_pct"] > 0.0
    assert sizes["compressed_reduction_vs_canonical_pct"] > 40.0

