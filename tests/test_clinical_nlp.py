"""
Unit and integration test suite for Clinical NLP Explanation Engine (Milestone 5).
Includes strict scientific safety and evidence-separation tests:
1. Pydantic schema validation and field serialization
2. Evidence extraction integrity across pathways
3. Missing modality handling and incomplete status
4. Poor signal-quality handling and warning generation
5. Uncertainty handling and tier classification
6. Prolonged pause flag handling and non-diagnostic alert generation
7. Attribution evidence grounding and non-causal language enforcement
8. Prohibited diagnosis detection and rejection
9. Numerical provenance validation
10. Deterministic, reproducible explanation generation
11. Invalid and uncomputable input handling
-- SCIENTIFIC SAFETY EXTENSIONS --
12. Strict evidence-pathway separation: Reference labels cannot enter LIVE_INFERENCE mode
13. Reference-derived pause flags cannot become live alerts
14. Research and live explanation schemas remain separated
15. Zero-replaced PPG is explicitly marked experimental/OOD (not validated unimodal)
16. Low model uncertainty cannot suppress a signal-quality or OOD review warning
17. SQI categories conform to documented engineering thresholds (0.70, 0.50)
18. Prohibited causal failure claims and physiological mechanism assertions
"""

import sys
import json
import pytest
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clinical_nlp.explanation_schema import (
    StructuredClinicalExplanation,
    SignalQualityMetrics,
    ModalityAvailability,
    ModelUncertainty,
    ProlongedPauseEvidence,
    ResearchEvaluationContext,
)
from src.clinical_nlp.evidence_extractor import EvidenceExtractor
from src.clinical_nlp.explanation_validator import ExplanationValidator
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi


@pytest.fixture
def sample_clean_window():
    """Generates a clean synthetic 30-second window packet at 125 Hz."""
    fs = 125.0
    t = np.linspace(0, 30, int(30 * fs))
    ecg = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.4 * t)
    ppg = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.cos(2 * np.pi * 0.25 * t)

    return {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": ecg.astype(np.float32),
        "ppg_input": ppg.astype(np.float32),
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False,
        "prolonged_intervals_sec": []
    }


@pytest.fixture
def sample_model_output():
    """Generates standard model outputs from CardioRespNet."""
    return {
        "rr_pred": torch.tensor([[16.16]]),
        "log_variance": torch.tensor([[0.72]]),
        "phase_profile": torch.zeros((1, 118))
    }


@pytest.fixture
def sample_xai_entry():
    """Generates sample verified XAI attribution output."""
    return {
        "baseline_type": "zero",
        "completeness_zero": {
            "sum_attr_joint": -0.6252,
            "delta_f_joint": -0.6256,
            "residual_joint": 0.000364
        },
        "grounding_ecg": {
            "zero_baseline": {
                "concentration_factor": 3.78,
                "peak_energy_ratio": 0.823,
                "time_fraction_in_peaks": 0.218
            }
        },
        "grounding_ppg": {
            "zero_baseline": {
                "concentration_factor": 1.29,
                "peak_energy_ratio": 0.274,
                "time_fraction_in_peaks": 0.213
            }
        }
    }


def test_pydantic_schema_validation(sample_clean_window, sample_model_output):
    """1. Test Pydantic schema validation and JSON serialization."""
    engine = ClinicalExplanationEngine()
    explanation = engine.generate_explanation(
        window_dict=sample_clean_window,
        model_output=sample_model_output,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )

    assert isinstance(explanation, StructuredClinicalExplanation)
    assert explanation.pipeline_mode == "LIVE_INFERENCE"
    assert explanation.recording_id == "bidmc43"
    assert explanation.patient_id == "s29125"
    assert explanation.window_index == 6
    assert explanation.predicted_respiratory_rate_bpm == 16.16

    dumped_json = explanation.model_dump_json()
    loaded_dict = json.loads(dumped_json)
    reloaded = StructuredClinicalExplanation.model_validate(loaded_dict)
    assert reloaded.event_id == explanation.event_id
    assert reloaded.predicted_respiratory_rate_bpm == explanation.predicted_respiratory_rate_bpm


def test_evidence_extraction(sample_clean_window, sample_model_output, sample_xai_entry):
    """2. Test evidence extraction integrity and tier mappings."""
    modalities = EvidenceExtractor.extract_modality_availability(
        ecg_input=sample_clean_window["ecg_input"],
        ppg_input=sample_clean_window["ppg_input"],
        ecg_sqi_tier="OPTIMAL",
        ppg_sqi_tier="OPTIMAL"
    )
    assert modalities.bimodal is True
    assert len(modalities.missing_modalities) == 0
    assert modalities.ecg_status == "NORMAL"
    assert modalities.is_out_of_distribution is False
    assert modalities.validated_unimodal_model is False

    sqi = EvidenceExtractor.extract_signal_quality(
        sample_clean_window["ecg_input"], sample_clean_window["ppg_input"]
    )
    assert sqi.is_usable is True
    assert sqi.ecg_composite_sqi is not None
    assert sqi.ppg_composite_sqi is not None

    uncertainty = EvidenceExtractor.extract_model_uncertainty(0.72)
    assert uncertainty.predicted_log_variance == 0.72
    assert uncertainty.predicted_std_bpm is not None
    assert uncertainty.uncertainty_tier in ("LOW", "MODERATE", "ELEVATED")
    assert uncertainty.is_calibrated is False

    attr = EvidenceExtractor.extract_attribution_observations(sample_xai_entry)
    assert attr is not None
    assert attr.ecg_rpeak_concentration_factor == 3.78
    assert attr.ppg_pulse_concentration_factor == 1.29


def test_missing_modality_handling(sample_clean_window, sample_model_output):
    """3. Test explanation generation when one or both modalities are missing."""
    engine = ClinicalExplanationEngine()

    # Case A: PPG missing
    win_no_ppg = sample_clean_window.copy()
    win_no_ppg["ppg_input"] = np.zeros_like(sample_clean_window["ppg_input"])

    exp_no_ppg = engine.generate_explanation(win_no_ppg, sample_model_output, pipeline_mode="LIVE_INFERENCE")
    assert exp_no_ppg.available_modalities.ppg_available is False
    assert exp_no_ppg.available_modalities.bimodal is False
    assert exp_no_ppg.available_modalities.ppg_status == "MODALITY_MISSING"
    assert exp_no_ppg.available_modalities.is_out_of_distribution is True
    assert "PPG" in exp_no_ppg.available_modalities.missing_modalities
    assert "Out-of-Distribution Warning" in exp_no_ppg.explanation_text
    assert exp_no_ppg.requires_review is True
    assert "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" in exp_no_ppg.review_reasons

    # Case B: Both missing
    win_none = sample_clean_window.copy()
    win_none["ecg_input"] = None
    win_none["ppg_input"] = None
    exp_none = engine.generate_explanation(win_none, {"rr_pred": None, "log_variance": None}, pipeline_mode="LIVE_INFERENCE")
    assert exp_none.available_modalities.bimodal is False
    assert exp_none.predicted_respiratory_rate_bpm is None
    assert "Both physiological input channels were absent" in exp_none.explanation_text
    assert exp_none.requires_review is True


def test_poor_signal_quality_handling(sample_clean_window, sample_model_output):
    """4. Test that degraded signal quality raises caution and flags review."""
    engine = ClinicalExplanationEngine()

    win_flat = sample_clean_window.copy()
    bad_ecg = sample_clean_window["ecg_input"].copy()
    bad_ecg[: int(len(bad_ecg) * 0.50)] = 0.0
    win_flat["ecg_input"] = bad_ecg

    exp = engine.generate_explanation(win_flat, sample_model_output, pipeline_mode="LIVE_INFERENCE")
    assert exp.signal_quality.is_usable is False
    assert exp.signal_quality.ecg_quality_tier in ("DEGRADED", "UNUSABLE")
    assert "Caution: ECG signal quality is" in exp.explanation_text
    assert exp.requires_review is True
    assert "COMPROMISED_SIGNAL_QUALITY" in exp.review_reasons


def test_uncertainty_handling(sample_clean_window):
    """5. Test uncertainty tier classification and narrative representation."""
    engine = ClinicalExplanationEngine()

    high_unc_out = {"rr_pred": 16.0, "log_variance": 2.5}
    exp_high = engine.generate_explanation(sample_clean_window, high_unc_out, pipeline_mode="LIVE_INFERENCE")
    assert exp_high.prediction_uncertainty.uncertainty_tier == "ELEVATED"
    assert exp_high.prediction_uncertainty.predicted_std_bpm > 2.5
    assert "Elevated" in exp_high.explanation_text
    assert exp_high.requires_review is True
    assert "ELEVATED_PREDICTIVE_UNCERTAINTY" in exp_high.review_reasons

    low_unc_out = {"rr_pred": 16.0, "log_variance": 0.0}
    exp_low = engine.generate_explanation(sample_clean_window, low_unc_out, pipeline_mode="LIVE_INFERENCE")
    assert exp_low.prediction_uncertainty.uncertainty_tier == "LOW"


def test_prolonged_pause_flag_handling(sample_clean_window, sample_model_output):
    """6. Test prolonged pause flag handling in research mode vs live mode."""
    engine = ClinicalExplanationEngine()

    pause_win = sample_clean_window.copy()
    pause_win["has_prolonged_pause"] = True
    pause_win["pause_flag"] = True
    pause_win["prolonged_intervals_sec"] = [18.2]

    # In RESEARCH_EVALUATION mode: explicit research observation
    exp_rsch = engine.generate_explanation(pause_win, sample_model_output, pipeline_mode="RESEARCH_EVALUATION")
    assert exp_rsch.prolonged_pause_evidence.reference_pause_flag is True
    assert exp_rsch.prolonged_pause_evidence.max_interval_sec == 18.2
    assert "Research Annotation Observation: An extended interval was present in the reference breath annotations" in exp_rsch.explanation_text
    assert "does not constitute a clinical diagnosis of central or obstructive sleep apnea" in exp_rsch.explanation_text
    assert exp_rsch.requires_review is True
    assert "PROLONGED_RESPIRATORY_PAUSE_FLAG" in exp_rsch.review_reasons

    # In LIVE_INFERENCE mode: reference pause is strictly quarantined
    exp_live = engine.generate_explanation(pause_win, sample_model_output, pipeline_mode="LIVE_INFERENCE")
    assert exp_live.prolonged_pause_evidence.reference_pause_flag is None
    assert exp_live.prolonged_pause_evidence.evidence_source == "LIVE_DETECTOR_UNAVAILABLE"
    assert "extended interval was present in the reference" not in exp_live.explanation_text


def test_attribution_evidence_grounding(sample_clean_window, sample_model_output, sample_xai_entry):
    """7. Test attribution evidence representation and non-causal disclaimer."""
    engine = ClinicalExplanationEngine()
    exp = engine.generate_explanation(sample_clean_window, sample_model_output, sample_xai_entry, pipeline_mode="LIVE_INFERENCE")

    assert exp.attribution_observations is not None
    assert "3.78x concentration around detected R-peaks" in exp.explanation_text
    assert "they do not establish which physiological mechanism" in exp.explanation_text
    assert "Respiratory Sinus Arrhythmia" in exp.explanation_text


def test_no_unsupported_diagnosis_generation(sample_clean_window, sample_model_output):
    """8. Test that forbidden diagnostic and prescriptive terms are detected and rejected."""
    clean_text = "CardioRespNet estimated a respiratory rate of 16.2 breaths per minute."
    errors = ExplanationValidator.check_prohibited_phrases(clean_text)
    assert len(errors) == 0

    bad_text = "The patient is diagnosed with sleep apnea and we prescribe continuous positive airway pressure."
    bad_errors = ExplanationValidator.check_prohibited_phrases(bad_text)
    assert len(bad_errors) >= 2
    assert any("diagnosed with" in e for e in bad_errors)
    assert any("prescribe" in e for e in bad_errors)

    engine = ClinicalExplanationEngine()
    exp = engine.generate_explanation(sample_clean_window, sample_model_output, pipeline_mode="LIVE_INFERENCE")
    validator_errors = ExplanationValidator.check_prohibited_phrases(exp.explanation_text)
    assert len(validator_errors) == 0


def test_numerical_provenance_validation(sample_clean_window, sample_model_output):
    """9. Test numerical provenance: ungrounded numbers trigger validation failure."""
    engine = ClinicalExplanationEngine()
    exp = engine.generate_explanation(sample_clean_window, sample_model_output, pipeline_mode="LIVE_INFERENCE")

    prov_errors = ExplanationValidator.check_numerical_provenance(exp)
    assert len(prov_errors) == 0

    tampered_exp = exp.model_copy(update={"explanation_text": exp.explanation_text + " Fabricated metric: 999.4."})
    tampered_errors = ExplanationValidator.check_numerical_provenance(tampered_exp)
    assert len(tampered_errors) > 0
    assert any("999.4" in e for e in tampered_errors)


def test_reproducible_deterministic_explanations(sample_clean_window, sample_model_output, sample_xai_entry):
    """10. Test that identical inputs yield bit-for-bit identical explanation text."""
    engine = ClinicalExplanationEngine()

    exp1 = engine.generate_explanation(sample_clean_window, sample_model_output, sample_xai_entry, event_id="fixed_evt", pipeline_mode="LIVE_INFERENCE")
    exp2 = engine.generate_explanation(sample_clean_window, sample_model_output, sample_xai_entry, event_id="fixed_evt", pipeline_mode="LIVE_INFERENCE")

    assert exp1.explanation_text == exp2.explanation_text
    assert exp1.requires_review == exp2.requires_review
    assert exp1.review_reasons == exp2.review_reasons


def test_invalid_or_missing_input_handling():
    """11. Test engine robustness on empty dictionary inputs and corrupted numbers."""
    engine = ClinicalExplanationEngine()

    empty_win = {
        "recording_id": "test_empty",
        "window_index": 0,
        "start_time_s": 0.0,
        "end_time_s": 30.0,
        "ecg_input": None,
        "ppg_input": None
    }
    empty_out = {"rr_pred": None, "log_variance": None}

    exp = engine.generate_explanation(empty_win, empty_out, pipeline_mode="LIVE_INFERENCE")
    assert exp.predicted_respiratory_rate_bpm is None
    assert exp.prediction_uncertainty.uncertainty_tier == "UNAVAILABLE"
    assert exp.requires_review is True
    assert "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" in exp.review_reasons


# =========================================================================
# SCIENTIFIC SAFETY & EVIDENCE-SEPARATION AUDIT TESTS (SECTION 7)
# =========================================================================

def test_reference_labels_cannot_enter_live_inference(sample_clean_window, sample_model_output):
    """12. Test that reference annotations, annotator IDs, and error metrics CANNOT leak into LIVE_INFERENCE."""
    engine = ClinicalExplanationEngine()

    win_with_ref = sample_clean_window.copy()
    win_with_ref["target_rr_ann1"] = 16.18
    win_with_ref["target_is_valid_ann1"] = True

    exp_live = engine.generate_explanation(
        window_dict=win_with_ref,
        model_output=sample_model_output,
        pipeline_mode="LIVE_INFERENCE"
    )

    # 1. Schema must not have research_evaluation context
    assert exp_live.research_evaluation is None

    # 2. Evidence references must not have reference targets
    for ref in exp_live.evidence_references:
        assert not ref.startswith("research_reference_rr:")
        assert not ref.startswith("annotator:")

    # 3. Text must not contain research benchmark keywords
    text_lower = exp_live.explanation_text.lower()
    assert "research benchmark" not in text_lower
    assert "annotator 1" not in text_lower
    assert "ground-truth" not in text_lower
    assert "absolute error:" not in text_lower


def test_reference_pause_flags_cannot_become_live_alerts(sample_clean_window, sample_model_output):
    """13. Test that reference-derived pause flags are quarantined and cannot create live alerts."""
    engine = ClinicalExplanationEngine()

    pause_win = sample_clean_window.copy()
    pause_win["has_prolonged_pause"] = True
    pause_win["pause_flag"] = True
    pause_win["prolonged_intervals_sec"] = [19.4]

    exp_live = engine.generate_explanation(
        window_dict=pause_win,
        model_output=sample_model_output,
        pipeline_mode="LIVE_INFERENCE"
    )

    # In live inference, evidence source must indicate live detector is unavailable
    assert exp_live.prolonged_pause_evidence.evidence_source == "LIVE_DETECTOR_UNAVAILABLE"
    assert exp_live.prolonged_pause_evidence.reference_pause_flag is None
    assert exp_live.prolonged_pause_evidence.live_pause_detected is False
    assert len(exp_live.prolonged_pause_evidence.prolonged_intervals_sec) == 0

    # Explanation text must not state that a prolonged pause was detected
    assert "prolonged respiratory interval flag" not in exp_live.explanation_text.lower()
    assert "19.4" not in exp_live.explanation_text


def test_research_and_live_schemas_separated(sample_clean_window, sample_model_output):
    """14. Test that RESEARCH_EVALUATION mode and LIVE_INFERENCE mode produce distinct schemas."""
    engine = ClinicalExplanationEngine()

    win = sample_clean_window.copy()
    win["target_rr_ann1"] = 16.18

    exp_live = engine.generate_explanation(win, sample_model_output, pipeline_mode="LIVE_INFERENCE")
    exp_rsch = engine.generate_explanation(win, sample_model_output, pipeline_mode="RESEARCH_EVALUATION")

    assert exp_live.pipeline_mode == "LIVE_INFERENCE"
    assert exp_rsch.pipeline_mode == "RESEARCH_EVALUATION"

    assert exp_live.research_evaluation is None
    assert exp_rsch.research_evaluation is not None
    assert exp_rsch.research_evaluation.reference_rr_bpm == 16.18


def test_zero_replaced_ppg_marked_experimental_ood(sample_clean_window, sample_model_output):
    """15. Test that zero-replaced PPG is explicitly flagged as experimental OOD and NOT validated unimodal."""
    engine = ClinicalExplanationEngine()

    win_zero_ppg = sample_clean_window.copy()
    win_zero_ppg["ppg_input"] = np.zeros_like(sample_clean_window["ppg_input"])

    exp = engine.generate_explanation(
        window_dict=win_zero_ppg,
        model_output=sample_model_output,
        pipeline_mode="LIVE_INFERENCE",
        is_ppg_zero_replaced=True
    )

    assert exp.available_modalities.ppg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
    assert exp.available_modalities.is_out_of_distribution is True
    assert exp.available_modalities.validated_unimodal_model is False
    assert "PPG experimentally replaced with zero" in exp.explanation_text
    assert "Out-of-Distribution Warning" in exp.explanation_text
    assert "There is currently no separately trained and validated unimodal model" in exp.explanation_text
    assert exp.requires_review is True
    assert "PPG_EXPERIMENTALLY_ZERO_REPLACED" in exp.review_reasons


def test_low_uncertainty_cannot_suppress_signal_quality_warning(sample_clean_window):
    """16. Test that low model uncertainty CANNOT suppress reviews or warnings for poor signal quality or OOD."""
    engine = ClinicalExplanationEngine()

    # Flatline ECG with artificially low log-variance (std = exp(-2.0) ~ 0.13 bpm)
    bad_ecg_win = sample_clean_window.copy()
    bad_ecg = sample_clean_window["ecg_input"].copy()
    bad_ecg[: int(len(bad_ecg) * 0.60)] = 0.0
    bad_ecg_win["ecg_input"] = bad_ecg

    low_unc_out = {"rr_pred": 16.0, "log_variance": -4.0}  # Ultra-low uncertainty

    exp = engine.generate_explanation(
        window_dict=bad_ecg_win,
        model_output=low_unc_out,
        pipeline_mode="LIVE_INFERENCE"
    )

    assert exp.prediction_uncertainty.uncertainty_tier == "LOW"
    assert exp.signal_quality.is_usable is False
    # Crucial safety check: requires_review must remain True!
    assert exp.requires_review is True
    assert "COMPROMISED_SIGNAL_QUALITY" in exp.review_reasons
    assert "Important Safety Notice: Low predicted model uncertainty does NOT confirm prediction reliability" in exp.explanation_text


def test_sqi_categories_use_documented_thresholds(sample_clean_window):
    """17. Test that SQI evaluation conforms to documented 0.70 and 0.50 engineering thresholds."""
    ecg = sample_clean_window["ecg_input"]
    ppg = sample_clean_window["ppg_input"]

    ecg_sqi = compute_ecg_sqi(ecg, fs=125.0)
    ppg_sqi = compute_ppg_sqi(ppg, fs=125.0)

    # Verify documented thresholds
    if ecg_sqi["composite_sqi"] >= 0.70:
        assert ecg_sqi["quality_tier"] == "OPTIMAL"
    elif ecg_sqi["composite_sqi"] >= 0.50:
        assert ecg_sqi["quality_tier"] == "ACCEPTABLE"
    else:
        assert ecg_sqi["quality_tier"] in ("DEGRADED", "UNUSABLE")

    if ppg_sqi["composite_sqi"] >= 0.70:
        assert ppg_sqi["quality_tier"] == "OPTIMAL"
    elif ppg_sqi["composite_sqi"] >= 0.50:
        assert ppg_sqi["quality_tier"] == "ACCEPTABLE"
    else:
        assert ppg_sqi["quality_tier"] in ("DEGRADED", "UNUSABLE")


def test_no_causal_failure_or_mechanism_claims(sample_clean_window, sample_model_output, sample_xai_entry):
    """18. Test that no generalized causal failure claims or mechanism assertions are generated."""
    engine = ClinicalExplanationEngine()

    win_high_err = sample_clean_window.copy()
    win_high_err["target_rr_ann1"] = 26.13  # Large error vs pred 16.16

    exp = engine.generate_explanation(
        window_dict=win_high_err,
        model_output=sample_model_output,
        xai_entry=sample_xai_entry,
        pipeline_mode="RESEARCH_EVALUATION"
    )

    text_lower = exp.explanation_text.lower()
    # Generalized claim removed:
    assert "discrepancies occurred primarily during rapid breathing" not in text_lower
    # Causal disclaimer present in high-error note:
    assert "does not establish a causal failure mechanism" in text_lower
    # Attribution physiological mechanism disclaimer present:
    assert "they do not establish which physiological mechanism" in text_lower
