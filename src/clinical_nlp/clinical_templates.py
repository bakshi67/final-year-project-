"""
Deterministic Clinical Language Templates for CardioRespNet Explanation Engine.
Provides rule-based, evidence-grounded template generation.
Strictly adheres to clinical safety and evidence-separation rules:
- LIVE_INFERENCE mode suppresses all ground-truth labels and reference pause flags.
- RESEARCH_EVALUATION mode explicitly marks benchmarks and reference-derived pauses.
- Missing and zero-replaced modalities are explicitly flagged as out-of-distribution (OOD).
- Explicitly states that no validated unimodal model currently exists.
- Low model uncertainty is disclaimed from overriding signal quality or missingness.
- No medical diagnoses or treatment recommendations.
- No generalized, unsupported failure claims.
"""

from typing import Optional, List, Dict, Any
from src.clinical_nlp.explanation_schema import (
    SignalQualityMetrics,
    ModalityAvailability,
    AttributionObservations,
    ModelUncertainty,
    ProlongedPauseEvidence,
    ResearchEvaluationContext,
)


def format_modality_description(modalities: ModalityAvailability) -> str:
    """Formats textual description of available inputs and flags OOD conditions."""
    if modalities.bimodal:
        return "synchronized ECG and PPG inputs in standard bimodal operation"
    elif modalities.ecg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED":
        return "PPG input with ECG experimentally replaced with zero (stress-test condition)"
    elif modalities.ppg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED":
        return "ECG input with PPG experimentally replaced with zero (stress-test condition)"
    elif modalities.ecg_available and modalities.ppg_available:
        return "synchronized ECG and PPG inputs (with compromised signal quality)"
    elif modalities.ecg_available and not modalities.ppg_available:
        return "ECG input only (PPG missing or dropped)"
    elif modalities.ppg_available and not modalities.ecg_available:
        return "PPG input only (ECG missing or dropped)"
    else:
        return "no available input modalities"


def render_prediction_lead(
    predicted_rr: Optional[float],
    duration_s: float,
    start_time_s: float,
    end_time_s: float,
    recording_id: str,
    modalities: ModalityAvailability
) -> str:
    """Renders the opening statement describing model estimation."""
    mod_desc = format_modality_description(modalities)

    lead_parts = []
    if predicted_rr is not None:
        lead_parts.append(
            f"CardioRespNet estimated a respiratory rate of {predicted_rr:.1f} breaths per minute "
            f"for the analyzed {duration_s:.0f}-second signal window ({start_time_s:.1f}s to {end_time_s:.1f}s "
            f"in recording {recording_id}). The estimation is derived from {mod_desc}."
        )
    else:
        lead_parts.append(
            f"CardioRespNet could not generate a reliable continuous respiratory rate prediction "
            f"for the analyzed {duration_s:.0f}-second signal window ({start_time_s:.1f}s to {end_time_s:.1f}s "
            f"in recording {recording_id}) due to input data constraints."
        )

    # Out-of-distribution caveat for missing or zero-replaced inputs
    if modalities.is_out_of_distribution:
        lead_parts.append(
            "Out-of-Distribution Warning: CardioRespNet was trained as a bimodal neural network requiring "
            "simultaneous ECG and PPG. Operating with a missing or zero-replaced channel creates an out-of-distribution "
            "input condition. There is currently no separately trained and validated unimodal model for this configuration."
        )

    return " ".join(lead_parts)


def render_signal_quality_section(
    sqi: SignalQualityMetrics,
    modalities: ModalityAvailability
) -> str:
    """Renders objective signal quality evaluation with engineering category notes."""
    if not modalities.ecg_available and not modalities.ppg_available:
        return (
            "Input Availability Alert: Both physiological input channels were absent or zeroed. "
            "No signal quality could be computed."
        )

    parts = []
    # Both usable and acceptable/optimal
    if sqi.is_usable and sqi.ecg_quality_tier in ("OPTIMAL", "ACCEPTABLE") and sqi.ppg_quality_tier in ("OPTIMAL", "ACCEPTABLE"):
        ecg_str = f"ECG quality is evaluated as {sqi.ecg_quality_tier} (composite SQI: {sqi.ecg_composite_sqi:.2f})" if sqi.ecg_composite_sqi is not None else f"ECG quality: {sqi.ecg_quality_tier}"
        ppg_str = f"PPG quality is {sqi.ppg_quality_tier} (composite SQI: {sqi.ppg_composite_sqi:.2f})" if sqi.ppg_composite_sqi is not None else f"PPG quality: {sqi.ppg_quality_tier}"
        parts.append(
            f"Signal Quality: {ecg_str}, and {ppg_str}. "
            f"Note: Quality tiers are engineering-defined signal metrics, not clinically validated classifications."
        )
        return " ".join(parts)

    # Specific degradations
    if sqi.ecg_quality_tier in ("DEGRADED", "UNUSABLE"):
        sqi_val = f" (composite SQI: {sqi.ecg_composite_sqi:.2f})" if sqi.ecg_composite_sqi is not None else ""
        parts.append(f"Caution: ECG signal quality is {sqi.ecg_quality_tier}{sqi_val}, indicating elevated noise or baseline disturbance.")
    elif sqi.ecg_quality_tier == "UNAVAILABLE":
        parts.append(f"Modality Status: ECG channel is {modalities.ecg_status}.")

    if sqi.ppg_quality_tier in ("DEGRADED", "UNUSABLE"):
        sqi_val = f" (composite SQI: {sqi.ppg_composite_sqi:.2f})" if sqi.ppg_composite_sqi is not None else ""
        parts.append(f"Caution: PPG signal quality is {sqi.ppg_quality_tier}{sqi_val}, indicating potential sensor motion or dampened pulse waves.")
    elif sqi.ppg_quality_tier == "UNAVAILABLE":
        parts.append(f"Modality Status: PPG channel is {modalities.ppg_status}.")

    if not sqi.is_usable:
        parts.append("Overall signal quality does not meet standard processing usability criteria.")

    return " ".join(parts)


def render_uncertainty_section(
    uncertainty: ModelUncertainty,
    modalities: ModalityAvailability,
    sqi: SignalQualityMetrics
) -> str:
    """
    Renders model predictive uncertainty.
    Explicitly states that low uncertainty cannot suppress warnings for poor signal quality or missing modalities.
    """
    if uncertainty.uncertainty_tier == "UNAVAILABLE" or uncertainty.predicted_std_bpm is None:
        return "Model Uncertainty: Predictive uncertainty was unavailable for this window."

    base_str = (
        f"Model Uncertainty: The model predicted an aleatoric uncertainty standard deviation of "
        f"{uncertainty.predicted_std_bpm:.1f} bpm ({uncertainty.uncertainty_tier} uncertainty tier). "
        f"This metric reflects neural network output variance rather than a calibrated clinical confidence interval."
    )

    warnings = []
    if uncertainty.uncertainty_tier == "ELEVATED":
        warnings.append("Elevated predictive uncertainty indicates higher dispersion in the model's latent representation.")

    # Critical safety guardrail: low uncertainty does not override sensor corruption or OOD inputs
    if (not sqi.is_usable or modalities.is_out_of_distribution) and uncertainty.uncertainty_tier == "LOW":
        warnings.append(
            "Important Safety Notice: Low predicted model uncertainty does NOT confirm prediction reliability "
            "or override warnings when input modalities are degraded, missing, or operating out-of-distribution."
        )

    if warnings:
        return f"{base_str} {' '.join(warnings)}"
    return base_str


def render_attribution_section(attribution: Optional[AttributionObservations]) -> Optional[str]:
    """Renders attribution observations with strict non-causal guardrails."""
    if attribution is None:
        return None

    return (
        f"Model Attribution: {attribution.attribution_summary}. "
        f"Methodological Note: Integrated Gradients attributions reflect the neural network's gradient sensitivity "
        f"to these temporal intervals; they do not establish which physiological mechanism (such as Respiratory "
        f"Sinus Arrhythmia or amplitude modulation) the model utilized."
    )


def render_pause_alert_section(
    pause_evidence: ProlongedPauseEvidence,
    pipeline_mode: str
) -> Optional[str]:
    """
    Renders prolonged respiratory pause alerts.
    Strictly isolated by pipeline mode:
    - LIVE_INFERENCE: Returns None (no live signal-based detector deployed).
    - RESEARCH_EVALUATION: Explicitly labels pause as a retrospective reference annotation flag.
    """
    if pipeline_mode == "LIVE_INFERENCE":
        # Live inference does not generate reference-annotation pause alerts
        return None

    if not pause_evidence.reference_pause_flag:
        return None

    if pause_evidence.prolonged_intervals_sec:
        int_str = f" (detected intervals: {', '.join(f'{x:.1f}s' for x in pause_evidence.prolonged_intervals_sec)})"
    else:
        int_str = " (interval exceeding 15.0 seconds)"

    return (
        f"Research Annotation Observation: An extended interval was present in the reference breath annotations "
        f"for this experimental window{int_str}. This flag reflects reference annotation timing in an offline "
        f"research setting; it does not constitute a clinical diagnosis of central or obstructive sleep apnea, "
        f"nor does it represent a confirmed live apnea event."
    )


def render_range_observation(predicted_rr: Optional[float]) -> Optional[str]:
    """Observes if predictions fall near boundary regions of observed training data."""
    if predicted_rr is None:
        return None

    if predicted_rr < 8.0:
        return (
            f"Range Observation: The estimated respiratory rate ({predicted_rr:.1f} bpm) is near the lower "
            f"boundary of resting physiological rates in the dataset."
        )
    elif predicted_rr > 24.0:
        return (
            f"Range Observation: The estimated respiratory rate ({predicted_rr:.1f} bpm) approaches or exceeds "
            f"the upper boundary of typical training targets (observed training maximum: 25.3 bpm), where empirical "
            f"validation demonstrated increased estimation error."
        )
    return None


def render_research_evaluation_section(
    research_eval: Optional[ResearchEvaluationContext],
    pipeline_mode: str
) -> Optional[str]:
    """
    Renders research reference comparisons for benchmarking.
    STRICT BOUNDARY: Returns None in LIVE_INFERENCE mode.
    Removes unsupported generalized failure claims.
    """
    if pipeline_mode == "LIVE_INFERENCE" or research_eval is None or research_eval.reference_rr_bpm is None:
        return None

    err_str = f" (absolute error: {research_eval.prediction_error_bpm:.1f} bpm)" if research_eval.prediction_error_bpm is not None else ""
    base_text = (
        f"Research Benchmark Context: The independent ground-truth respiratory rate from {research_eval.annotator_id or 'reference annotations'} "
        f"is {research_eval.reference_rr_bpm:.1f} bpm{err_str}."
    )

    if research_eval.is_high_error_window:
        return (
            f"{base_text} Analysis Note: In this specific evaluation window, an absolute error of "
            f"{research_eval.prediction_error_bpm:.1f} bpm was observed between the model prediction and reference annotation. "
            f"Attribution or morphological analysis of this individual window does not establish a causal failure mechanism."
        )
    return base_text


def render_clinical_disclaimer() -> str:
    """Standard clinical governance disclaimer."""
    return (
        "Clinical Governance Notice: CardioRespNet is an artificial intelligence research prototype and does not provide "
        "medical diagnoses, clinical classifications, or treatment recommendations. A normal-range numerical estimate "
        "does not confirm patient physiological health. All outputs require independent clinician verification."
    )
