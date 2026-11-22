"""
Structured Clinical Explanation Schema for CardioRespNet.
Defines Pydantic v2 schemas for evidence-grounded clinical explanations.
Enforces strict separation:
- LIVE_INFERENCE mode vs. RESEARCH_EVALUATION mode
- Predicted physiological values from reference targets
- Model uncertainty from signal quality
- Algorithmic gradient attributions from biological mechanisms
- Automated alerts from clinical diagnoses
- Experimental out-of-distribution (OOD) ablation from validated unimodal models
"""

from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class SignalQualityMetrics(BaseModel):
    """Objective signal quality indices for input physiological waveforms."""
    model_config = ConfigDict(extra="forbid")

    ecg_composite_sqi: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Composite ECG Signal Quality Index [0.0, 1.0]"
    )
    ecg_quality_tier: str = Field(
        ..., description="Engineering-defined quality tier: OPTIMAL, ACCEPTABLE, DEGRADED, UNUSABLE, or UNAVAILABLE"
    )
    ppg_composite_sqi: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Composite PPG Signal Quality Index [0.0, 1.0]"
    )
    ppg_quality_tier: str = Field(
        ..., description="Engineering-defined quality tier: OPTIMAL, ACCEPTABLE, DEGRADED, UNUSABLE, or UNAVAILABLE"
    )
    is_usable: bool = Field(
        ..., description="Whether both required modalities meet minimum processing usability criteria"
    )
    quality_alert: Optional[str] = Field(
        None, description="Explicit warning string if signal quality is compromised"
    )
    thresholds_note: str = Field(
        "OPTIMAL (>=0.70), ACCEPTABLE (0.50-0.70), and DEGRADED (<0.50) are provisional engineering categories, not clinically validated thresholds.",
        description="Explicit documentation of SQI category status"
    )


class ModalityAvailability(BaseModel):
    """Availability and distribution status of sensor streams during the analyzed window."""
    model_config = ConfigDict(extra="forbid")

    ecg_available: bool = Field(..., description="Whether ECG waveform was present and non-zero")
    ppg_available: bool = Field(..., description="Whether PPG waveform was present and non-zero")
    bimodal: bool = Field(..., description="Whether both ECG and PPG inputs were provided in standard operation")
    ecg_status: str = Field(
        ..., description="Status: NORMAL, MODALITY_MISSING, MODALITY_LOW_QUALITY, or MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
    )
    ppg_status: str = Field(
        ..., description="Status: NORMAL, MODALITY_MISSING, MODALITY_LOW_QUALITY, or MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
    )
    is_out_of_distribution: bool = Field(
        ..., description="True if any modality is missing or zero-replaced in this bimodal architecture"
    )
    validated_unimodal_model: bool = Field(
        False, description="Always False; CardioRespNet is a jointly trained bimodal network with no dedicated unimodal model"
    )
    missing_modalities: List[str] = Field(
        default_factory=list, description="List of absent modalities: ['ECG'], ['PPG'], etc."
    )


class AttributionObservations(BaseModel):
    """Verified XAI attribution measurements from Integrated Gradients."""
    model_config = ConfigDict(extra="forbid")

    ecg_rpeak_concentration_factor: Optional[float] = Field(
        None, ge=0.0, description="Attribution concentration factor in +/- 75 ms around ECG R-peaks"
    )
    ecg_peak_energy_ratio: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Fraction of absolute ECG attribution within R-peak ROIs"
    )
    ppg_pulse_concentration_factor: Optional[float] = Field(
        None, ge=0.0, description="Attribution concentration factor in +/- 75 ms around PPG systolic peaks"
    )
    ppg_pulse_energy_ratio: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Fraction of absolute PPG attribution within systolic peak ROIs"
    )
    completeness_residual_bpm: Optional[float] = Field(
        None, description="Axiomatic completeness residual sum(attributions) - (F(x) - F(x0)) in bpm"
    )
    baseline_type: Optional[str] = Field(
        None, description="Reference baseline used for attribution: 'zero' or 'smoothed'"
    )
    attribution_summary: str = Field(
        ..., description="Evidence-grounded narrative summary of gradient sensitivity"
    )


class ModelUncertainty(BaseModel):
    """Predictive uncertainty from CardioRespNet aleatoric uncertainty head."""
    model_config = ConfigDict(extra="forbid")

    predicted_log_variance: Optional[float] = Field(
        None, description="Raw scalar output from uncertainty head log(sigma^2)"
    )
    predicted_std_bpm: Optional[float] = Field(
        None, ge=0.0, description="Standard deviation sigma = exp(0.5 * log_var) in bpm"
    )
    uncertainty_tier: str = Field(
        ..., description="Uncertainty category: LOW (<1.7 bpm), MODERATE (1.7-2.5 bpm), ELEVATED (>2.5 bpm), or UNAVAILABLE"
    )
    is_calibrated: bool = Field(
        False, description="Flag indicating whether post-hoc calibration was applied (False for raw model variance)"
    )
    calibration_warning: str = Field(
        "Predicted uncertainty reflects uncalibrated model output variance. Low uncertainty does NOT confirm prediction accuracy or override signal quality warnings.",
        description="Explicit limitation of predictive uncertainty"
    )


class ProlongedPauseEvidence(BaseModel):
    """
    Evidence regarding prolonged respiratory pauses (> 15 seconds).
    Strictly isolates reference-derived pauses (research mode) from live signal detectors.
    """
    model_config = ConfigDict(extra="forbid")

    evidence_source: Literal["RESEARCH_REFERENCE_ANNOTATION", "LIVE_DETECTOR_UNAVAILABLE", "LIVE_SIGNAL_DETECTOR"] = Field(
        ..., description="Source of the pause observation"
    )
    reference_pause_flag: Optional[bool] = Field(
        None, description="True if prolonged pause existed in reference breath annotations (RESEARCH_EVALUATION mode ONLY)"
    )
    live_pause_detected: Optional[bool] = Field(
        None, description="True if a validated live signal-based pause detector flagged the window (LIVE_INFERENCE mode)"
    )
    prolonged_intervals_sec: List[float] = Field(
        default_factory=list, description="Durations of detected prolonged intervals in seconds (research mode only)"
    )
    max_interval_sec: Optional[float] = Field(
        None, description="Longest observed respiratory interval in this window"
    )
    requires_clinical_review: bool = Field(
        ..., description="True if pause observation requires clinical review"
    )


class ResearchEvaluationContext(BaseModel):
    """
    Research-only evaluation context for retrospective benchmarking.
    PROHIBITED from appearing in LIVE_INFERENCE mode.
    """
    model_config = ConfigDict(extra="forbid")

    reference_rr_bpm: Optional[float] = Field(
        None, description="Independent ground-truth respiratory rate from breath annotations"
    )
    annotator_id: Optional[str] = Field(
        None, description="Reference annotator identifier (e.g. 'Annotator 1')"
    )
    prediction_error_bpm: Optional[float] = Field(
        None, ge=0.0, description="Absolute error |predicted - reference| in bpm"
    )
    is_high_error_window: Optional[bool] = Field(
        None, description="True if absolute prediction error exceeds 5.0 bpm"
    )
    research_disclaimer: str = Field(
        "RESEARCH ONLY: Reference targets and error metrics are retrospective research benchmarks and cannot exist during live clinical deployment.",
        description="Boundary disclaimer"
    )


class StructuredClinicalExplanation(BaseModel):
    """
    Root validated Pydantic schema for evidence-grounded clinical explanations.
    Guarantees strict separation between LIVE_INFERENCE and RESEARCH_EVALUATION pathways.
    """
    model_config = ConfigDict(extra="forbid")

    pipeline_mode: Literal["LIVE_INFERENCE", "RESEARCH_EVALUATION"] = Field(
        ..., description="Explicit execution pathway: LIVE_INFERENCE or RESEARCH_EVALUATION"
    )
    event_id: str = Field(..., description="Unique deterministic explanation event ID")
    timestamp_iso: str = Field(..., description="ISO 8601 creation timestamp")
    recording_id: str = Field(..., description="Source dataset recording identifier")
    patient_id: Optional[str] = Field(None, description="Anonymized patient identifier")
    window_index: int = Field(..., ge=0, description="Zero-based window index within recording")
    start_time_s: float = Field(..., ge=0.0, description="Window start time in seconds")
    end_time_s: float = Field(..., ge=0.0, description="Window end time in seconds")

    predicted_respiratory_rate_bpm: Optional[float] = Field(
        None, description="CardioRespNet predicted continuous respiratory rate in bpm, or None if uncomputable"
    )
    prediction_uncertainty: ModelUncertainty = Field(
        ..., description="Model predictive variance and uncertainty tier"
    )
    signal_quality: SignalQualityMetrics = Field(
        ..., description="Signal quality metrics for input physiological signals"
    )
    available_modalities: ModalityAvailability = Field(
        ..., description="Sensor stream availability and distribution status"
    )
    attribution_observations: Optional[AttributionObservations] = Field(
        None, description="XAI attribution metrics if Integrated Gradients was computed"
    )
    prolonged_pause_evidence: ProlongedPauseEvidence = Field(
        ..., description="Evidence regarding prolonged respiratory pauses"
    )
    research_evaluation: Optional[ResearchEvaluationContext] = Field(
        None, description="Retrospective research benchmark targets (RESEARCH_EVALUATION mode ONLY; strictly null in LIVE_INFERENCE)"
    )

    explanation_text: str = Field(
        ..., description="Deterministic, evidence-grounded clinical narrative generated by NLP engine"
    )
    evidence_references: List[str] = Field(
        ..., description="List of source data keys and measurement IDs supporting the explanation"
    )
    limitations: List[str] = Field(
        ..., description="Explicit methodological and biological limitations associated with this output"
    )
    requires_review: bool = Field(
        ..., description="Boolean flag indicating whether clinical oversight or manual inspection is required"
    )
    review_reasons: List[str] = Field(
        default_factory=list, description="Specific triggers requiring review"
    )
    explanation_version: str = Field(
        "2.0.0", description="Schema and engine version string"
    )
