"""
ESHE (Explainable Semantic Health Event) Schema.
Defines versioned, strictly validated Pydantic v2 schemas for semantic health events
in AI-assisted Remote Patient Monitoring (RPM).

Safety and Evidence Separation:
- LIVE_INFERENCE mode strictly prohibits reference respiratory rates, manual breath
  annotations, annotator IDs, and retrospective error metrics.
- RESEARCH_EVALUATION mode confines all benchmark references to research_metadata.
- Reference-derived prolonged pauses never generate live clinical apnea alarms.
- Missing or zero-replaced modalities retain explicit out-of-distribution (OOD) status.
- Low predicted uncertainty cannot override signal quality or missingness warnings.
- Event categories represent engineering classifications, not medical diagnoses.
"""

from enum import Enum
from typing import List, Optional, Dict, Any, Literal
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator


class ESHEEventType(str, Enum):
    """
    Standardized engineering event types for ESHE health-event messages.
    These are algorithmic signal and state classifications, NOT medical diagnoses.
    """
    RESPIRATORY_RATE_ESTIMATE = "RESPIRATORY_RATE_ESTIMATE"
    SIGNAL_QUALITY_WARNING = "SIGNAL_QUALITY_WARNING"
    MODALITY_UNAVAILABLE = "MODALITY_UNAVAILABLE"
    MODEL_UNCERTAINTY_WARNING = "MODEL_UNCERTAINTY_WARNING"
    EXPERIMENTAL_OOD_WARNING = "EXPERIMENTAL_OOD_WARNING"
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"


class SignalQualitySummary(BaseModel):
    """Objective signal quality indices for input physiological waveforms."""
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    ecg_composite_sqi: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Composite ECG Signal Quality Index [0.0, 1.0]"
    )
    ecg_quality_tier: str = Field(
        ..., description="Quality tier: OPTIMAL, ACCEPTABLE, DEGRADED, UNUSABLE, or UNAVAILABLE"
    )
    ppg_composite_sqi: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Composite PPG Signal Quality Index [0.0, 1.0]"
    )
    ppg_quality_tier: str = Field(
        ..., description="Quality tier: OPTIMAL, ACCEPTABLE, DEGRADED, UNUSABLE, or UNAVAILABLE"
    )
    is_usable: bool = Field(
        ..., description="Whether both required modalities meet minimum processing usability criteria"
    )
    quality_alert: Optional[str] = Field(
        None, description="Explicit warning string if signal quality is compromised"
    )
    thresholds_note: str = Field(
        "OPTIMAL (>=0.70), ACCEPTABLE (0.50-0.70), and DEGRADED (<0.50) are provisional engineering categories, not clinically validated thresholds.",
        description="Documentation of provisional engineering boundary status"
    )


class XAIEvidenceSummary(BaseModel):
    """Verified Explainable AI attribution metrics from Integrated Gradients."""
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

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
    attribution_summary: Optional[str] = Field(
        None, description="Concise narrative summary of gradient sensitivity"
    )


class OriginalSignalReference(BaseModel):
    """Metadata linkage to original raw or preprocessed signal records."""
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    recording_id: str = Field(..., description="Source dataset recording identifier")
    patient_id: Optional[str] = Field(None, description="Anonymized patient identifier")
    window_index: int = Field(..., ge=0, description="Zero-based window index within recording")
    sampling_rate_hz: float = Field(125.0, gt=0.0, description="Waveform sampling rate in Hz")
    duration_sec: float = Field(30.0, gt=0.0, description="Window duration in seconds")
    storage_uri: Optional[str] = Field(None, description="URI or path to original waveform data")
    waveform_checksum_sha256: Optional[str] = Field(
        None, description="Cryptographic SHA-256 checksum of raw window samples for provenance"
    )


class ESHEResearchMetadata(BaseModel):
    """
    Research-only evaluation context for retrospective benchmarking.
    STRICTLY PROHIBITED from appearing in LIVE_INFERENCE mode events.
    """
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    reference_rr_bpm: Optional[float] = Field(
        None, description="Independent ground-truth respiratory rate from reference breath annotations"
    )
    annotator_id: Optional[str] = Field(
        None, description="Reference annotator identifier (e.g. 'Annotator 1')"
    )
    prediction_error_bpm: Optional[float] = Field(
        None, ge=0.0, description="Absolute prediction error |predicted - reference| in bpm"
    )
    is_high_error_window: Optional[bool] = Field(
        None, description="True if absolute prediction error exceeds 5.0 bpm"
    )
    reference_pause_flag: Optional[bool] = Field(
        None, description="True if prolonged pause was present in reference breath annotations"
    )
    prolonged_intervals_sec: List[float] = Field(
        default_factory=list, description="Durations of detected reference prolonged pauses in seconds"
    )
    research_disclaimer: str = Field(
        "RESEARCH ONLY: Reference targets and error metrics are retrospective benchmarks and are not available in live deployment.",
        description="Research boundary disclaimer"
    )


class ESHEEvent(BaseModel):
    """
    Root Explainable Semantic Health Event (ESHE) model.
    A self-describing, structured semantic message conveying AI predictions,
    predictive uncertainty, signal quality, XAI evidence, and clinical governance notes.
    """
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    # 1. Identification and Versioning
    event_id: str = Field(..., description="Globally unique deterministic ESHE event identifier")
    schema_version: str = Field("1.0.0", description="Semantic event schema version")
    pipeline_mode: Literal["LIVE_INFERENCE", "RESEARCH_EVALUATION"] = Field(
        ..., description="Explicit execution pathway: LIVE_INFERENCE or RESEARCH_EVALUATION"
    )
    timestamp: str = Field(..., description="ISO 8601 formatted UTC creation timestamp")

    # 2. Temporal Window Bounds
    window_start_sec: float = Field(..., ge=0.0, description="Window start time in seconds from recording epoch")
    window_end_sec: float = Field(..., gt=0.0, description="Window end time in seconds from recording epoch")

    # 3. Semantic Classification
    event_type: ESHEEventType = Field(..., description="Primary engineering event classification")

    # 4. CardioRespNet Primary Prediction
    predicted_rr_bpm: Optional[float] = Field(
        None, ge=4.0, le=60.0, description="Predicted respiratory rate in breaths per minute (bpm)"
    )

    # 5. Predictive Uncertainty Head
    model_uncertainty_sigma: Optional[float] = Field(
        None, ge=0.0, description="Aleatoric uncertainty standard deviation sigma = exp(0.5 * log_var) in bpm"
    )
    uncertainty_status: str = Field(
        ..., description="Uncertainty category: LOW (<1.7 bpm), MODERATE (1.7-2.5 bpm), ELEVATED (>=2.5 bpm), or UNAVAILABLE"
    )

    # 6. Signal Quality and Channel Distribution
    signal_quality: SignalQualitySummary = Field(
        ..., description="Objective signal quality indices for input physiological waveforms"
    )
    available_modalities: List[str] = Field(
        ..., description="List of active modalities: ['ECG', 'PPG'], ['ECG'], etc."
    )
    modality_status: Dict[str, str] = Field(
        ..., description="Status map for each modality (e.g. {'ECG': 'NORMAL', 'PPG': 'MODALITY_LOW_QUALITY'})"
    )
    is_out_of_distribution: bool = Field(
        ..., description="True if any modality is missing or experimentally zero-replaced"
    )
    validated_unimodal_model: bool = Field(
        False, description="Always False; CardioRespNet is an obligate bimodal model with no dedicated unimodal model"
    )

    # 7. Clinical Governance and Evidence-Grounded Explanation
    explanation: str = Field(
        ..., description="Deterministic, evidence-grounded clinical narrative from Clinical NLP engine"
    )
    xai_evidence: Optional[XAIEvidenceSummary] = Field(
        None, description="Integrated Gradients attribution summary metrics"
    )
    requires_review: bool = Field(
        ..., description="True if clinician inspection or manual verification is required"
    )
    review_reasons: List[str] = Field(
        default_factory=list, description="Specific triggers requiring clinical review"
    )
    priority_inputs: List[str] = Field(
        default_factory=list, description="Prioritized modalities based on signal quality and attribution mass"
    )
    source_model: str = Field(
        "CardioRespNet_v1", description="Identifier of the source inference model"
    )

    # 8. Provenance and Linkage
    original_signal_reference: Optional[OriginalSignalReference] = Field(
        None, description="Linkage to raw or preprocessed signal record"
    )

    # 9. Research Benchmark Context (RESEARCH_EVALUATION mode ONLY)
    research_metadata: Optional[ESHEResearchMetadata] = Field(
        None, description="Retrospective research benchmark metadata; strictly null in LIVE_INFERENCE"
    )

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp_iso(cls, v: str) -> str:
        """Validates that timestamp is a valid ISO 8601 string."""
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except Exception as e:
            raise ValueError(f"Timestamp must be a valid ISO 8601 string: {v}. Error: {e}")
        return v

    @model_validator(mode="after")
    def validate_temporal_window_bounds(self) -> "ESHEEvent":
        """Ensures window_end_sec > window_start_sec."""
        if self.window_end_sec <= self.window_start_sec:
            raise ValueError(
                f"window_end_sec ({self.window_end_sec}) must be strictly greater than "
                f"window_start_sec ({self.window_start_sec})."
            )
        return self

    @model_validator(mode="after")
    def validate_pathway_separation(self) -> "ESHEEvent":
        """
        Enforces strict boundary between LIVE_INFERENCE and RESEARCH_EVALUATION pathways.
        - LIVE_INFERENCE mode cannot contain research_metadata or research keywords.
        - Research pause annotations cannot be converted into live alarms.
        """
        if self.pipeline_mode == "LIVE_INFERENCE":
            if self.research_metadata is not None:
                raise ValueError(
                    "Safety Violation: research_metadata is prohibited in LIVE_INFERENCE mode."
                )
            # Check for leaked research keywords in explanation
            expl_lower = self.explanation.lower()
            forbidden_keywords = [
                "ground-truth",
                "reference annotation",
                "annotator 1",
                "annotator 2",
                "prediction error:"
            ]
            for kw in forbidden_keywords:
                if kw in expl_lower:
                    raise ValueError(
                        f"Safety Violation: Research benchmark keyword '{kw}' detected in LIVE_INFERENCE explanation."
                    )
        return self

    @model_validator(mode="after")
    def validate_uncertainty_and_review_safety(self) -> "ESHEEvent":
        """
        Enforces that low model uncertainty cannot suppress required reviews
        when signal quality is degraded or modalities are out-of-distribution.
        """
        is_bad_sqi = not self.signal_quality.is_usable
        is_ood = self.is_out_of_distribution

        if (is_bad_sqi or is_ood) and not self.requires_review:
            raise ValueError(
                "Safety Violation: requires_review must be True when signal quality is unusable "
                "or input modalities are out-of-distribution. Low uncertainty cannot suppress review."
            )

        if is_ood and "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" not in self.review_reasons:
            raise ValueError(
                "Safety Violation: OUT_OF_DISTRIBUTION_MODALITY_CONDITION must be present in review_reasons for OOD input."
            )

        return self

    @model_validator(mode="after")
    def validate_unimodal_model_status(self) -> "ESHEEvent":
        """Asserts that validated_unimodal_model is never True (CardioRespNet has no unimodal model)."""
        if self.validated_unimodal_model is True:
            raise ValueError(
                "Safety Violation: validated_unimodal_model must be False. CardioRespNet is an "
                "obligate bimodal network without a separately validated unimodal variant."
            )
        return self
