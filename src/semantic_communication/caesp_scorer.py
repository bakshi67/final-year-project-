"""
CAESP (Confidence-Aware Explainable Semantic Prioritization) Scorer.
Implements the approved seven-dimension mathematical scoring methodology,
missing-dimension dynamic weight renormalization, and independent safety escalation.
"""

import math
from enum import Enum
from typing import Optional, Dict, Any, List, Tuple
from pydantic import BaseModel, Field, ConfigDict

from src.semantic_communication.eshe_schema import ESHEEvent


class CAESPTier(str, Enum):
    """
    Communication-engineering priority tiers for outbound telemetry scheduling.
    These are transmission priorities, NOT clinical triage codes or diagnoses.
    """
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"  # Rank 3 (Highest)
    HIGH_PRIORITY = "HIGH_PRIORITY"                    # Rank 2
    NORMAL_PRIORITY = "NORMAL_PRIORITY"                # Rank 1
    DEFERRED = "DEFERRED"                              # Rank 0


TIER_RANKS: Dict[CAESPTier, int] = {
    CAESPTier.MANUAL_REVIEW_REQUIRED: 3,
    CAESPTier.HIGH_PRIORITY: 2,
    CAESPTier.NORMAL_PRIORITY: 1,
    CAESPTier.DEFERRED: 0,
}


class CAESPConfig(BaseModel):
    """
    Configurable parameters and weights for the CAESP scoring engine.
    Weights are research parameters, not clinically validated values.
    """
    model_config = ConfigDict(extra="forbid")

    # Approved seven-dimension weights (summing exactly to 1.00)
    w_sev: float = Field(0.30, ge=0.0, le=1.0, description="Weight for respiratory-rate deviation")
    w_ood: float = Field(0.20, ge=0.0, le=1.0, description="Weight for out-of-distribution status")
    w_sqi: float = Field(0.15, ge=0.0, le=1.0, description="Weight for signal quality urgency")
    w_unc: float = Field(0.15, ge=0.0, le=1.0, description="Weight for model uncertainty adjustment")
    w_base: float = Field(0.08, ge=0.0, le=1.0, description="Weight for baseline trend deviation")
    w_mqd: float = Field(0.05, ge=0.0, le=1.0, description="Weight for multimodal quality divergence")
    w_comp: float = Field(0.07, ge=0.0, le=1.0, description="Weight for evidence completeness")

    # Priority tier threshold boundaries
    high_priority_threshold: float = Field(65.0, ge=0.0, le=100.0)
    normal_priority_threshold: float = Field(35.0, ge=0.0, le=100.0)

    # Scoring constants
    nominal_rr_anchor: float = Field(16.0, gt=0.0, description="Midpoint resting adult anchor in bpm")
    rr_scale_divisor: float = Field(14.0, gt=0.0, description="Scale divisor for RR deviation (|y - 16| / 14)")
    baseline_scale_divisor: float = Field(8.0, gt=0.0, description="Scale divisor for baseline deviation")


class CAESPScoreResult(BaseModel):
    """
    Validated outcome of CAESP scoring and safety escalation.
    Records composite score, per-dimension components, dynamic weights, and provenance.
    """
    model_config = ConfigDict(extra="forbid")

    event_id: str
    pipeline_mode: str
    composite_score: Optional[float] = Field(
        None, ge=0.0, le=100.0, description="Normalized composite priority score [0, 100], or None if zero dimensions available"
    )
    priority_tier: CAESPTier
    tier_rank: int = Field(..., ge=0, le=3, description="Rank 3 (MANUAL_REVIEW), 2 (HIGH), 1 (NORMAL), 0 (DEFERRED)")
    dimension_scores: Dict[str, Optional[float]]
    dimension_weights: Dict[str, float]
    effective_weights: Dict[str, float]
    available_dimensions: List[str]
    unavailable_dimensions: List[str]
    escalation_reasons: List[str]
    is_escalated: bool
    baseline_used: Optional[float] = None


class CAESPScorer:
    """
    Stateless, deterministic scoring engine for CAESP.
    Evaluates seven evidence dimensions, performs dynamic weight renormalization,
    and enforces independent safety escalations.
    """

    def __init__(self, config: Optional[CAESPConfig] = None):
        self.config = config or CAESPConfig()
        # Verify base weights sum to 1.00 within floating point precision
        weight_sum = (
            self.config.w_sev + self.config.w_ood + self.config.w_sqi +
            self.config.w_unc + self.config.w_base + self.config.w_mqd +
            self.config.w_comp
        )
        if not math.isclose(weight_sum, 1.0, rel_tol=1e-5):
            raise ValueError(f"CAESP weights must sum to 1.00, got: {weight_sum:.6f}")

    def score_event(
        self,
        event: ESHEEvent,
        baseline_rr: Optional[float] = None
    ) -> CAESPScoreResult:
        """
        Calculates priority score and assigns priority tier for an incoming ESHEEvent.
        The input event is strictly preserved without mutation.
        """
        dimension_scores: Dict[str, Optional[float]] = {}
        available_dims: List[str] = []
        unavailable_dims: List[str] = []
        escalation_reasons: List[str] = []

        raw_weights: Dict[str, float] = {
            "SEVERITY": self.config.w_sev,
            "OOD_STATUS": self.config.w_ood,
            "SIGNAL_QUALITY_URGENCY": self.config.w_sqi,
            "UNCERTAINTY": self.config.w_unc,
            "BASELINE": self.config.w_base,
            "MULTIMODAL_QUALITY_DIVERGENCE": self.config.w_mqd,
            "EVIDENCE_COMPLETENESS": self.config.w_comp,
        }

        # -------------------------------------------------------------
        # 1. Dimension 1: Experimental Respiratory-Rate Deviation (d_sev)
        # -------------------------------------------------------------
        y = event.predicted_rr_bpm
        if y is None or not math.isfinite(y):
            d_sev = None
            unavailable_dims.append("SEVERITY")
            escalation_reasons.append("MISSING_PREDICTED_RESPIRATORY_RATE")
        else:
            d_sev = min(1.0, max(0.10, abs(y - self.config.nominal_rr_anchor) / self.config.rr_scale_divisor))
            available_dims.append("SEVERITY")
        dimension_scores["SEVERITY"] = d_sev

        # -------------------------------------------------------------
        # 2. Dimension 2: Out-of-Distribution Status (d_ood)
        # -------------------------------------------------------------
        is_ood = event.is_out_of_distribution
        d_ood = 1.00 if is_ood else 0.00
        available_dims.append("OOD_STATUS")
        dimension_scores["OOD_STATUS"] = d_ood

        if is_ood:
            escalation_reasons.append("OUT_OF_DISTRIBUTION_MODALITY_CONDITION")

        # Explicit Missing Modality Escalation:
        # CardioRespNet requires both ECG and PPG; missing modality is not validated unimodal inference
        ecg_status = event.modality_status.get("ECG", "MODALITY_MISSING")
        ppg_status = event.modality_status.get("PPG", "MODALITY_MISSING")
        if (
            "ECG" not in event.available_modalities or
            "PPG" not in event.available_modalities or
            ecg_status in ("MODALITY_MISSING", "MODALITY_EXPERIMENTALLY_ZERO_REPLACED") or
            ppg_status in ("MODALITY_MISSING", "MODALITY_EXPERIMENTALLY_ZERO_REPLACED")
        ):
            escalation_reasons.append("MISSING_OR_ZERO_REPLACED_MODALITY")

        # -------------------------------------------------------------
        # 3. Dimension 3: Signal Quality Urgency (d_sqi)
        # -------------------------------------------------------------
        sq = event.signal_quality
        ecg_sqi = sq.ecg_composite_sqi
        ppg_sqi = sq.ppg_composite_sqi

        ecg_valid = ecg_sqi is not None and math.isfinite(ecg_sqi)
        ppg_valid = ppg_sqi is not None and math.isfinite(ppg_sqi)

        # Independent Per-Channel Escalation Check:
        # Averaging SQI values must never conceal a degraded channel from triggering review
        if ecg_valid:
            if ecg_sqi < 0.50 or sq.ecg_quality_tier in ("DEGRADED", "UNUSABLE"):
                escalation_reasons.append("ECG_SIGNAL_QUALITY_DEGRADED")
        elif "ECG" in event.available_modalities:
            escalation_reasons.append("ECG_SIGNAL_QUALITY_DEGRADED")

        if ppg_valid:
            if ppg_sqi < 0.50 or sq.ppg_quality_tier in ("DEGRADED", "UNUSABLE"):
                escalation_reasons.append("PPG_SIGNAL_QUALITY_DEGRADED")
        elif "PPG" in event.available_modalities:
            escalation_reasons.append("PPG_SIGNAL_QUALITY_DEGRADED")

        if not sq.is_usable:
            escalation_reasons.append("SIGNAL_QUALITY_UNUSABLE")

        # Numerical score computation:
        if ecg_valid and ppg_valid:
            q_sqi = 0.5 * ecg_sqi + 0.5 * ppg_sqi
        elif ecg_valid:
            q_sqi = ecg_sqi
        elif ppg_valid:
            q_sqi = ppg_sqi
        else:
            q_sqi = 0.0

        d_sqi = 1.0 - q_sqi
        available_dims.append("SIGNAL_QUALITY_URGENCY")
        dimension_scores["SIGNAL_QUALITY_URGENCY"] = d_sqi

        # -------------------------------------------------------------
        # 4. Dimension 4: Model Uncertainty Adjustment (d_unc)
        # -------------------------------------------------------------
        sigma = event.model_uncertainty_sigma
        if sigma is None or not math.isfinite(sigma) or event.uncertainty_status == "UNAVAILABLE":
            d_unc = None
            unavailable_dims.append("UNCERTAINTY")
        else:
            u_raw = min(1.0, max(0.0, (sigma - 1.0) / 2.0))
            # Mathematical rule: if rate deviation is available and >= 0.50, enforce floor 0.70
            # If rate is unavailable, do NOT evaluate abnormal-rate floor; use u_raw directly
            if d_sev is not None and d_sev >= 0.50:
                d_unc = max(u_raw, 0.70)
            else:
                d_unc = u_raw
            available_dims.append("UNCERTAINTY")
        dimension_scores["UNCERTAINTY"] = d_unc

        # -------------------------------------------------------------
        # 5. Dimension 5: Baseline Trend Deviation (d_base)
        # -------------------------------------------------------------
        if baseline_rr is None or not math.isfinite(baseline_rr) or y is None or not math.isfinite(y):
            d_base = None
            unavailable_dims.append("BASELINE")
        else:
            d_base = min(1.0, abs(y - baseline_rr) / self.config.baseline_scale_divisor)
            available_dims.append("BASELINE")
        dimension_scores["BASELINE"] = d_base

        # -------------------------------------------------------------
        # 6. Dimension 6: Multimodal Quality Divergence (d_mqd)
        # -------------------------------------------------------------
        if ecg_valid and ppg_valid:
            d_mqd = abs(ecg_sqi - ppg_sqi)
            available_dims.append("MULTIMODAL_QUALITY_DIVERGENCE")
        else:
            # Unimodal or missing channels yield maximum quality divergence
            d_mqd = 1.00
            available_dims.append("MULTIMODAL_QUALITY_DIVERGENCE")
        dimension_scores["MULTIMODAL_QUALITY_DIVERGENCE"] = d_mqd

        # -------------------------------------------------------------
        # 7. Dimension 7: Evidence Completeness (d_comp)
        # -------------------------------------------------------------
        i_expl = 1.0 if (event.explanation and len(event.explanation.strip()) > 0) else 0.0
        i_xai = 1.0 if event.xai_evidence is not None else 0.0
        i_sqi = 1.0 if (ecg_valid or ppg_valid) else 0.0
        i_ref = 1.0 if event.original_signal_reference is not None else 0.0

        c_ev = 0.35 * i_expl + 0.25 * i_xai + 0.20 * i_sqi + 0.20 * i_ref
        d_comp = 1.0 - c_ev
        available_dims.append("EVIDENCE_COMPLETENESS")
        dimension_scores["EVIDENCE_COMPLETENESS"] = d_comp

        # -------------------------------------------------------------
        # 8. Dynamic Weight Renormalization & Composite Score
        # -------------------------------------------------------------
        effective_weights: Dict[str, float] = {}
        avail_weight_sum = sum(raw_weights[dim] for dim in available_dims)

        if len(available_dims) == 0 or avail_weight_sum <= 0.0:
            # Zero available dimensions -> explicitly unavailable score, force MANUAL_REVIEW
            composite_score = None
            escalation_reasons.append("ZERO_AVAILABLE_SCORING_DIMENSIONS")
        else:
            for dim in available_dims:
                effective_weights[dim] = raw_weights[dim] / avail_weight_sum

            raw_composite = sum(effective_weights[dim] * dimension_scores[dim] for dim in available_dims)
            composite_score = round(min(100.0, max(0.0, raw_composite * 100.0)), 2)

        # -------------------------------------------------------------
        # 9. Safety Overrides and Priority Tier Assignment
        # -------------------------------------------------------------
        # Existing ESHE requires_review flag triggers immediate escalation
        if event.requires_review:
            escalation_reasons.append("ESHE_REQUIRES_REVIEW_FLAG")

        # Deduplicate escalation reasons while preserving order
        unique_escalations = list(dict.fromkeys(escalation_reasons))
        is_escalated = len(unique_escalations) > 0

        if is_escalated:
            priority_tier = CAESPTier.MANUAL_REVIEW_REQUIRED
            tier_rank = TIER_RANKS[CAESPTier.MANUAL_REVIEW_REQUIRED]
        elif composite_score is not None and composite_score >= self.config.high_priority_threshold:
            priority_tier = CAESPTier.HIGH_PRIORITY
            tier_rank = TIER_RANKS[CAESPTier.HIGH_PRIORITY]
        elif composite_score is not None and composite_score >= self.config.normal_priority_threshold:
            priority_tier = CAESPTier.NORMAL_PRIORITY
            tier_rank = TIER_RANKS[CAESPTier.NORMAL_PRIORITY]
        else:
            priority_tier = CAESPTier.DEFERRED
            tier_rank = TIER_RANKS[CAESPTier.DEFERRED]

        return CAESPScoreResult(
            event_id=event.event_id,
            pipeline_mode=event.pipeline_mode,
            composite_score=composite_score,
            priority_tier=priority_tier,
            tier_rank=tier_rank,
            dimension_scores=dimension_scores,
            dimension_weights=raw_weights,
            effective_weights=effective_weights,
            available_dimensions=available_dims,
            unavailable_dimensions=unavailable_dims,
            escalation_reasons=unique_escalations,
            is_escalated=is_escalated,
            baseline_used=baseline_rr
        )
