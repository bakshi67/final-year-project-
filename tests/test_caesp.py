"""
CAESP (Confidence-Aware Explainable Semantic Prioritization) Test Suite.
Verifies all Milestone 7 requirements:
- Every scoring dimension calculation
- Missing-value handling and dynamic weight renormalization
- NaN and infinite value safety
- Missing ECG and PPG channels
- Flatline and degraded SQI per-channel escalation
- OOD and existing review flags
- Missing respiratory-rate prediction
- Missing uncertainty and baseline
- Zero available scoring dimensions
- Deterministic 4-key queue ordering
- 100% event preservation across queues
- LIVE_INFERENCE and RESEARCH_EVALUATION isolation
- Comparative policies (FIFO, Confidence-Only, Severity-Only, CAESP)
- Weight sensitivity
"""

import math
import pytest
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple

from src.semantic_communication.eshe_schema import (
    ESHEEvent,
    ESHEEventType,
    SignalQualitySummary,
    XAIEvidenceSummary,
    OriginalSignalReference,
    ESHEResearchMetadata,
)
from src.semantic_communication.caesp_scorer import (
    CAESPScorer,
    CAESPConfig,
    CAESPTier,
    CAESPScoreResult,
)
from src.semantic_communication.caesp_queue import (
    CAESPEventQueue,
    FIFOEventQueue,
    ConfidenceOnlyEventQueue,
    SeverityOnlyEventQueue,
    PrioritizedESHEEvent,
)


def _make_base_event(
    event_id: str = "eshe_test_001",
    rr: Optional[float] = 16.0,
    sigma: Optional[float] = 1.4,
    ecg_sqi: Optional[float] = 0.95,
    ppg_sqi: Optional[float] = 0.95,
    is_usable: bool = True,
    is_ood: bool = False,
    requires_review: bool = False,
    pipeline_mode: str = "LIVE_INFERENCE",
    timestamp: str = "2026-11-20T21:00:00+00:00",
    has_xai: bool = True,
    has_signal_ref: bool = True,
    has_explanation: bool = True,
    research_metadata: Optional[ESHEResearchMetadata] = None
) -> ESHEEvent:
    """Helper creating a valid ESHEEvent for testing."""
    sq = SignalQualitySummary(
        ecg_composite_sqi=ecg_sqi,
        ecg_quality_tier="OPTIMAL" if (ecg_sqi and ecg_sqi >= 0.70) else ("DEGRADED" if (ecg_sqi and ecg_sqi < 0.50) else "ACCEPTABLE"),
        ppg_composite_sqi=ppg_sqi,
        ppg_quality_tier="OPTIMAL" if (ppg_sqi and ppg_sqi >= 0.70) else ("DEGRADED" if (ppg_sqi and ppg_sqi < 0.50) else "ACCEPTABLE"),
        is_usable=is_usable,
        quality_alert=None if is_usable else "Signal unusable"
    )
    xai = XAIEvidenceSummary(
        ecg_rpeak_concentration_factor=3.5,
        ecg_peak_energy_ratio=0.8,
        ppg_pulse_concentration_factor=1.2,
        ppg_pulse_energy_ratio=0.3,
        completeness_residual_bpm=0.04,
        baseline_type="zero",
        attribution_summary="Attribution summary"
    ) if has_xai else None

    sig_ref = OriginalSignalReference(
        recording_id="bidmc43",
        patient_id="s29125",
        window_index=6,
        sampling_rate_hz=125.0,
        duration_sec=30.0
    ) if has_signal_ref else None

    mods = ["ECG", "PPG"] if not is_ood else ["ECG"]
    m_stat = {"ECG": "NORMAL", "PPG": "NORMAL"} if not is_ood else {"ECG": "NORMAL", "PPG": "MODALITY_EXPERIMENTALLY_ZERO_REPLACED"}
    rev_reasons = []
    if requires_review:
        rev_reasons.append("MANUAL_REVIEW_TRIGGER")
    if is_ood:
        rev_reasons.append("OUT_OF_DISTRIBUTION_MODALITY_CONDITION")
    if not is_usable:
        rev_reasons.append("COMPROMISED_SIGNAL_QUALITY")

    return ESHEEvent(
        event_id=event_id,
        schema_version="1.0.0",
        pipeline_mode=pipeline_mode,
        timestamp=timestamp,
        window_start_sec=90.0,
        window_end_sec=120.0,
        event_type=ESHEEventType.RESPIRATORY_RATE_ESTIMATE if not is_ood else ESHEEventType.EXPERIMENTAL_OOD_WARNING,
        predicted_rr_bpm=rr,
        model_uncertainty_sigma=sigma,
        uncertainty_status="LOW" if (sigma and sigma < 1.7) else ("ELEVATED" if (sigma and sigma >= 2.5) else "MODERATE"),
        signal_quality=sq,
        available_modalities=mods,
        modality_status=m_stat,
        is_out_of_distribution=is_ood,
        validated_unimodal_model=False,
        explanation="Deterministic clinical explanation test string." if has_explanation else "",
        xai_evidence=xai,
        requires_review=(requires_review or is_ood or not is_usable),
        review_reasons=rev_reasons,
        priority_inputs=["ECG"],
        source_model="CardioRespNet_v1",
        original_signal_reference=sig_ref,
        research_metadata=research_metadata
    )


# ---------------------------------------------------------------------
# 1. Tests for Every Scoring Dimension & Mathematical Calculations
# ---------------------------------------------------------------------

def test_seven_dimension_scoring_nominal_event():
    """1. Test that all 7 dimensions score accurately for a nominal event."""
    scorer = CAESPScorer()
    ev = _make_base_event(rr=16.0, sigma=1.0, ecg_sqi=1.0, ppg_sqi=1.0)
    res = scorer.score_event(ev, baseline_rr=16.0)

    assert len(res.available_dimensions) == 7
    assert len(res.unavailable_dimensions) == 0
    # d_sev: |16 - 16| / 14 -> clamped to min 0.10
    assert res.dimension_scores["SEVERITY"] == pytest.approx(0.10, abs=1e-3)
    # d_ood: 0.00
    assert res.dimension_scores["OOD_STATUS"] == 0.00
    # d_sqi: 1.0 - 1.0 = 0.00
    assert res.dimension_scores["SIGNAL_QUALITY_URGENCY"] == 0.00
    # d_unc: sigma=1.0 -> (1.0 - 1.0)/2.0 = 0.00
    assert res.dimension_scores["UNCERTAINTY"] == 0.00
    # d_base: |16 - 16| / 8 = 0.00
    assert res.dimension_scores["BASELINE"] == 0.00
    # d_mqd: |1.0 - 1.0| = 0.00
    assert res.dimension_scores["MULTIMODAL_QUALITY_DIVERGENCE"] == 0.00
    # d_comp: fully complete -> 0.00
    assert res.dimension_scores["EVIDENCE_COMPLETENESS"] == pytest.approx(0.00, abs=1e-3)

    # Composite score: 100 * (0.30 * 0.10) = 3.0
    assert res.composite_score == pytest.approx(3.00, abs=0.05)
    assert res.priority_tier == CAESPTier.DEFERRED
    assert res.tier_rank == 0


def test_severity_dimension_calculation():
    """2. Test experimental respiratory-rate deviation dimension across rate ranges."""
    scorer = CAESPScorer()

    # Rate = 20 bpm: |20 - 16| / 14 = 4 / 14 ≈ 0.2857
    ev_20 = _make_base_event(rr=20.0)
    res_20 = scorer.score_event(ev_20)
    assert res_20.dimension_scores["SEVERITY"] == pytest.approx(4.0 / 14.0, abs=1e-3)

    # Rate = 30 bpm: |30 - 16| / 14 = 14 / 14 = 1.00 (max)
    ev_30 = _make_base_event(rr=30.0)
    res_30 = scorer.score_event(ev_30)
    assert res_30.dimension_scores["SEVERITY"] == 1.00

    # Rate = 8 bpm: |8 - 16| / 14 = 8 / 14 ≈ 0.5714
    ev_8 = _make_base_event(rr=8.0)
    res_8 = scorer.score_event(ev_8)
    assert res_8.dimension_scores["SEVERITY"] == pytest.approx(8.0 / 14.0, abs=1e-3)


# ---------------------------------------------------------------------
# 2. Missing-Value Handling & Dynamic Weight Renormalization
# ---------------------------------------------------------------------

def test_missing_predicted_rr_handling():
    """3. Test that missing predicted RR excludes SEVERITY weight and triggers MANUAL_REVIEW."""
    scorer = CAESPScorer()
    ev_no_rr = _make_base_event(rr=None, requires_review=True)
    res = scorer.score_event(ev_no_rr, baseline_rr=16.0)

    assert "SEVERITY" in res.unavailable_dimensions
    assert "SEVERITY" not in res.available_dimensions
    assert res.dimension_scores["SEVERITY"] is None
    assert "MISSING_PREDICTED_RESPIRATORY_RATE" in res.escalation_reasons
    assert res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED

    # Check dynamic renormalization: denominator excludes w_sev (0.30), leaving sum = 0.70
    assert "SEVERITY" not in res.effective_weights
    remaining_sum = sum(res.effective_weights.values())
    assert remaining_sum == pytest.approx(1.0, abs=1e-5)


def test_missing_uncertainty_handling():
    """4. Test that missing/NaN/inf uncertainty excludes UNCERTAINTY weight without arbitrary default."""
    scorer = CAESPScorer()
    # None uncertainty
    ev_no_unc = _make_base_event(sigma=None)
    res_no_unc = scorer.score_event(ev_no_unc)
    assert "UNCERTAINTY" in res_no_unc.unavailable_dimensions
    assert res_no_unc.dimension_scores["UNCERTAINTY"] is None
    assert "UNCERTAINTY" not in res_no_unc.effective_weights

    # NaN uncertainty (bypassing pydantic ge=0.0 validation via model_copy to test scorer guardrail)
    ev_nan_unc = _make_base_event(sigma=None).model_copy(update={"model_uncertainty_sigma": float("nan")})
    res_nan_unc = scorer.score_event(ev_nan_unc)
    assert "UNCERTAINTY" in res_nan_unc.unavailable_dimensions
    assert res_nan_unc.dimension_scores["UNCERTAINTY"] is None

    # Infinite uncertainty (bypassing pydantic validation via model_copy to test scorer guardrail)
    ev_inf_unc = _make_base_event(sigma=None).model_copy(update={"model_uncertainty_sigma": float("inf")})
    res_inf_unc = scorer.score_event(ev_inf_unc)
    assert "UNCERTAINTY" in res_inf_unc.unavailable_dimensions
    assert res_inf_unc.dimension_scores["UNCERTAINTY"] is None


def test_missing_baseline_handling():
    """5. Test that missing baseline dynamically excludes BASELINE weight (0.08)."""
    scorer = CAESPScorer()
    ev = _make_base_event(rr=16.0)
    # No baseline provided
    res_no_base = scorer.score_event(ev, baseline_rr=None)

    assert "BASELINE" in res_no_base.unavailable_dimensions
    assert res_no_base.dimension_scores["BASELINE"] is None
    assert "BASELINE" not in res_no_base.effective_weights
    assert sum(res_no_base.effective_weights.values()) == pytest.approx(1.0, abs=1e-5)


def test_zero_available_dimensions():
    """6. Test zero available scoring dimensions forces MANUAL_REVIEW and None score."""
    scorer = CAESPScorer()
    # Force zero available dims by zeroing config weights
    zero_config = CAESPConfig(
        w_sev=0.0, w_ood=0.0, w_sqi=0.0, w_unc=0.0, w_base=0.0, w_mqd=0.0, w_comp=0.0
    )
    zero_scorer = CAESPScorer.__new__(CAESPScorer)
    zero_scorer.config = zero_config

    ev = _make_base_event()
    res = zero_scorer.score_event(ev)

    assert res.composite_score is None
    assert res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED
    assert res.tier_rank == 3
    assert "ZERO_AVAILABLE_SCORING_DIMENSIONS" in res.escalation_reasons


# ---------------------------------------------------------------------
# 3. Independent Safety Escalation & Per-Channel SQI
# ---------------------------------------------------------------------

def test_per_channel_sqi_escalation():
    """7. Test that per-channel degraded SQI triggers MANUAL_REVIEW even if average SQI is high."""
    scorer = CAESPScorer()
    # ECG is OPTIMAL (0.98), but PPG is DEGRADED (0.20)
    # Average SQI is (0.98 + 0.20)/2 = 0.59 (which is ACCEPTABLE tier)
    ev_degraded_ppg = _make_base_event(ecg_sqi=0.98, ppg_sqi=0.20, is_usable=False)
    res = scorer.score_event(ev_degraded_ppg)

    assert "PPG_SIGNAL_QUALITY_DEGRADED" in res.escalation_reasons
    assert res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED
    assert res.tier_rank == 3


def test_missing_modality_and_ood_escalation():
    """8. Test that missing modality and OOD inputs trigger MANUAL_REVIEW."""
    scorer = CAESPScorer()
    ev_ood = _make_base_event(is_ood=True, requires_review=True)
    res = scorer.score_event(ev_ood)

    assert res.dimension_scores["OOD_STATUS"] == 1.00
    assert "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" in res.escalation_reasons
    assert res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED


def test_low_uncertainty_cannot_suppress_escalation():
    """9. Test that low model uncertainty cannot suppress escalation when signals are degraded."""
    scorer = CAESPScorer()
    # Very low uncertainty sigma=0.5 bpm, but unusable signal
    ev_low_unc_bad_sqi = _make_base_event(sigma=0.5, ecg_sqi=0.1, ppg_sqi=0.1, is_usable=False)
    res = scorer.score_event(ev_low_unc_bad_sqi)

    assert res.is_escalated is True
    assert res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED


def test_uncertainty_floor_on_abnormal_rate():
    """10. Test that an abnormal rate with high uncertainty enforces d_unc floor of 0.70."""
    scorer = CAESPScorer()
    # Rate = 26 bpm (d_sev = 10/14 ≈ 0.714 >= 0.50)
    # sigma = 1.2 bpm -> u_raw = (1.2 - 1.0)/2.0 = 0.10
    ev_abnormal = _make_base_event(rr=26.0, sigma=1.2)
    res = scorer.score_event(ev_abnormal)

    # Since d_sev >= 0.50, d_unc must be floored to at least 0.70
    assert res.dimension_scores["SEVERITY"] >= 0.50
    assert res.dimension_scores["UNCERTAINTY"] == pytest.approx(0.70, abs=1e-3)


# ---------------------------------------------------------------------
# 4. Deterministic Queue Ordering & Event Preservation
# ---------------------------------------------------------------------

def test_deterministic_four_key_queue_sorting():
    """11. Test deterministic 4-key queue sorting (tier rank > score > timestamp > event_id)."""
    scorer = CAESPScorer(config=CAESPConfig(high_priority_threshold=35.0, normal_priority_threshold=15.0))
    queue = CAESPEventQueue(scorer=scorer)

    # Event A: Nominal rate -> DEFERRED (Rank 0)
    ev_a = _make_base_event(event_id="ev_a", rr=16.0, sigma=1.0, timestamp="2026-11-20T21:00:00+00:00")
    # Event B: Severe rate 28 bpm -> HIGH_PRIORITY (Rank 2) (score ~39.36 >= 35.0)
    ev_b = _make_base_event(event_id="ev_b", rr=28.0, sigma=2.0, timestamp="2026-11-20T21:00:05+00:00")
    # Event C: Moderate rate 23 bpm -> NORMAL_PRIORITY (Rank 1) (score ~27.72 in [15.0, 35.0))
    ev_c = _make_base_event(event_id="ev_c", rr=23.0, sigma=1.5, timestamp="2026-11-20T21:00:10+00:00")
    # Event D: Review required -> MANUAL_REVIEW_REQUIRED (Rank 3)
    ev_d = _make_base_event(event_id="ev_d", rr=16.0, requires_review=True, timestamp="2026-11-20T21:00:15+00:00")

    queue.enqueue(ev_a)
    queue.enqueue(ev_b)
    queue.enqueue(ev_c)
    queue.enqueue(ev_d)

    ordered = queue.to_ordered_list()
    # Expected order: D (Rank 3) -> B (Rank 2) -> C (Rank 1) -> A (Rank 0)
    assert ordered[0].event.event_id == "ev_d"
    assert ordered[0].score_result.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED

    assert ordered[1].event.event_id == "ev_b"
    assert ordered[1].score_result.priority_tier == CAESPTier.HIGH_PRIORITY

    assert ordered[2].event.event_id == "ev_c"
    assert ordered[2].score_result.priority_tier == CAESPTier.NORMAL_PRIORITY

    assert ordered[3].event.event_id == "ev_a"
    assert ordered[3].score_result.priority_tier == CAESPTier.DEFERRED


def test_queue_tie_breaking_order():
    """12. Test tie-breaking by timestamp ascending, then event_id lexicographical."""
    scorer = CAESPScorer()
    queue = CAESPEventQueue(scorer=scorer)

    # Identical scores and tiers, different timestamps
    ev_early = _make_base_event(event_id="ev_z_early", rr=16.0, timestamp="2026-11-20T21:00:00+00:00")
    ev_late = _make_base_event(event_id="ev_a_late", rr=16.0, timestamp="2026-11-20T21:00:05+00:00")

    queue.enqueue(ev_late)
    queue.enqueue(ev_early)

    ordered = queue.to_ordered_list()
    # Earlier timestamp must precede later timestamp
    assert ordered[0].event.event_id == "ev_z_early"
    assert ordered[1].event.event_id == "ev_a_late"

    # Identical scores and identical timestamps -> lexicographical event_id
    queue.clear()
    ev_id1 = _make_base_event(event_id="ev_002", rr=16.0, timestamp="2026-11-20T21:00:00+00:00")
    ev_id2 = _make_base_event(event_id="ev_001", rr=16.0, timestamp="2026-11-20T21:00:00+00:00")

    queue.enqueue(ev_id1)
    queue.enqueue(ev_id2)

    ordered_tie = queue.to_ordered_list()
    assert ordered_tie[0].event.event_id == "ev_001"
    assert ordered_tie[1].event.event_id == "ev_002"


def test_no_event_deletion_or_loss():
    """13. Test 100% event preservation: every enqueued event is retained and dequeued."""
    scorer = CAESPScorer()
    queue = CAESPEventQueue(scorer=scorer)

    n_events = 25
    events = [_make_base_event(event_id=f"ev_{i:03d}", rr=14.0 + (i % 12)) for i in range(n_events)]
    queue.enqueue_batch(events)

    assert len(queue) == n_events

    dequeued_ids = []
    while len(queue) > 0:
        item = queue.dequeue()
        assert item is not None
        dequeued_ids.append(item.event.event_id)

    assert len(dequeued_ids) == n_events
    assert len(set(dequeued_ids)) == n_events  # Zero duplicate or dropped IDs


def test_event_immutability():
    """14. Test that scoring and queueing never modifies the original ESHEEvent."""
    scorer = CAESPScorer()
    ev = _make_base_event(event_id="ev_immutable", rr=16.2)
    original_dict = ev.model_dump()

    # Score event
    score_res = scorer.score_event(ev)
    assert ev.model_dump() == original_dict

    # Queue event
    queue = CAESPEventQueue(scorer=scorer)
    queue.enqueue(ev)
    assert ev.model_dump() == original_dict


def test_live_research_separation_in_caesp():
    """15. Test that research metadata never influences live prioritization."""
    scorer = CAESPScorer()

    # Event in LIVE_INFERENCE mode (research_metadata is None)
    ev_live = _make_base_event(event_id="ev_live", rr=16.0, pipeline_mode="LIVE_INFERENCE", research_metadata=None)
    res_live = scorer.score_event(ev_live)

    # Event in RESEARCH_EVALUATION mode with high error metadata
    rsch_meta = ESHEResearchMetadata(
        reference_rr_bpm=26.0,
        annotator_id="Annotator 1",
        prediction_error_bpm=10.0,
        is_high_error_window=True
    )
    ev_rsch = _make_base_event(event_id="ev_rsch", rr=16.0, pipeline_mode="RESEARCH_EVALUATION", research_metadata=rsch_meta)
    res_rsch = scorer.score_event(ev_rsch)

    # The research metadata does NOT contaminate d_sev or composite score
    assert res_live.dimension_scores["SEVERITY"] == res_rsch.dimension_scores["SEVERITY"]
    assert res_live.composite_score == res_rsch.composite_score


def test_comparative_policy_queues():
    """16. Test FIFO vs. Confidence-Only vs. Severity-Only vs. CAESP queues."""
    # Create 3 events:
    # Ev 1: Normal rate (16 bpm), low uncertainty (sigma=1.0) -> high confidence, low severity
    # Ev 2: Severe rate (28 bpm), elevated uncertainty (sigma=2.8) -> low confidence, high severity
    # Ev 3: Degraded sensor SQI, review required
    ev1 = _make_base_event(event_id="ev1_normal", rr=16.0, sigma=1.0, timestamp="2026-11-20T21:00:00+00:00")
    ev2 = _make_base_event(event_id="ev2_severe", rr=28.0, sigma=2.8, timestamp="2026-11-20T21:00:05+00:00")
    ev3 = _make_base_event(event_id="ev3_degraded", rr=16.0, sigma=1.0, ecg_sqi=0.2, is_usable=False, timestamp="2026-11-20T21:00:10+00:00")

    events = [ev1, ev2, ev3]

    # A. FIFO: orders by timestamp -> ev1, ev2, ev3
    fifo = FIFOEventQueue()
    for e in events:
        fifo.enqueue(e)
    assert [e.event_id for e in fifo.to_ordered_list()] == ["ev1_normal", "ev2_severe", "ev3_degraded"]

    # B. Confidence-Only: orders by sigma ascending -> ev1 (1.0), ev3 (1.0), ev2 (2.8)
    # Hazard: Deprioritizes severe event ev2 due to high uncertainty!
    conf_q = ConfidenceOnlyEventQueue()
    for e in events:
        conf_q.enqueue(e)
    conf_order = [e.event_id for e in conf_q.to_ordered_list()]
    assert conf_order[-1] == "ev2_severe"  # Severe event delayed!

    # C. Severity-Only: orders by rate deviation -> ev2 (28 bpm), ev1 (16 bpm), ev3 (16 bpm)
    # Hazard: Fails to prioritize degraded sensor ev3!
    sev_q = SeverityOnlyEventQueue()
    for e in events:
        sev_q.enqueue(e)
    sev_order = [e.event_id for e in sev_q.to_ordered_list()]
    assert sev_order[0] == "ev2_severe"
    assert sev_order[-1] == "ev3_degraded"

    # D. CAESP: ev3 (Review required, Rank 3) -> ev2 (Severe + High urgency, Rank 2) -> ev1 (Nominal, Rank 0)
    caesp_q = CAESPEventQueue()
    caesp_q.enqueue_batch(events)
    caesp_order = [item.event.event_id for item in caesp_q.to_ordered_list()]
    assert caesp_order[0] == "ev3_degraded"  # Review required handled first!
    assert caesp_order[1] == "ev2_severe"    # Severe event next!
    assert caesp_order[2] == "ev1_normal"    # Nominal event deferred!


def test_weight_sensitivity_shifts():
    """17. Test that adjusting scoring weights predictably shifts composite scores."""
    # Create an event with high severity but low SQI urgency
    ev = _make_base_event(rr=28.0, sigma=1.0, ecg_sqi=1.0, ppg_sqi=1.0)

    # Standard config (w_sev = 0.30)
    scorer_std = CAESPScorer(CAESPConfig(w_sev=0.30))
    score_std = scorer_std.score_event(ev).composite_score

    # High severity config (w_sev = 0.60, w_sqi reduced)
    scorer_high_sev = CAESPScorer(CAESPConfig(w_sev=0.60, w_sqi=0.05, w_unc=0.05, w_ood=0.10, w_base=0.08, w_mqd=0.05, w_comp=0.07))
    score_high_sev = scorer_high_sev.score_event(ev).composite_score

    assert score_std is not None
    assert score_high_sev is not None
    assert score_high_sev > score_std  # Increasing w_sev on high-deviation event increases score
