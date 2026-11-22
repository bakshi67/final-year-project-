"""
Clinical Narrative and Vitals Card Components.
Presents predicted respiratory rate, uncalibrated aleatoric uncertainty, separate non-concealing
ECG/PPG signal quality panels, and deterministic clinical NLP explanations.
"""

from typing import Optional, Dict, Any, List
import streamlit as st

from src.clinical_nlp.explanation_schema import StructuredClinicalExplanation
from src.dashboard.styles.clinical_theme import get_tier_badge_html


def render_vital_signs_card(
    predicted_rr_bpm: float,
    sigma: float,
    uncertainty_tier: str
) -> None:
    """
    Renders primary physiological estimation and estimated aleatoric uncertainty.
    Conforms strictly to scientific labeling rules:
    - Labels output as 'Predicted Respiratory Rate' and 'Estimated Aleatoric Uncertainty (sigma)'.
    - Explicitly disclaims that sigma is uncalibrated variance, NOT a clinical confidence interval.
    - Explicitly disclaims that normal predicted RR does not establish patient clinical stability.
    """
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">Primary Respiratory Rate Estimation & Uncertainty</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1.15, 1.0])
    with col1:
        st.markdown(
            f'<div class="vital-metric-value">{predicted_rr_bpm:.1f}<span class="vital-metric-unit">BPM</span></div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="vital-metric-subtext">Resting eupneic baseline: 12.0 – 20.0 bpm (Model anchor: 16.0 bpm)</div>',
            unsafe_allow_html=True
        )
        st.caption(
            "Notice: A predicted respiratory rate within normal limits does not establish patient clinical stability.",
            help="CardioRespNet estimates instantaneous respiration rate and does not perform comprehensive clinical patient triage."
        )

    with col2:
        badge_html = get_tier_badge_html(uncertainty_tier)
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Estimated Aleatoric Uncertainty (&sigma;)
                </div>
                <div class="clinical-metric-val">
                    {sigma:.2f} <span style="font-size: 0.95rem; font-weight: 600;">bpm</span> {badge_html}
                </div>
                <div class="clinical-metric-sub">
                    Uncalibrated observation noise from Gaussian NLL head. <strong>Not a clinical confidence interval.</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)


def render_sqi_panels(
    ecg_composite_sqi: float,
    ecg_quality_tier: str,
    ppg_composite_sqi: float,
    ppg_quality_tier: str,
    is_usable: bool
) -> None:
    """
    Renders separate, independent, non-concealing ECG and PPG signal quality indicators.
    Eliminates aggregate radar charts so degraded or missing channels remain prominently visible.
    """
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">Independent Sensor Signal Quality (SQI)</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        ecg_badge = get_tier_badge_html(ecg_quality_tier)
        status_label = "MODALITY_MISSING" if ecg_quality_tier == "UNAVAILABLE" else "ACTIVE"
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Lead II ECG Quality (SQI)
                </div>
                <div class="clinical-metric-val">
                    {ecg_composite_sqi:.2f} {ecg_badge}
                </div>
                <div class="clinical-metric-sub">
                    Channel: Lead II | Sensor: {status_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        ppg_badge = get_tier_badge_html(ppg_quality_tier)
        status_label = "MODALITY_MISSING" if ppg_quality_tier == "UNAVAILABLE" else "ACTIVE"
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    PLETH PPG Quality (SQI)
                </div>
                <div class="clinical-metric-val">
                    {ppg_composite_sqi:.2f} {ppg_badge}
                </div>
                <div class="clinical-metric-sub">
                    Channel: Plethysmogram | Sensor: {status_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if not is_usable or ecg_quality_tier in ("DEGRADED", "UNUSABLE") or ppg_quality_tier in ("DEGRADED", "UNUSABLE"):
        st.warning(
            "Signal quality alert: One or more sensor channels are degraded or unusable. "
            "Predictions under compromised signal quality trigger mandatory manual review."
        )

    st.caption(
        "Scientific notice: Channels are evaluated independently to prevent mask-out of degraded signals. "
        "An optimal SQI reflects morphological signal-to-noise ratio and does not prove clinical reliability."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_clinical_nlp_card(explanation: StructuredClinicalExplanation) -> None:
    """Renders deterministic clinical NLP narrative and auditable evidence references."""
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">Clinical NLP Narrative (LIVE_INFERENCE Mode)</div>', unsafe_allow_html=True)

    # Narrative Body with clean comfortable typography
    st.markdown(
        f'<div class="clinical-narrative-box">{explanation.explanation_text}</div>',
        unsafe_allow_html=True
    )

    # Review Reasons / Flags
    if explanation.requires_review:
        reasons_str = ", ".join(explanation.review_reasons)
        st.error(f"Manual Clinical Review Required: {reasons_str}")

    # Evidence References Accordion
    with st.expander("Inspect Auditable Evidence References & Documented Limitations", expanded=False):
        st.markdown("<strong>Grounding Evidence References:</strong>", unsafe_allow_html=True)
        for ref in explanation.evidence_references:
            st.markdown(f"- <code>{ref}</code>", unsafe_allow_html=True)

        st.markdown("<strong style='margin-top: 0.65rem; display: block;'>Documented Limitations & Scope:</strong>", unsafe_allow_html=True)
        for lim in explanation.limitations:
            st.markdown(f"- <span>{lim}</span>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
