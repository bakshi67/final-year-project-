"""
CAESP Prioritization Component.
Renders priority tier badges, composite score gauge, 7-dimension scoring breakdown,
dynamic weight renormalization, and escalation provenance.
"""

from typing import Dict, Any, List, Optional
import streamlit as st
import pandas as pd

from src.semantic_communication.caesp_scorer import CAESPScoreResult, CAESPTier
from src.dashboard.styles.clinical_theme import get_tier_badge_html


def render_caesp_priority_panel(score_result: CAESPScoreResult) -> None:
    """Renders CAESP priority tier, composite score, and 7-dimension breakdown."""
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">CAESP Transmission Prioritization & Queue Rank</div>', unsafe_allow_html=True)

    tier_name = score_result.priority_tier.value
    tier_badge = get_tier_badge_html(tier_name)
    score_display = f"{score_result.composite_score:.1f} / 100" if score_result.composite_score is not None else "N/A"

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="clinical-metric-lbl" style="margin-bottom: 0.25rem;">
                Queue Priority Tier: {tier_badge} <span style="font-size: 0.75rem; font-weight: 600;">(Rank: {score_result.tier_rank})</span>
            </div>
            <div class="clinical-metric-val">
                Composite Score: {score_display}
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        if score_result.is_escalated:
            reasons_str = ", ".join(score_result.escalation_reasons)
            st.markdown(
                f"""
                <div class="badge-alert-box">
                    <div class="badge-alert-title">
                        Safety Escalation Active
                    </div>
                    <div style="font-size: 0.775rem; margin-top: 0.2rem; font-weight: 600;">
                        {reasons_str}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div class="badge-nominal-box">
                    <div class="badge-nominal-title">
                        Nominal Prioritization
                    </div>
                    <div style="font-size: 0.775rem; margin-top: 0.2rem; font-weight: 600;">
                        No safety review or sensor failure escalation triggered.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 7-Dimension Breakdown Table Accordion
    with st.expander("Inspect 7-Dimension CAESP Priority Scoring Breakdown", expanded=False):
        dim_data = []
        for dim, score in score_result.dimension_scores.items():
            raw_w = score_result.dimension_weights.get(dim, 0.0)
            eff_w = score_result.effective_weights.get(dim, 0.0)
            status = "AVAILABLE" if dim in score_result.available_dimensions else "UNAVAILABLE"
            score_str = f"{score:.3f}" if score is not None else "N/A (Excluded)"
            dim_data.append({
                "Dimension": dim.replace("_", " ").title(),
                "Raw Score (0–1)": score_str,
                "Base Weight": f"{raw_w:.2f}",
                "Effective Weight": f"{eff_w:.2f}",
                "Status": status
            })
        df_dims = pd.DataFrame(dim_data)
        st.dataframe(df_dims, use_container_width=True, hide_index=True)

        if len(score_result.unavailable_dimensions) > 0:
            st.caption(
                "Dynamic Weight Renormalization Notice: One or more telemetry dimensions were missing or unavailable. "
                "Effective weights were dynamically renormalized over available dimensions so sum(w_eff) = 1.0."
            )

    st.markdown("</div>", unsafe_allow_html=True)
