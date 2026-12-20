"""
Clinician Research Dashboard Entrypoint.
Orchestrates the interactive clinical research interface for CardioRespNet, ESHE, CAESP,
and reliable MQTT telemetry transport.
Features high-contrast deep black headings, fully aligned control panels in a single line,
switchable Light Mode / Dark Mode, and deeply legible waveform axes.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib
import src.dashboard.styles.clinical_theme as clinical_theme_mod
importlib.reload(clinical_theme_mod)
from src.dashboard.styles.clinical_theme import get_clinical_css, get_tier_badge_html

from src.dashboard.state.session_state import init_session_state, add_confirmed_result

import src.dashboard.components.waveform_plots as waveform_plots_mod
importlib.reload(waveform_plots_mod)
from src.dashboard.components.waveform_plots import render_waveform_viewer

import src.dashboard.components.clinical_card as clinical_card_mod
importlib.reload(clinical_card_mod)
from src.dashboard.components.clinical_card import (
    render_vital_signs_card,
    render_sqi_panels,
    render_clinical_nlp_card,
)

import src.dashboard.components.priority_badge as priority_badge_mod
importlib.reload(priority_badge_mod)
from src.dashboard.components.priority_badge import render_caesp_priority_panel

import src.dashboard.components.telemetry_panel as telemetry_panel_mod
importlib.reload(telemetry_panel_mod)
from src.dashboard.components.telemetry_panel import render_telemetry_audit_panel
from src.integration.pipeline_adapter import get_authorized_recordings
import src.transport.mqtt_config as mqtt_config_mod
importlib.reload(mqtt_config_mod)
from src.transport.mqtt_config import AckStatus


def is_ack_confirmed(ack) -> bool:
    """Safely checks if an ApplicationAck indicates successful validation."""
    if not ack or not getattr(ack, "status", None):
        return False
    status_val = ack.status.value if hasattr(ack.status, "value") else str(ack.status)
    return status_val in ("RECEIVED_AND_VALIDATED", "SUCCESS")


# 1. Page Configuration
st.set_page_config(
    page_title="CardioRespNet Clinical Research Telemetry Monitor",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Initialize Theme State
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "☀️ Light"

is_dark = (st.session_state.theme_mode == "🌙 Dark")

# 3. Inject Editorial Clinical Design Tokens (Dynamic Light / Dark Theme)
st.markdown(get_clinical_css(is_dark=is_dark), unsafe_allow_html=True)

# 4. Clinical Header Banner
st.markdown(
    """
    <div class="clinical-header">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <div>
                <h1>CardioRespNet Clinical Research Telemetry Monitor</h1>
                <p>Explainable Physiological Monitoring & Semantic Telemetry (ESHE Schema & CAESP Prioritization Prototype)</p>
            </div>
            <div style="display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap;">
                <span class="badge-optimal" title="CardioRespNet operating strictly in live inference mode without retrospective annotations">MODE: LIVE_INFERENCE</span>
                <span class="badge-neutral" title="Retrospective expert annotations and pause flags remain strictly quarantined in research evaluation">RESEARCH_EVALUATION: QUARANTINED</span>
                <span class="badge-network" title="Simulated in-memory thread-safe mock broker for protocol verification">SIMULATED MOCK-BROKER</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# 5. Initialize Session State & Runner Singleton
runner = init_session_state()

# 6. Session & Patient Selection Controls (All in One Aligned Line)
auth_recs = get_authorized_recordings()
all_authorized = auth_recs["validation"] + auth_recs["train"]

st.markdown('<div class="control-row">', unsafe_allow_html=True)
c_rec, c_win, c_btn1, c_btn2, c_btn3, c_theme = st.columns(
    [1.6, 0.9, 1.15, 1.45, 0.75, 1.15],
    vertical_alignment="bottom",
    wrap=False
)
with c_rec:
    selected_rec = st.selectbox(
        "Authorized Patient Recording",
        options=all_authorized,
        index=all_authorized.index("bidmc02") if "bidmc02" in all_authorized else 0,
        help="Strictly restricted to authorized Train & Validation partitions. Internal test partition & CapnoBase quarantined."
    )
with c_win:
    selected_win = st.number_input(
        "Window Index (30s)",
        min_value=0,
        max_value=15,
        value=0,
        step=1,
        help="30-second window offset (e.g. index 0 = 0.0s – 30.0s)."
    )
with c_btn1:
    if st.button("Run Telemetry", type="primary", use_container_width=True):
        with st.spinner("Executing 18-step telemetry pipeline (Model -> 60-Step XAI -> NLP -> ESHE -> CAESP -> MQTT)..."):
            try:
                res = runner.run_telemetry_window(rec_id=selected_rec, window_index=int(selected_win))
                if res.application_ack and is_ack_confirmed(res.application_ack):
                    add_confirmed_result(res)
                else:
                    st.error(f"Telemetry unacknowledged by receiver: {res.application_ack}")
            except Exception as e:
                st.error(f"Execution Error: {str(e)}")

with c_btn2:
    if st.button("Simulate Stream (3 Windows)", type="secondary", use_container_width=True):
        with st.spinner("Simulating sequential multi-window telemetry stream (3 windows)..."):
            try:
                windows_to_run = [int(selected_win), int(selected_win) + 1, int(selected_win) + 2]
                sim_results = runner.run_multi_window_simulation(rec_id=selected_rec, window_indices=windows_to_run)
                for r in sim_results:
                    if r.application_ack and is_ack_confirmed(r.application_ack):
                        add_confirmed_result(r)
            except Exception as e:
                st.error(f"Stream Simulation Error: {str(e)}")

with c_btn3:
    if st.button("Reset", type="secondary", use_container_width=True, help="Reset session history"):
        st.session_state.event_history = []
        if st.session_state.current_result:
            st.session_state.event_history.append(st.session_state.current_result)
        st.rerun()

with c_theme:
    chosen_theme = st.segmented_control(
        "Display Theme",
        options=["☀️ Light", "🌙 Dark"],
        default=st.session_state.theme_mode,
        key="theme_mode_selector"
    )
    if chosen_theme and chosen_theme != st.session_state.theme_mode:
        st.session_state.theme_mode = chosen_theme
        st.rerun()

st.markdown('</div>', unsafe_allow_html=True)

current_res = st.session_state.current_result

# 7. Operational Status Lifecycle Strip
if current_res is not None:
    puback_label = "PUBACK CONFIRMED" if current_res.broker_receipt_confirmed else "PENDING"
    puback_class = "badge-network" if current_res.broker_receipt_confirmed else "badge-warning"
    
    if current_res.application_ack:
        ack_val = current_res.application_ack.status.value if hasattr(current_res.application_ack.status, "value") else str(current_res.application_ack.status)
    else:
        ack_val = "PENDING"
    ack_class = "badge-optimal" if ack_val in ("RECEIVED_AND_VALIDATED", "SUCCESS") else "badge-warning"
    
    outbox_label = "CLEARED ON APPLICATION ACK" if current_res.outbox_status == "CLEARED_BY_APPLICATION_ACK" else current_res.outbox_status
    outbox_class = "badge-optimal" if current_res.outbox_status == "CLEARED_BY_APPLICATION_ACK" else "badge-warning"

    st.markdown(
        f"""
        <div class="telemetry-status-strip">
            <div class="telemetry-status-item">
                <span class="telemetry-status-label">18-Step Pipeline:</span>
                <span class="badge-optimal">COMPLETED</span>
            </div>
            <div class="telemetry-status-item">
                <span class="telemetry-status-label">Broker Network QoS 1:</span>
                <span class="{puback_class}">{puback_label}</span>
            </div>
            <div class="telemetry-status-item">
                <span class="telemetry-status-label">Receiver Validation:</span>
                <span class="{ack_class}">ApplicationAck: {ack_val}</span>
            </div>
            <div class="telemetry-status-item">
                <span class="telemetry-status-label">Durable Outbox:</span>
                <span class="{outbox_class}">{outbox_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# 8. Main 2-Column Clinical Display
if current_res is not None:
    col_left, col_right = st.columns([1.25, 1.0])

    # Left Column: Physiological Signals & Independent SQI Panels
    with col_left:
        # Dual-track Waveforms with R-Peaks, Pulse Peaks, and 60-step XAI Attribution Heatmaps
        show_xai = st.toggle("Overlay 60-Step Integrated Gradients Sensitivity (XAI Heatmap)", value=True)
        fig = render_waveform_viewer(
            filtered_ecg=current_res.filtered_ecg,
            filtered_ppg=current_res.filtered_ppg,
            start_time_s=current_res.start_time_s,
            end_time_s=current_res.end_time_s,
            r_peaks=current_res.raw_attributions.get("ecg_r_peaks", []),
            pulse_peaks=current_res.raw_attributions.get("ppg_pulse_peaks", []),
            attr_ecg=current_res.raw_attributions.get("attr_ecg"),
            attr_ppg=current_res.raw_attributions.get("attr_ppg"),
            show_xai_attribution=show_xai,
            is_dark=is_dark
        )
        st.plotly_chart(fig, use_container_width=True)

        # Independent ECG & PPG SQI Panels
        render_sqi_panels(
            ecg_composite_sqi=current_res.ecg_composite_sqi,
            ecg_quality_tier=current_res.ecg_quality_tier,
            ppg_composite_sqi=current_res.ppg_composite_sqi,
            ppg_quality_tier=current_res.ppg_quality_tier,
            is_usable=current_res.is_usable
        )

    # Right Column: Primary Vitals, CAESP Priority, and Clinical NLP Narrative
    with col_right:
        # Primary Predicted RR & Estimated Aleatoric Uncertainty
        render_vital_signs_card(
            predicted_rr_bpm=current_res.predicted_rr_bpm,
            sigma=current_res.estimated_aleatoric_uncertainty_sigma,
            uncertainty_tier=current_res.uncertainty_tier
        )

        # CAESP Prioritization Panel
        render_caesp_priority_panel(current_res.caesp_score)

        # Clinical NLP Narrative
        render_clinical_nlp_card(current_res.clinical_explanation)

    st.divider()

    # Bottom Section: Wire Telemetry Bandwidth Inspector & Transport Audit
    render_telemetry_audit_panel(current_res)

    # Event History Section
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">Receiver-Confirmed Telemetry Event Log (Deduplicated Audit Trail)</div>', unsafe_allow_html=True)

    if st.session_state.event_history:
        history_rows = []
        for item in reversed(st.session_state.event_history):
            history_rows.append({
                "Event ID": item.eshe_event.event_id,
                "Patient": item.patient_pseudonym,
                "Window Range": f"{item.start_time_s:.1f}s – {item.end_time_s:.1f}s (w{item.window_index})",
                "Predicted RR": f"{item.predicted_rr_bpm:.1f} bpm",
                "Uncertainty (σ)": f"{item.estimated_aleatoric_uncertainty_sigma:.2f} bpm",
                "ECG SQI": f"{item.ecg_composite_sqi:.2f} ({item.ecg_quality_tier})",
                "PPG SQI": f"{item.ppg_composite_sqi:.2f} ({item.ppg_quality_tier})",
                "CAESP Tier": item.caesp_score.priority_tier.value,
                "Score": f"{item.caesp_score.composite_score:.1f}" if item.caesp_score.composite_score is not None else "N/A",
                "Wire Bytes": f"{item.wire_payload_bytes:,} B",
                "Reduction vs. Raw": f"{item.bandwidth_reduction_vs_raw_pct:.1f}%",
                "Broker PUBACK": "CONFIRMED" if item.broker_receipt_confirmed else "PENDING",
                "Application ACK": item.application_ack.status.value if item.application_ack else "PENDING"
            })
        df_hist = pd.DataFrame(history_rows)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)
    else:
        st.info("No events confirmed yet.")

    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.warning("No telemetry results available. Select an authorized recording and click 'Run Telemetry'.")
