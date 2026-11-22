"""
Telemetry Transport & MQTT Audit Component.
Displays wire payload byte measurements, exact empirical bandwidth reduction benchmarks,
the Stop-and-Wait application ACK lifecycle, and the raw ESHE JSON event.
"""

from typing import Optional, Dict, Any
import streamlit as st

from src.integration.telemetry_runner import TelemetryRunResult
from src.semantic_communication.eshe_serializer import ESHESerializer


def render_telemetry_audit_panel(result: TelemetryRunResult) -> None:
    """Renders wire payload metrics, benchmark comparisons, and MQTT lifecycle audit."""
    st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
    st.markdown('<div class="clinical-card-header">Wire Telemetry Bandwidth & Transport Audit</div>', unsafe_allow_html=True)

    # In-Memory Simulation Notice (Theme-Adaptive Clinical Notice Box)
    st.markdown(
        """
        <div class="clinical-notice-box">
            <span class="clinical-notice-icon">ℹ️</span>
            <div class="clinical-notice-body">
                <strong>LOCAL SIMULATED TRANSPORT NOTICE:</strong> Telemetry metrics are evaluated using a local in-memory thread-safe mock broker (<code>MockMQTTBroker</code>). These benchmarks validate protocol state transitions and idempotency; they do <strong>not</strong> represent physical cellular (LTE-M/NB-IoT) or hospital network delays, radio wake-up latencies, or TLS 1.3 handshake overhead.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Wire Payload Size
                </div>
                <div class="clinical-metric-val metric-val-white">
                    {result.wire_payload_bytes:,} <span style="font-size: 0.95rem; font-weight: 600;">Bytes</span>
                </div>
                <div class="clinical-metric-sub">
                    Wire Format: Compact ESHE JSON
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Reduction vs. Raw Baseline
                </div>
                <div class="clinical-metric-val metric-val-green">
                    {result.bandwidth_reduction_vs_raw_pct:.1f}%
                </div>
                <div class="clinical-metric-sub">
                    Baseline: 30,000 B (30s raw float32)
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Reduction vs. Canonical ESHE
                </div>
                <div class="clinical-metric-val metric-val-blue">
                    {result.bandwidth_reduction_vs_canonical_pct:.1f}%
                </div>
                <div class="clinical-metric-sub">
                    Baseline: 3,362.5 B (Canonical JSON)
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c4:
        puback_badge = '<span class="badge-optimal">PUBACK RECEIVED</span>' if result.broker_receipt_confirmed else '<span class="badge-warning">WAITING</span>'
        if result.application_ack:
            ack_status = result.application_ack.status.value if hasattr(result.application_ack.status, "value") else str(result.application_ack.status)
        else:
            ack_status = "PENDING"
        ack_badge = f'<span class="badge-optimal">{ack_status}</span>' if ack_status in ("RECEIVED_AND_VALIDATED", "SUCCESS") else f'<span class="badge-warning">{ack_status}</span>'
        st.markdown(
            f"""
            <div class="clinical-well">
                <div class="clinical-metric-lbl">
                    Transport & Acknowledgment
                </div>
                <div class="clinical-metric-sub" style="margin: 0.3rem 0;">
                    <strong>Broker PUBACK:</strong> {puback_badge}
                </div>
                <div class="clinical-metric-sub">
                    <strong>App ACK:</strong> {ack_badge}
                </div>
                <div class="clinical-metric-sub" style="margin-top: 0.25rem; font-weight: 700;">
                    Outbox: Cleared on App ACK
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Benchmark Reference Table Accordion
    with st.expander("Inspect Verified Milestone 8 Payload Reduction Benchmarks", expanded=False):
        st.markdown(
            """
            <table class="clinical-table">
                <thead>
                    <tr>
                        <th>Telemetry Representation</th>
                        <th>Mean Payload Size</th>
                        <th>Reduction vs. Raw Waveforms (30,000 B)</th>
                        <th>Reduction vs. Canonical ESHE JSON (3,362.5 B)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Continuous Dual-Channel Waveforms</strong> (Baseline 1)</td>
                        <td>30,000.0 Bytes</td>
                        <td>0.00% (Reference)</td>
                        <td>N/A</td>
                    </tr>
                    <tr>
                        <td><strong>Canonical ESHE JSON</strong> (Baseline 2)</td>
                        <td>3,362.5 Bytes</td>
                        <td>88.79% Reduction</td>
                        <td>0.00% (Reference)</td>
                    </tr>
                    <tr>
                        <td><strong>Compact ESHE JSON</strong> (Default Live Wire Format)</td>
                        <td>2,673.9 Bytes</td>
                        <td>91.09% Reduction</td>
                        <td>20.48% Reduction</td>
                    </tr>
                    <tr>
                        <td><strong>Compressed Binary Bytes</strong> (zlib Level 9)</td>
                        <td>1,386.0 Bytes</td>
                        <td>95.38% Reduction</td>
                        <td>58.78% Reduction</td>
                    </tr>
                </tbody>
            </table>
            """,
            unsafe_allow_html=True
        )

    # Raw ESHE JSON Event Viewer
    with st.expander("Inspect Raw Wire ESHE Semantic Event Payload (Compact JSON)", expanded=False):
        st.caption("This JSON string represents the exact bytes transmitted across MQTT under QoS 1.")
        serializer = ESHESerializer()
        st.json(serializer.to_compact_dict(result.eshe_event))

    st.markdown("</div>", unsafe_allow_html=True)
