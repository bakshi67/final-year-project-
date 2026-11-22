"""
Waveform Visualization Component.
Renders synchronized 30-second Lead II ECG and PLETH PPG waveforms with detected peak markers
and 60-step Gauss-Legendre Integrated Gradients attribution intensity overlays using Plotly.
Features high-contrast, deeply legible axes and full Light Mode / Dark Mode support.
"""

from typing import Optional, Dict, Any, List
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.styles.clinical_theme import (
    WAVEFORM_ECG_LIGHT,
    WAVEFORM_PPG_LIGHT,
    WAVEFORM_ECG_DARK,
    WAVEFORM_PPG_DARK,
    XAI_HEATMAP,
)


def render_waveform_viewer(
    filtered_ecg: np.ndarray,
    filtered_ppg: np.ndarray,
    start_time_s: float,
    end_time_s: float,
    sampling_rate: float = 125.0,
    r_peaks: Optional[List[int]] = None,
    pulse_peaks: Optional[List[int]] = None,
    attr_ecg: Optional[np.ndarray] = None,
    attr_ppg: Optional[np.ndarray] = None,
    show_xai_attribution: bool = True,
    is_dark: bool = False
) -> go.Figure:
    """
    Constructs a dual-track synchronized Plotly figure displaying:
    Track 1: Lead II ECG (125 Hz) with detected R-peaks and XAI gradient attribution.
    Track 2: PLETH PPG (125 Hz) with detected systolic peaks and XAI gradient attribution.
    Provides crisp, high-visibility axis lines, ticks, and titles in both Light Mode and Dark Mode.
    """
    n_samples = len(filtered_ecg)
    time_axis = np.linspace(start_time_s, end_time_s, n_samples)

    # Theme palette tokens
    if is_dark:
        bg_color = "#1E293B"
        text_color = "#F8FAFC"
        axis_line_color = "#F8FAFC"
        grid_color = "#334155"
        zeroline_color = "#64748B"
        ecg_trace_color = WAVEFORM_ECG_DARK
        ppg_trace_color = WAVEFORM_PPG_DARK
        subplot_title_color = "#FFFFFF"
        legend_bg = "rgba(30, 41, 59, 0.95)"
        legend_border = "#475569"
        xai_fill = "rgba(217, 119, 6, 0.28)"
        r_peak_color = "#F87171"
        r_peak_border = "#EF4444"
        pulse_peak_color = "#38BDF8"
        pulse_peak_border = "#0284C7"
    else:
        bg_color = "#FFFFFF"
        text_color = "#000000"
        axis_line_color = "#000000"
        grid_color = "#CBD5E1"
        zeroline_color = "#000000"
        ecg_trace_color = WAVEFORM_ECG_LIGHT
        ppg_trace_color = WAVEFORM_PPG_LIGHT
        subplot_title_color = "#000000"
        legend_bg = "rgba(255, 255, 255, 0.95)"
        legend_border = "#000000"
        xai_fill = "rgba(217, 119, 6, 0.22)"
        r_peak_color = "#DC2626"
        r_peak_border = "#7F1D1D"
        pulse_peak_color = "#0284C7"
        pulse_peak_border = "#075985"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Lead II ECG (125 Hz) — Detected R-Peaks & 60-Step Integrated Gradients Attribution",
            "PLETH PPG (125 Hz) — Detected Systolic Peaks & 60-Step Integrated Gradients Attribution"
        )
    )

    # ------------------ TRACK 1: ECG ------------------
    if show_xai_attribution and attr_ecg is not None and len(attr_ecg) == n_samples:
        abs_attr_ecg = np.abs(attr_ecg)
        max_attr = np.max(abs_attr_ecg) if np.max(abs_attr_ecg) > 1e-8 else 1.0
        norm_attr_ecg = abs_attr_ecg / max_attr

        ecg_range = float(np.max(filtered_ecg) - np.min(filtered_ecg))
        ecg_min = float(np.min(filtered_ecg))
        scaled_attr_ecg = ecg_min + (norm_attr_ecg * ecg_range * 0.35)

        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=scaled_attr_ecg,
                mode="lines",
                line=dict(width=0, color="rgba(217, 119, 6, 0.0)"),
                hoverinfo="skip",
                showlegend=False
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=np.full_like(time_axis, ecg_min),
                fill="tonexty",
                fillcolor=xai_fill,
                mode="lines",
                line=dict(width=0, color="rgba(217, 119, 6, 0.0)"),
                name="60-Step XAI Sensitivity",
                legendgroup="xai",
                hoverinfo="skip"
            ),
            row=1, col=1
        )

    # Primary ECG Trace
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=filtered_ecg,
            mode="lines",
            line=dict(color=ecg_trace_color, width=1.6),
            name="Lead II ECG",
            hovertemplate="Time: %{x:.2f}s<br>ECG: %{y:.3f} mV<extra></extra>"
        ),
        row=1, col=1
    )

    # Detected R-Peaks
    if r_peaks is not None and len(r_peaks) > 0:
        valid_peaks = [p for p in r_peaks if 0 <= p < n_samples]
        fig.add_trace(
            go.Scatter(
                x=time_axis[valid_peaks],
                y=filtered_ecg[valid_peaks],
                mode="markers",
                marker=dict(symbol="diamond", size=7, color=r_peak_color, line=dict(width=1.2, color=r_peak_border)),
                name="R-Peak (Detected)",
                hovertemplate="R-Peak at %{x:.2f}s<br>Amp: %{y:.3f} mV<extra></extra>"
            ),
            row=1, col=1
        )

    # ------------------ TRACK 2: PPG ------------------
    if show_xai_attribution and attr_ppg is not None and len(attr_ppg) == n_samples:
        abs_attr_ppg = np.abs(attr_ppg)
        max_attr_ppg = np.max(abs_attr_ppg) if np.max(abs_attr_ppg) > 1e-8 else 1.0
        norm_attr_ppg = abs_attr_ppg / max_attr_ppg

        ppg_range = float(np.max(filtered_ppg) - np.min(filtered_ppg))
        ppg_min = float(np.min(filtered_ppg))
        scaled_attr_ppg = ppg_min + (norm_attr_ppg * ppg_range * 0.35)

        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=scaled_attr_ppg,
                mode="lines",
                line=dict(width=0, color="rgba(217, 119, 6, 0.0)"),
                hoverinfo="skip",
                showlegend=False
            ),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=np.full_like(time_axis, ppg_min),
                fill="tonexty",
                fillcolor=xai_fill,
                mode="lines",
                line=dict(width=0, color="rgba(217, 119, 6, 0.0)"),
                name="60-Step XAI Sensitivity",
                legendgroup="xai",
                showlegend=False,
                hoverinfo="skip"
            ),
            row=2, col=1
        )

    # Primary PPG Trace
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=filtered_ppg,
            mode="lines",
            line=dict(color=ppg_trace_color, width=1.6),
            name="PLETH PPG",
            hovertemplate="Time: %{x:.2f}s<br>PPG: %{y:.3f} a.u.<extra></extra>"
        ),
        row=2, col=1
    )

    # Detected Systolic Pulse Peaks
    if pulse_peaks is not None and len(pulse_peaks) > 0:
        valid_pulse = [p for p in pulse_peaks if 0 <= p < n_samples]
        fig.add_trace(
            go.Scatter(
                x=time_axis[valid_pulse],
                y=filtered_ppg[valid_pulse],
                mode="markers",
                marker=dict(symbol="circle", size=6, color=pulse_peak_color, line=dict(width=1.2, color=pulse_peak_border)),
                name="Systolic Peak",
                hovertemplate="Systolic Peak at %{x:.2f}s<extra></extra>"
            ),
            row=2, col=1
        )

    # Layout styling with high-contrast, deeply visible axes and labels
    fig.update_layout(
        height=530,
        margin=dict(l=60, r=20, t=40, b=50),
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=text_color, weight="bold"),
            bgcolor=legend_bg,
            bordercolor=legend_border,
            borderwidth=1.5
        ),
        font=dict(
            family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif",
            size=11,
            color=text_color
        )
    )

    # Bold, visible subplot titles
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(
            size=12,
            color=subplot_title_color,
            family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            weight="bold"
        )

    # Deeply visible axes configuration
    fig.update_xaxes(
        showline=True,
        linewidth=1.5,
        linecolor=axis_line_color,
        ticks="outside",
        tickwidth=1.5,
        ticklen=5,
        tickcolor=axis_line_color,
        tickfont=dict(color=text_color, size=11, weight="bold"),
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=True,
        zerolinewidth=1.5,
        zerolinecolor=zeroline_color,
        title=dict(
            text="Elapsed Window Time (seconds, 0.0s – 30.0s)",
            font=dict(color=text_color, size=12, weight="bold")
        ),
        row=2, col=1
    )
    fig.update_xaxes(
        showline=True,
        linewidth=1.5,
        linecolor=axis_line_color,
        ticks="outside",
        tickwidth=1.5,
        ticklen=5,
        tickcolor=axis_line_color,
        tickfont=dict(color=text_color, size=11, weight="bold"),
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=True,
        zerolinewidth=1.5,
        zerolinecolor=zeroline_color,
        row=1, col=1
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1.5,
        linecolor=axis_line_color,
        ticks="outside",
        tickwidth=1.5,
        ticklen=5,
        tickcolor=axis_line_color,
        tickfont=dict(color=text_color, size=11, weight="bold"),
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=True,
        zerolinewidth=1.5,
        zerolinecolor=zeroline_color,
        title=dict(
            text="Amplitude (mV)",
            font=dict(color=text_color, size=12, weight="bold")
        ),
        row=1, col=1
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1.5,
        linecolor=axis_line_color,
        ticks="outside",
        tickwidth=1.5,
        ticklen=5,
        tickcolor=axis_line_color,
        tickfont=dict(color=text_color, size=11, weight="bold"),
        gridcolor=grid_color,
        gridwidth=1,
        zeroline=True,
        zerolinewidth=1.5,
        zerolinecolor=zeroline_color,
        title=dict(
            text="Photoplethysmogram (a.u.)",
            font=dict(color=text_color, size=12, weight="bold")
        ),
        row=2, col=1
    )

    return fig
