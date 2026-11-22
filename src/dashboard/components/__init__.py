"""
Dashboard UI Components.
Modular visual elements for waveforms, clinical vitals, priority badges, and telemetry panels.
"""

from src.dashboard.components.waveform_plots import render_waveform_viewer
from src.dashboard.components.clinical_card import (
    render_vital_signs_card,
    render_sqi_panels,
    render_clinical_nlp_card,
)
from src.dashboard.components.priority_badge import render_caesp_priority_panel
from src.dashboard.components.telemetry_panel import render_telemetry_audit_panel

__all__ = [
    "render_waveform_viewer",
    "render_vital_signs_card",
    "render_sqi_panels",
    "render_clinical_nlp_card",
    "render_caesp_priority_panel",
    "render_telemetry_audit_panel",
]
