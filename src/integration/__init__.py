"""
Integration Layer for CardioRespNet End-to-End Semantic Telemetry.
Bridges physiological acquisition, deep learning inference, XAI, clinical NLP,
ESHE semantic serialization, CAESP prioritization, and reliable MQTT transport.
"""

from src.integration.pipeline_adapter import (
    extract_window_from_signals,
    generate_live_xai_evidence,
    resolve_original_waveform,
    WaveformResolutionResult,
    get_authorized_recordings,
    is_recording_authorized,
)
from src.integration.telemetry_runner import (
    TelemetryRunner,
    TelemetryRunResult,
)

__all__ = [
    "extract_window_from_signals",
    "generate_live_xai_evidence",
    "resolve_original_waveform",
    "WaveformResolutionResult",
    "get_authorized_recordings",
    "is_recording_authorized",
    "TelemetryRunner",
    "TelemetryRunResult",
]
