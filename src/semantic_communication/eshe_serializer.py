"""
ESHE (Explainable Semantic Health Event) Serializer.
Provides canonical JSON serialization, field-minified compact JSON representation,
and compressed binary encoding suitable for constrained MQTT telemetry networks.
"""

import json
import zlib
from typing import Dict, Any, Optional
from src.semantic_communication.eshe_schema import (
    ESHEEvent,
    ESHEEventType,
    SignalQualitySummary,
    XAIEvidenceSummary,
    OriginalSignalReference,
    ESHEResearchMetadata,
)


# Deterministic short-key mapping for compact telemetry encoding
COMPACT_KEY_MAP = {
    "event_id": "eid",
    "schema_version": "ver",
    "pipeline_mode": "mod",
    "timestamp": "ts",
    "window_start_sec": "ws",
    "window_end_sec": "we",
    "event_type": "et",
    "predicted_rr_bpm": "rr",
    "model_uncertainty_sigma": "sig",
    "uncertainty_status": "ust",
    "signal_quality": "sq",
    "available_modalities": "avm",
    "modality_status": "mst",
    "is_out_of_distribution": "ood",
    "validated_unimodal_model": "vum",
    "explanation": "exp",
    "xai_evidence": "xai",
    "requires_review": "rev",
    "review_reasons": "rsn",
    "priority_inputs": "pri",
    "source_model": "src",
    "original_signal_reference": "ref",
    "research_metadata": "rmd",
}

REVERSE_COMPACT_KEY_MAP = {v: k for k, v in COMPACT_KEY_MAP.items()}


class ESHESerializer:
    """
    Serializer and communication efficiency benchmarking suite for ESHE events.
    Supports canonical JSON, minified compact JSON, and zlib-compressed binary payloads.
    """

    @staticmethod
    def to_json(event: ESHEEvent, indent: Optional[int] = None) -> str:
        """Serializes ESHEEvent to canonical JSON string."""
        return json.dumps(event.model_dump(), indent=indent, ensure_ascii=False)

    @staticmethod
    def from_json(json_str: str) -> ESHEEvent:
        """Deserializes canonical JSON string into a validated ESHEEvent."""
        data = json.loads(json_str)
        return ESHEEvent.model_validate(data)

    @classmethod
    def to_compact_dict(cls, event: ESHEEvent) -> Dict[str, Any]:
        """
        Encodes ESHEEvent into a minified dictionary representation with short keys.
        Rounds floats to 2 decimal places where appropriate to reduce payload size.
        """
        full_dict = event.model_dump()
        compact: Dict[str, Any] = {}

        for full_k, v in full_dict.items():
            short_k = COMPACT_KEY_MAP.get(full_k, full_k)
            if v is None:
                compact[short_k] = None
            elif isinstance(v, float):
                compact[short_k] = round(v, 2)
            elif full_k == "signal_quality" and isinstance(v, dict):
                # Minify signal quality sub-dict
                compact[short_k] = {
                    "e_sqi": round(v["ecg_composite_sqi"], 2) if v["ecg_composite_sqi"] is not None else None,
                    "e_tier": v["ecg_quality_tier"],
                    "p_sqi": round(v["ppg_composite_sqi"], 2) if v["ppg_composite_sqi"] is not None else None,
                    "p_tier": v["ppg_quality_tier"],
                    "usable": v["is_usable"],
                    "alert": v["quality_alert"],
                    "note": v["thresholds_note"]
                }
            elif full_k == "xai_evidence" and isinstance(v, dict):
                compact[short_k] = {
                    "e_cf": round(v["ecg_rpeak_concentration_factor"], 2) if v["ecg_rpeak_concentration_factor"] is not None else None,
                    "e_er": round(v["ecg_peak_energy_ratio"], 3) if v["ecg_peak_energy_ratio"] is not None else None,
                    "p_cf": round(v["ppg_pulse_concentration_factor"], 2) if v["ppg_pulse_concentration_factor"] is not None else None,
                    "p_er": round(v["ppg_pulse_energy_ratio"], 3) if v["ppg_pulse_energy_ratio"] is not None else None,
                    "res": round(v["completeness_residual_bpm"], 3) if v["completeness_residual_bpm"] is not None else None,
                    "base": v["baseline_type"],
                    "summ": v["attribution_summary"]
                }
            elif full_k == "original_signal_reference" and isinstance(v, dict):
                compact[short_k] = {
                    "rec": v["recording_id"],
                    "pt": v["patient_id"],
                    "win": v["window_index"],
                    "fs": v["sampling_rate_hz"],
                    "dur": v["duration_sec"],
                    "uri": v["storage_uri"],
                    "sha": v["waveform_checksum_sha256"]
                }
            elif full_k == "research_metadata" and isinstance(v, dict):
                compact[short_k] = {
                    "ref_rr": round(v["reference_rr_bpm"], 2) if v["reference_rr_bpm"] is not None else None,
                    "ann": v["annotator_id"],
                    "err": round(v["prediction_error_bpm"], 2) if v["prediction_error_bpm"] is not None else None,
                    "high_err": v["is_high_error_window"],
                    "pause": v["reference_pause_flag"],
                    "ints": [round(x, 1) for x in v["prolonged_intervals_sec"]],
                    "disc": v["research_disclaimer"]
                }
            else:
                compact[short_k] = v

        return compact

    @classmethod
    def from_compact_dict(cls, compact_dict: Dict[str, Any]) -> ESHEEvent:
        """Inverts minified dictionary and reconstructs validated ESHEEvent."""
        full_dict: Dict[str, Any] = {}

        for short_k, v in compact_dict.items():
            full_k = REVERSE_COMPACT_KEY_MAP.get(short_k, short_k)
            if v is None:
                full_dict[full_k] = None
            elif full_k == "signal_quality" and isinstance(v, dict):
                full_dict[full_k] = {
                    "ecg_composite_sqi": v["e_sqi"],
                    "ecg_quality_tier": v["e_tier"],
                    "ppg_composite_sqi": v["p_sqi"],
                    "ppg_quality_tier": v["p_tier"],
                    "is_usable": v["usable"],
                    "quality_alert": v["alert"],
                    "thresholds_note": v["note"]
                }
            elif full_k == "xai_evidence" and isinstance(v, dict):
                full_dict[full_k] = {
                    "ecg_rpeak_concentration_factor": v["e_cf"],
                    "ecg_peak_energy_ratio": v["e_er"],
                    "ppg_pulse_concentration_factor": v["p_cf"],
                    "ppg_pulse_energy_ratio": v["p_er"],
                    "completeness_residual_bpm": v["res"],
                    "baseline_type": v["base"],
                    "attribution_summary": v["summ"]
                }
            elif full_k == "original_signal_reference" and isinstance(v, dict):
                full_dict[full_k] = {
                    "recording_id": v["rec"],
                    "patient_id": v["pt"],
                    "window_index": v["win"],
                    "sampling_rate_hz": v["fs"],
                    "duration_sec": v["dur"],
                    "storage_uri": v["uri"],
                    "waveform_checksum_sha256": v["sha"]
                }
            elif full_k == "research_metadata" and isinstance(v, dict):
                full_dict[full_k] = {
                    "reference_rr_bpm": v["ref_rr"],
                    "annotator_id": v["ann"],
                    "prediction_error_bpm": v["err"],
                    "is_high_error_window": v["high_err"],
                    "reference_pause_flag": v["pause"],
                    "prolonged_intervals_sec": v["ints"],
                    "research_disclaimer": v["disc"]
                }
            else:
                full_dict[full_k] = v

        return ESHEEvent.model_validate(full_dict)

    @classmethod
    def to_compact_json(cls, event: ESHEEvent) -> str:
        """Serializes ESHEEvent to field-minified compact JSON string without whitespace."""
        compact_dict = cls.to_compact_dict(event)
        return json.dumps(compact_dict, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_compact_json(cls, compact_json_str: str) -> ESHEEvent:
        """Deserializes field-minified compact JSON string back to validated ESHEEvent."""
        compact_dict = json.loads(compact_json_str)
        return cls.from_compact_dict(compact_dict)

    @classmethod
    def to_compact_bytes(cls, event: ESHEEvent, level: int = 6) -> bytes:
        """Serializes ESHEEvent to zlib-compressed binary payload using compact JSON."""
        compact_json_str = cls.to_compact_json(event)
        return zlib.compress(compact_json_str.encode("utf-8"), level=level)

    @classmethod
    def from_compact_bytes(cls, payload: bytes) -> ESHEEvent:
        """Decompresses zlib binary payload and reconstructs validated ESHEEvent."""
        decompressed_json = zlib.decompress(payload).decode("utf-8")
        return cls.from_compact_json(decompressed_json)

    @classmethod
    def measure_sizes(cls, event: ESHEEvent) -> Dict[str, Any]:
        """
        Measures exact byte footprints across representations and compares
        against raw waveform transmission equivalents.
        """
        canon_pretty = cls.to_json(event, indent=2).encode("utf-8")
        canon_compact = cls.to_json(event, indent=None).encode("utf-8")
        compact_json = cls.to_compact_json(event).encode("utf-8")
        compact_bytes = cls.to_compact_bytes(event)

        # Raw waveform equivalence: 30s at 125 Hz bimodal = 3750 samples * 2 channels * 4 bytes (float32) = 30,000 bytes
        raw_waveform_bytes = 30000

        canon_pretty_len = len(canon_pretty)
        canon_compact_len = len(canon_compact)
        compact_json_len = len(compact_json)
        compact_bytes_len = len(compact_bytes)

        return {
            "canonical_json_pretty_bytes": canon_pretty_len,
            "canonical_json_compact_bytes": canon_compact_len,
            "compact_json_bytes": compact_json_len,
            "compact_bytes_compressed": compact_bytes_len,
            "raw_waveform_equivalent_bytes": raw_waveform_bytes,
            "reduction_vs_raw_waveform_pct": round(
                (1.0 - (compact_bytes_len / raw_waveform_bytes)) * 100.0, 2
            ),
            "compact_json_reduction_vs_canonical_pct": round(
                (1.0 - (compact_json_len / canon_compact_len)) * 100.0, 2
            ),
            "compressed_reduction_vs_canonical_pct": round(
                (1.0 - (compact_bytes_len / canon_compact_len)) * 100.0, 2
            ),
        }
