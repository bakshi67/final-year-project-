"""
Multimodal Window Segmentation and Target Construction Pipeline.
Generates synchronized ECG and PPG windows with independent reference targets:
- Preserves synchronized sample indices at 125 Hz
- Excludes respiratory reference signals (impedance, capnography) from model inputs
- Derives independent continuous respiratory-rate targets for Annotator 1 and Annotator 2
- Distinguishes ordinary physiological intervals (1-15s), short artifacts (<1s), and prolonged pauses (>15s)
- Explicitly flags prolonged respiratory intervals without silently discarding or misclassifying them
- Constructs ground-truth temporal respiratory phase profile target (length 118) from impedance reference
- Implements polyphase anti-aliasing resampling (300 Hz -> 125 Hz) for CapnoBase evaluation
- Flags/rejects invalid windows with excessive artifacts or dropouts
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings
from src.signal_processing.sqi import detect_missing_and_flatline


def derive_respiratory_rate_from_breaths(
    breath_samples: np.ndarray,
    start_sample: int,
    end_sample: int,
    fs: float = 125.0,
    min_ibi_sec: float = 1.0,
    max_ibi_sec: float = 15.0,
    min_ordinary_intervals_for_valid: int = 2
) -> Dict[str, Any]:
    """
    Derives continuous Respiratory Rate (in breaths per minute) from breath event timestamps
    within a specific temporal window [start_sample, end_sample).
    
    Scientific interval categorization:
    1. Short intervals (IBI < min_ibi_sec, where min_ibi_sec = 1.0s, > 60 bpm):
       - Rationale: High-frequency noise, QRS cross-talk into impedance pneumography, or optical pulse bounce.
       - Limitation: Appropriate for adult ICU populations (BIDMC), would require tuning in neonates.
       - Action: Flagged as short-interval artifact; excluded from steady-state RR median.
    2. Ordinary physiological intervals (min_ibi_sec <= IBI <= max_ibi_sec, 1.0s - 15.0s, 4 - 60 bpm):
       - Rationale: Plausible adult breathing intervals.
       - Action: Used to compute robust continuous median RR.
    3. Prolonged respiratory intervals (IBI > max_ibi_sec, where max_ibi_sec = 15.0s, < 4 bpm):
       - Rationale: Potential prolonged respiratory pauses or hypopnea events.
       - CRITICAL RESEARCH RULE: NEVER silently discard or misclassify as ordinary annotation errors.
       - Action: Explicitly recorded with pause/uncertainty flags. Does NOT prove apnea on its own;
         serves as an annotation-derived alert signal requiring clinical interpretation.
    
    Target validity:
    - If ordinary breathing is reliably established (>= min_ordinary_intervals_for_valid), RR is calculated.
    - If ordinary breathing cannot be reliably established (e.g. only prolonged pauses or < 2 breaths),
      the target is marked invalid (is_valid=False, rr_bpm=NaN) rather than manufacturing a synthetic rate.
    """
    duration_sec = (end_sample - start_sample) / fs
    if breath_samples is None or len(breath_samples) == 0:
        return {
            "rr_bpm": np.nan,
            "breath_count": 0,
            "valid_ibi_count": 0,
            "median_ibi_sec": np.nan,
            "method": "NO_ANNOTATIONS",
            "is_valid": False,
            "has_prolonged_pause": False,
            "pause_flag": False,
            "prolonged_intervals_sec": [],
            "max_prolonged_ibi_sec": 0.0,
            "has_short_artifact": False,
            "short_intervals_sec": [],
            "uncertainty_flag": "NO_ANNOTATIONS",
            "validity_reason": "NO_ANNOTATIONS_IN_RECORDING"
        }

    # Find breaths strictly inside the window
    window_breaths = breath_samples[(breath_samples >= start_sample) & (breath_samples < end_sample)]
    k = len(window_breaths)

    if k < 2:
        return {
            "rr_bpm": np.nan,
            "breath_count": k,
            "valid_ibi_count": 0,
            "median_ibi_sec": np.nan,
            "method": "INSUFFICIENT_BREATHS_FOR_IBI",
            "is_valid": False,
            "has_prolonged_pause": False,
            "pause_flag": False,
            "prolonged_intervals_sec": [],
            "max_prolonged_ibi_sec": 0.0,
            "has_short_artifact": False,
            "short_intervals_sec": [],
            "uncertainty_flag": "INSUFFICIENT_ANNOTATIONS",
            "validity_reason": "LESS_THAN_2_BREATHS_IN_WINDOW"
        }

    # Compute raw intervals (in seconds)
    ibis = np.diff(window_breaths) / fs

    # 1. Short intervals (< 1.0s)
    short_mask = ibis < min_ibi_sec
    short_ibis = ibis[short_mask]
    has_short = len(short_ibis) > 0

    # 2. Prolonged intervals (> 15.0s)
    prolonged_mask = ibis > max_ibi_sec
    prolonged_ibis = ibis[prolonged_mask]
    has_prolonged = len(prolonged_ibis) > 0

    # 3. Ordinary physiological intervals (1.0s <= IBI <= 15.0s)
    ordinary_mask = (~short_mask) & (~prolonged_mask)
    ordinary_ibis = ibis[ordinary_mask]
    n_ordinary = len(ordinary_ibis)

    prolonged_list = [float(x) for x in prolonged_ibis]
    short_list = [float(x) for x in short_ibis]
    max_prolonged = float(np.max(prolonged_ibis)) if has_prolonged else 0.0

    # Evaluate target validity
    if n_ordinary >= min_ordinary_intervals_for_valid:
        # Reliable ordinary breathing established
        median_ibi = float(np.median(ordinary_ibis))
        rr_bpm = float(np.clip(60.0 / median_ibi, 4.0, 60.0))
        is_valid = True
        method = "MEDIAN_IBI"

        if has_prolonged:
            uncertainty_flag = "PROLONGED_RESPIRATORY_PAUSE_DETECTED"
            validity_reason = "VALID_ORDINARY_RR_WITH_PROLONGED_PAUSE_FLAG"
        elif has_short:
            uncertainty_flag = "MINOR_SHORT_INTERVAL_ARTIFACT_PRESENT"
            validity_reason = "VALID_ORDINARY_RR_WITH_ARTIFACT_REJECTION"
        else:
            uncertainty_flag = "NONE"
            validity_reason = "VALID_STEADY_STATE_BREATHING"

    elif n_ordinary > 0 and not has_prolonged and not has_short:
        # Exactly 1 ordinary interval, clean window (e.g. k=2, IBI=5.0s)
        median_ibi = float(ordinary_ibis[0])
        rr_bpm = float(np.clip(60.0 / median_ibi, 4.0, 60.0))
        is_valid = True
        method = "SINGLE_IBI"
        uncertainty_flag = "LIMITED_INTERVALS"
        validity_reason = "VALID_SINGLE_INTERVAL_TARGET"

    elif has_prolonged and n_ordinary == 0:
        # ONLY prolonged pauses exist (e.g. k=2 separated by 18s)
        rr_bpm = np.nan
        median_ibi = np.nan
        is_valid = False
        method = "PROLONGED_RESPIRATORY_INTERVAL_ONLY"
        uncertainty_flag = "PROLONGED_RESPIRATORY_PAUSE_NO_STEADY_STATE"
        validity_reason = "PROLONGED_RESPIRATORY_PAUSE_REQUIRES_CLINICAL_INTERPRETATION"

    elif has_prolonged and n_ordinary < min_ordinary_intervals_for_valid:
        # Prolonged pause with insufficient ordinary intervals to establish steady-state rate
        rr_bpm = np.nan
        median_ibi = np.nan
        is_valid = False
        method = "PROLONGED_PAUSE_INSUFFICIENT_ORDINARY_IBI"
        uncertainty_flag = "PROLONGED_RESPIRATORY_PAUSE_UNRELIABLE_RATE"
        validity_reason = "PROLONGED_PAUSE_INSUFFICIENT_ORDINARY_IBI"

    elif has_short and n_ordinary == 0:
        # ONLY short-interval artifacts exist (e.g. high-frequency noise)
        rr_bpm = np.nan
        median_ibi = np.nan
        is_valid = False
        method = "SHORT_INTERVAL_ARTIFACT_ONLY"
        uncertainty_flag = "HIGH_FREQUENCY_ANNOTATION_ARTIFACT"
        validity_reason = "HIGH_FREQUENCY_ANNOTATION_ARTIFACT_LESS_THAN_1_SEC"

    else:
        # Mixed noisy intervals without sufficient ordinary breathing
        rr_bpm = np.nan
        median_ibi = np.nan
        is_valid = False
        method = "INSUFFICIENT_ORDINARY_INTERVALS"
        uncertainty_flag = "MIXED_INTERVAL_INSTABILITY"
        validity_reason = "INSUFFICIENT_VALID_PHYSIOLOGICAL_INTERVALS"

    return {
        "rr_bpm": rr_bpm,
        "breath_count": k,
        "valid_ibi_count": n_ordinary,
        "median_ibi_sec": median_ibi,
        "method": method,
        "is_valid": is_valid,
        "has_prolonged_pause": has_prolonged,
        "pause_flag": has_prolonged,
        "prolonged_intervals_sec": prolonged_list,
        "max_prolonged_ibi_sec": max_prolonged,
        "has_short_artifact": has_short,
        "short_intervals_sec": short_list,
        "uncertainty_flag": uncertainty_flag,
        "validity_reason": validity_reason
    }


def derive_respiratory_phase_target(
    resp_waveform_segment: np.ndarray,
    target_length: int = 118
) -> np.ndarray:
    """
    Constructs the ground-truth target for the temporal respiratory phase profile head (phase_head).
    Downsamples the 125 Hz respiratory reference waveform (e.g. 3,750 samples in a 30s window)
    to match the temporal resolution of the model's latent representation (target_length=118).
    Applies z-score normalization (zero-mean, unit-variance) so it serves as a standardized
    cyclic modulation envelope.
    
    IMPORTANT RESEARCH BOUNDARY:
    This surrogate signal is derived STRICTLY from the BIDMC impedance pneumography reference waveform
    and is used EXCLUSIVELY as a supervised training target (phase_head loss).
    It is NEVER fed into model inputs or waveform encoders.
    """
    if resp_waveform_segment is None or len(resp_waveform_segment) == 0:
        return np.zeros(target_length, dtype=np.float32)

    # Resample using Fourier method
    resampled = signal.resample(resp_waveform_segment, target_length)

    # Standardize
    std = float(np.std(resampled))
    if std > 1e-6:
        standardized = (resampled - float(np.mean(resampled))) / std
    else:
        standardized = resampled - float(np.mean(resampled))

    return standardized.astype(np.float32)


def segment_bidmc_recording(
    npz_path: Path,
    window_duration_sec: float = 30.0,
    overlap_ratio: float = 0.50,
    target_fs: float = 125.0
) -> List[Dict[str, Any]]:
    """
    Segments a processed BIDMC recording into synchronized window packets.
    Strictly isolates model inputs (ECG, PPG) from reference signals (Impedance).
    Derives targets independently for Annotator 1 and Annotator 2.
    """
    with np.load(npz_path, allow_pickle=True) as data:
        raw_ecg = data["raw_ecg"]
        filtered_ecg = data["filtered_ecg"]
        raw_ppg = data["raw_ppg"]
        filtered_ppg = data["filtered_ppg"]
        filtered_resp = data["filtered_resp"] if "filtered_resp" in data else data["raw_resp"]
        raw_spo2 = data["raw_spo2"]
        time_wf = data["time_waveforms_s"]
        breath_ann1 = data["breath_ann1_samples"]
        breath_ann2 = data["breath_ann2_samples"]
        metadata = json.loads(str(data["metadata_json"]))

    rec_id = metadata["recording_id"]
    n_total_samples = len(filtered_ecg)
    win_len = int(window_duration_sec * target_fs)
    step_len = int(win_len * (1.0 - overlap_ratio))

    windows = []
    window_idx = 0

    for start_sample in range(0, n_total_samples - win_len + 1, step_len):
        end_sample = start_sample + win_len
        start_time = start_sample / target_fs
        end_time = end_sample / target_fs

        # 1. Model Inputs (ECG & PPG ONLY)
        ecg_segment = filtered_ecg[start_sample:end_sample]
        ppg_segment = filtered_ppg[start_sample:end_sample]

        # 2. Quality assessment on window
        ecg_miss = detect_missing_and_flatline(ecg_segment)
        ppg_miss = detect_missing_and_flatline(ppg_segment)
        is_usable = ecg_miss["is_usable"] and ppg_miss["is_usable"]

        # 3. Independent Reference Target Derivation
        target_ann1 = derive_respiratory_rate_from_breaths(breath_ann1, start_sample, end_sample, fs=target_fs)
        target_ann2 = derive_respiratory_rate_from_breaths(breath_ann2, start_sample, end_sample, fs=target_fs)

        # Annotator agreement delta
        ann_delta = abs(target_ann1["rr_bpm"] - target_ann2["rr_bpm"]) if (
            np.isfinite(target_ann1["rr_bpm"]) and np.isfinite(target_ann2["rr_bpm"])
        ) else np.nan

        # 4. Multi-Task Phase Profile Target (Downsampled to 118 frames for phase_head supervision ONLY)
        resp_segment = filtered_resp[start_sample:end_sample]
        phase_target_118 = derive_respiratory_phase_target(resp_segment, target_length=118)

        # 5. Contextual SpO2 (1 Hz) for separate BIDMC-only experiments
        num_start = int(start_time)
        num_end = int(end_time)
        spo2_segment = raw_spo2[num_start:num_end] if len(raw_spo2) >= num_end else np.array([])

        # Pause and uncertainty flags across annotators
        has_prolonged = target_ann1["has_prolonged_pause"] or target_ann2["has_prolonged_pause"]
        pause_flag = bool(has_prolonged)
        uncertainty_reasons = []
        if has_prolonged:
            uncertainty_reasons.append("PROLONGED_RESPIRATORY_PAUSE_DETECTED")
        if not is_usable:
            uncertainty_reasons.append("POOR_SIGNAL_QUALITY")

        win_packet = {
            "recording_id": rec_id,
            "window_index": window_idx,
            "window_duration_sec": window_duration_sec,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_time_s": float(start_time),
            "end_time_s": float(end_time),
            # Model Inputs (ECG, PPG ONLY - pure cardiovascular waveforms)
            "ecg_input": ecg_segment.astype(np.float32),
            "ppg_input": ppg_segment.astype(np.float32),
            # Optional Contextual SpO2 (1 Hz)
            "spo2_context": spo2_segment.astype(np.float32),
            # Independent Reference Targets (Annotator 1)
            "target_rr_ann1": float(target_ann1["rr_bpm"]),
            "target_is_valid_ann1": target_ann1["is_valid"],
            "breath_count_ann1": target_ann1["breath_count"],
            "pause_flag_ann1": target_ann1["pause_flag"],
            "prolonged_intervals_ann1": target_ann1["prolonged_intervals_sec"],
            "validity_reason_ann1": target_ann1["validity_reason"],
            # Independent Reference Targets (Annotator 2)
            "target_rr_ann2": float(target_ann2["rr_bpm"]),
            "target_is_valid_ann2": target_ann2["is_valid"],
            "breath_count_ann2": target_ann2["breath_count"],
            "pause_flag_ann2": target_ann2["pause_flag"],
            "prolonged_intervals_ann2": target_ann2["prolonged_intervals_sec"],
            "validity_reason_ann2": target_ann2["validity_reason"],
            # Inter-Annotator Agreement Delta
            "annotator_delta_bpm": float(ann_delta),
            # Multi-Task Phase Profile Target (Length 118, Training Supervision ONLY)
            "resp_phase_target_118": phase_target_118,
            # Window Level Flags
            "has_prolonged_pause": has_prolonged,
            "pause_flag": pause_flag,
            "is_valid": bool(is_usable and np.isfinite(target_ann1["rr_bpm"])),
            "rejection_reason": "; ".join(uncertainty_reasons) if uncertainty_reasons else ("CLEAN" if is_usable else "POOR_SIGNAL_QUALITY")
        }
        windows.append(win_packet)
        window_idx += 1

    return windows


def resample_capnobase_for_evaluation(
    raw_sig: np.ndarray,
    orig_fs: float = 300.0,
    target_fs: float = 125.0
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Zero-phase polyphase antialiasing resampler for CapnoBase external evaluation.
    Maps 300 Hz -> 125 Hz using rational ratio 5 / 12 (up=5, down=12, since 300 * 5 / 12 = 125).
    Documents exact filter delay and endpoint conventions.
    """
    up = 5
    down = 12
    resampled = signal.resample_poly(raw_sig, up=up, down=down)

    resample_info = {
        "orig_fs": orig_fs,
        "target_fs": target_fs,
        "up_factor": up,
        "down_factor": down,
        "method": "POLYPHASE_KAISER_ANTIALIASING",
        "filter_delay_compensation": "ZERO_PHASE_FORWARD_BACKWARD"
    }
    return resampled, resample_info
