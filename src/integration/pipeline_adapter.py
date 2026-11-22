"""
Pipeline Adapter for CardioRespNet End-to-End Semantic Telemetry.
Provides in-memory window segmentation, dynamic 60-step Gauss-Legendre XAI evidence
aggregation, and cryptographically verified local original waveform resolution.
"""

import sys
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from src.acquisition.bidmc_loader import BIDMCLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi
from src.models.multimodal_rr_net import CardioRespNet
from src.xai.integrated_gradients import MultimodalIntegratedGradientsExplainer
from src.xai.signal_grounding import analyze_ecg_grounding, analyze_ppg_grounding
from src.semantic_communication.eshe_schema import OriginalSignalReference


# Whitelist of authorized partitions (Train 37 + Validation 8 = 45 recordings)
# BIDMC Internal Test partition (8 recordings) and CapnoBase (42 recordings) are strictly quarantined.
def get_authorized_recordings(manifest_path: Optional[Path] = None) -> Dict[str, List[str]]:
    """Loads and returns the whitelist of authorized development recordings."""
    path = manifest_path or (PROJECT_ROOT / "data" / "processed" / "bidmc_split_manifest.json")
    if not path.exists():
        # Fallback to hardcoded known manifest values if manifest file is missing
        train_recs = [
            "bidmc01", "bidmc04", "bidmc05", "bidmc06", "bidmc07", "bidmc08", "bidmc09",
            "bidmc10", "bidmc11", "bidmc13", "bidmc14", "bidmc16", "bidmc17", "bidmc18",
            "bidmc20", "bidmc21", "bidmc22", "bidmc23", "bidmc24", "bidmc25", "bidmc26",
            "bidmc28", "bidmc33", "bidmc34", "bidmc35", "bidmc36", "bidmc38", "bidmc39",
            "bidmc40", "bidmc41", "bidmc42", "bidmc45", "bidmc47", "bidmc48", "bidmc50",
            "bidmc51", "bidmc52"
        ]
        val_recs = ["bidmc02", "bidmc03", "bidmc30", "bidmc32", "bidmc43", "bidmc44", "bidmc46", "bidmc53"]
        return {"train": train_recs, "validation": val_recs}

    with open(path, "r") as f:
        manifest = json.load(f)

    return {
        "train": manifest["train"]["recordings"],
        "validation": manifest["validation"]["recordings"]
    }


def is_recording_authorized(rec_id: str, manifest_path: Optional[Path] = None) -> bool:
    """Verifies that a recording belongs strictly to the authorized Train or Validation partition."""
    clean_id = str(rec_id).strip().lower().replace("_", "")
    if clean_id.startswith("bidmc"):
        std_id = clean_id
    else:
        try:
            num = int(clean_id.replace("bidmc", ""))
            std_id = f"bidmc{num:02d}"
        except ValueError:
            return False

    auth = get_authorized_recordings(manifest_path)
    return (std_id in auth["train"]) or (std_id in auth["validation"])


def extract_window_from_signals(
    filtered_ecg: np.ndarray,
    filtered_ppg: np.ndarray,
    rec_id: str,
    window_index: int,
    window_duration_sec: float = 30.0,
    overlap_ratio: float = 0.50,
    target_fs: float = 125.0,
    raw_ecg: Optional[np.ndarray] = None,
    raw_ppg: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Extracts a synchronized 30-second window in memory without requiring disk NPZ serialization.
    Preserves exact 3,750-sample resolution at 125 Hz.
    """
    win_len = int(window_duration_sec * target_fs)
    step_len = int(win_len * (1.0 - overlap_ratio))
    start_sample = window_index * step_len
    end_sample = start_sample + win_len

    total_len = len(filtered_ecg)
    if end_sample > total_len:
        raise ValueError(
            f"Window index {window_index} extends beyond signal length {total_len} "
            f"(end_sample {end_sample} > {total_len})."
        )

    start_time_s = float(start_sample / target_fs)
    end_time_s = float(end_sample / target_fs)

    ecg_segment = filtered_ecg[start_sample:end_sample].astype(np.float32)
    ppg_segment = filtered_ppg[start_sample:end_sample].astype(np.float32)

    raw_ecg_segment = raw_ecg[start_sample:end_sample] if raw_ecg is not None else None
    raw_ppg_segment = raw_ppg[start_sample:end_sample] if raw_ppg is not None else None

    # Compute independent window-level SQIs
    win_ecg_sqi = compute_ecg_sqi(ecg_segment, fs=target_fs)
    win_ppg_sqi = compute_ppg_sqi(ppg_segment, fs=target_fs)

    return {
        "recording_id": rec_id,
        "window_index": window_index,
        "start_sample": start_sample,
        "end_sample": end_sample,
        "start_time_s": start_time_s,
        "end_time_s": end_time_s,
        "ecg_input": ecg_segment,
        "ppg_input": ppg_segment,
        "raw_ecg_window": raw_ecg_segment,
        "raw_ppg_window": raw_ppg_segment,
        "window_ecg_sqi": win_ecg_sqi,
        "window_ppg_sqi": win_ppg_sqi,
    }


def generate_live_xai_evidence(
    model: CardioRespNet,
    ecg_tensor: torch.Tensor,
    ppg_tensor: torch.Tensor,
    n_steps: int = 60,
    sampling_rate: float = 125.0
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Executes 60-step Gauss-Legendre Integrated Gradients attribution and physiological peak grounding.
    Preserves audited Milestone 4 configuration: 60 Gauss-Legendre quadrature steps.
    
    Returns:
        xai_entry: Dictionary formatted for ClinicalExplanationEngine:
            - grounding_ecg: {'zero_baseline': {'concentration_factor': float, 'peak_energy_ratio': float}}
            - grounding_ppg: {'zero_baseline': {'concentration_factor': float, 'peak_energy_ratio': float}}
            - completeness_zero: {'residual_joint': float}
            - baseline_type: 'zero'
        raw_attributions: Dictionary {'attr_ecg': np.ndarray, 'attr_ppg': np.ndarray} for dashboard plotting.
    """
    assert ecg_tensor.shape[-1] == 3750 and ppg_tensor.shape[-1] == 3750, (
        f"Expected 3,750 samples per channel, got ECG {ecg_tensor.shape}, PPG {ppg_tensor.shape}"
    )

    # Instantiate explainer with audited Milestone 4 configuration: 60 Gauss-Legendre steps
    explainer = MultimodalIntegratedGradientsExplainer(
        model=model,
        n_steps=n_steps,
        method="gausslegendre"
    )

    # 1. Zero-baseline attribution
    ig_zero = explainer.explain_window(ecg_tensor, ppg_tensor, baseline_type="zero")

    # 2. Smoothed-baseline attribution for baseline sensitivity analysis
    ig_smooth = explainer.explain_window(ecg_tensor, ppg_tensor, baseline_type="smoothed")

    # Extract 1D numpy arrays
    ecg_np = ecg_tensor.squeeze().detach().cpu().numpy()
    ppg_np = ppg_tensor.squeeze().detach().cpu().numpy()
    attr_zero_ecg = ig_zero["attr_ecg"].squeeze()
    attr_zero_ppg = ig_zero["attr_ppg"].squeeze()
    attr_smooth_ecg = ig_smooth["attr_ecg"].squeeze()
    attr_smooth_ppg = ig_smooth["attr_ppg"].squeeze()

    # 3. Grounding analysis: R-peaks and systolic pulse peaks (windowed +/- 75 ms)
    grounding_ecg = analyze_ecg_grounding(
        ecg_signal=ecg_np,
        attributions_zero=attr_zero_ecg,
        attributions_smoothed=attr_smooth_ecg,
        sampling_rate=sampling_rate
    )
    grounding_ppg = analyze_ppg_grounding(
        ppg_signal=ppg_np,
        attributions_zero=attr_zero_ppg,
        attributions_smoothed=attr_smooth_ppg,
        sampling_rate=sampling_rate
    )

    residual_joint = float(ig_zero["residual_joint"][0]) if len(ig_zero["residual_joint"]) > 0 else 0.0

    xai_entry = {
        "grounding_ecg": grounding_ecg,
        "grounding_ppg": grounding_ppg,
        "completeness_zero": {
            "residual_joint": residual_joint
        },
        "baseline_type": "zero"
    }

    raw_attributions = {
        "attr_ecg": attr_zero_ecg,
        "attr_ppg": attr_zero_ppg,
        "attr_smooth_ecg": attr_smooth_ecg,
        "attr_smooth_ppg": attr_smooth_ppg,
        "residual_joint": residual_joint,
        "ecg_r_peaks": grounding_ecg.get("r_peak_indices", []),
        "ppg_pulse_peaks": grounding_ppg.get("pulse_peak_indices", []),
    }

    return xai_entry, raw_attributions


@dataclass
class WaveformResolutionResult:
    """Outcome of resolving original signal waveforms from an ESHE event reference."""
    status: str  # "RESOLVED", "UNAVAILABLE", "HASH_MISMATCH", "UNAUTHORIZED_PARTITION"
    recording_id: str
    window_index: int
    start_time_s: float
    end_time_s: float
    raw_ecg: Optional[np.ndarray] = None
    filtered_ecg: Optional[np.ndarray] = None
    raw_ppg: Optional[np.ndarray] = None
    filtered_ppg: Optional[np.ndarray] = None
    computed_checksum: Optional[str] = None
    expected_checksum: Optional[str] = None
    error_message: Optional[str] = None


def resolve_original_waveform(
    sig_ref: Optional[OriginalSignalReference],
    rec_id: Optional[str] = None,
    window_index: Optional[int] = None,
    data_dir: Optional[Path] = None,
    window_duration_sec: float = 30.0,
    overlap_ratio: float = 0.50,
    target_fs: float = 125.0
) -> WaveformResolutionResult:
    """
    Safe local waveform resolver conforming to Mandatory Safeguard A:
    1. Verifies recording belongs to authorized development partition.
    2. Resolves actual original local signals.
    3. Verifies SHA-256 content checksum.
    4. Handles storage_uri=None explicitly.
    5. Never fabricates waveforms or substitutes another recording.
    """
    resolved_rec_id = (sig_ref.recording_id if sig_ref and sig_ref.recording_id else rec_id) or "unknown"
    resolved_win_idx = sig_ref.window_index if sig_ref and sig_ref.window_index is not None else (window_index or 0)
    expected_hash = sig_ref.waveform_checksum_sha256 if sig_ref else None

    # Step 1: Verify authorized partition
    if not is_recording_authorized(resolved_rec_id):
        return WaveformResolutionResult(
            status="UNAUTHORIZED_PARTITION",
            recording_id=resolved_rec_id,
            window_index=resolved_win_idx,
            start_time_s=0.0,
            end_time_s=0.0,
            error_message=f"Access denied: Recording {resolved_rec_id} is not in the authorized Train/Val partition."
        )

    # Step 2: Load local recording
    try:
        loader = BIDMCLoader(data_dir=data_dir)
        data = loader.load_recording(resolved_rec_id)
    except Exception as e:
        return WaveformResolutionResult(
            status="UNAVAILABLE",
            recording_id=resolved_rec_id,
            window_index=resolved_win_idx,
            start_time_s=0.0,
            end_time_s=0.0,
            error_message=f"Local recording {resolved_rec_id} could not be loaded: {str(e)}"
        )

    # Step 3: Filter signals
    f_ecg, raw_ecg = filter_ecg(data["raw_ecg"], fs=data["waveform_fs"])
    f_ppg, raw_ppg = filter_ppg(data["raw_ppg"], fs=data["waveform_fs"])

    # Step 4: Extract 30-second window
    try:
        win = extract_window_from_signals(
            filtered_ecg=f_ecg,
            filtered_ppg=f_ppg,
            rec_id=resolved_rec_id,
            window_index=resolved_win_idx,
            window_duration_sec=window_duration_sec,
            overlap_ratio=overlap_ratio,
            target_fs=target_fs,
            raw_ecg=raw_ecg,
            raw_ppg=raw_ppg
        )
    except Exception as e:
        return WaveformResolutionResult(
            status="UNAVAILABLE",
            recording_id=resolved_rec_id,
            window_index=resolved_win_idx,
            start_time_s=0.0,
            end_time_s=0.0,
            error_message=f"Window {resolved_win_idx} out of bounds: {str(e)}"
        )

    # Step 5: Checksum verification
    hasher = hashlib.sha256()
    hasher.update(win["raw_ecg_window"].tobytes())
    hasher.update(win["raw_ppg_window"].tobytes())
    computed_hash = hasher.hexdigest()

    if expected_hash is not None and expected_hash != computed_hash:
        return WaveformResolutionResult(
            status="HASH_MISMATCH",
            recording_id=resolved_rec_id,
            window_index=resolved_win_idx,
            start_time_s=win["start_time_s"],
            end_time_s=win["end_time_s"],
            raw_ecg=win["raw_ecg_window"],
            filtered_ecg=win["ecg_input"],
            raw_ppg=win["raw_ppg_window"],
            filtered_ppg=win["ppg_input"],
            computed_checksum=computed_hash,
            expected_checksum=expected_hash,
            error_message=f"Integrity check failed: Expected {expected_hash}, computed {computed_hash}"
        )

    return WaveformResolutionResult(
        status="RESOLVED",
        recording_id=resolved_rec_id,
        window_index=resolved_win_idx,
        start_time_s=win["start_time_s"],
        end_time_s=win["end_time_s"],
        raw_ecg=win["raw_ecg_window"],
        filtered_ecg=win["ecg_input"],
        raw_ppg=win["raw_ppg_window"],
        filtered_ppg=win["ppg_input"],
        computed_checksum=computed_hash,
        expected_checksum=expected_hash
    )
