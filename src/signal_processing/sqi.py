"""
Signal Quality Index (SQI) and Missing Data Assessment Module.
Computes objective, standardized signal quality metrics for ECG, PPG,
and numerical SpO2 time-series to prevent spurious clinical inferences.
"""

from typing import Dict, Any
import numpy as np
from scipy import stats, signal


def detect_missing_and_flatline(
    sig: np.ndarray,
    flatline_threshold_samples: int = 125  # 1 second at 125 Hz
) -> Dict[str, Any]:
    """
    Detects NaN, Infinite, and constant flatline segments in physiological signals.
    """
    if sig is None or len(sig) == 0:
        return {
            "total_samples": 0,
            "nan_count": 0,
            "nan_ratio": 1.0,
            "flatline_samples": 0,
            "flatline_ratio": 1.0,
            "is_usable": False
        }

    n = len(sig)
    nan_mask = np.isnan(sig) | np.isinf(sig)
    nan_count = int(np.sum(nan_mask))
    nan_ratio = nan_count / n

    # Flatline detection on non-nan regions
    valid_sig = np.where(nan_mask, 0.0, sig)
    diffs = np.diff(valid_sig)
    flat_mask = np.abs(diffs) < 1e-6
    # Pad to match original length
    flat_mask = np.concatenate([[flat_mask[0] if len(flat_mask) > 0 else False], flat_mask]) & (~nan_mask)
    flatline_count = int(np.sum(flat_mask))
    flatline_ratio = flatline_count / n

    is_usable = (nan_ratio < 0.20) and (flatline_ratio < 0.20)

    return {
        "total_samples": n,
        "nan_count": nan_count,
        "nan_ratio": float(nan_ratio),
        "flatline_samples": flatline_count,
        "flatline_ratio": float(flatline_ratio),
        "is_usable": bool(is_usable)
    }


def compute_ecg_sqi(
    filtered_ecg: np.ndarray,
    fs: float = 125.0
) -> Dict[str, Any]:
    """
    Computes ECG Signal Quality Indices:
    1. Statistical: Kurtosis (kSQI, clean QRS peaks exhibit high kurtosis > 5)
    2. Statistical: Skewness (sSQI)
    3. Spectral: Relative power in QRS frequency band (5-15 Hz) vs total power
    4. Missing / Flatline indicators
    Returns a dictionary with metrics and composite SQI score in [0.0, 1.0].
    """
    missing_info = detect_missing_and_flatline(filtered_ecg)
    if not missing_info["is_usable"]:
        return {
            **missing_info,
            "kurtosis": 0.0,
            "skewness": 0.0,
            "qrs_power_ratio": 0.0,
            "composite_sqi": 0.0,
            "quality_tier": "UNUSABLE"
        }

    # Extract valid samples for statistical calculations
    valid = filtered_ecg[~np.isnan(filtered_ecg) & ~np.isinf(filtered_ecg)]
    if len(valid) < int(fs * 2):  # Minimum 2 seconds
        return {
            **missing_info,
            "kurtosis": 0.0,
            "skewness": 0.0,
            "qrs_power_ratio": 0.0,
            "composite_sqi": 0.0,
            "quality_tier": "UNUSABLE"
        }

    # 1. Kurtosis (QRS peakedness)
    kurt = float(stats.kurtosis(valid, fisher=True))  # Normal distribution = 0

    # 2. Skewness
    skew = float(stats.skew(valid))

    # 3. Spectral Power in QRS band (5-15 Hz) using Welch periodogram
    freqs, psd = signal.welch(valid, fs=fs, nperseg=min(len(valid), int(fs * 4)))
    total_power = np.sum(psd) + 1e-12
    qrs_mask = (freqs >= 5.0) & (freqs <= 15.0)
    qrs_power = np.sum(psd[qrs_mask])
    qrs_power_ratio = float(qrs_power / total_power)

    # 4. Composite Normalized SQI Score [0, 1]
    # High quality ECG typically has kurtosis > 3, QRS energy ratio > 0.35, low missing ratio
    k_score = np.clip((kurt - 1.0) / 8.0, 0.0, 1.0)
    p_score = np.clip(qrs_power_ratio / 0.60, 0.0, 1.0)
    avail_score = 1.0 - (missing_info["nan_ratio"] + missing_info["flatline_ratio"])

    composite = float(0.40 * k_score + 0.40 * p_score + 0.20 * avail_score)
    composite = float(np.clip(composite, 0.0, 1.0))

    if composite >= 0.70:
        tier = "OPTIMAL"
    elif composite >= 0.50:
        tier = "ACCEPTABLE"
    else:
        tier = "DEGRADED"

    return {
        **missing_info,
        "kurtosis": kurt,
        "skewness": skew,
        "qrs_power_ratio": qrs_power_ratio,
        "composite_sqi": composite,
        "quality_tier": tier
    }


def compute_ppg_sqi(
    filtered_ppg: np.ndarray,
    fs: float = 125.0
) -> Dict[str, Any]:
    """
    Computes PPG Signal Quality Indices:
    1. Morphological: Skewness (clean pulsatile signals exhibit negative/moderate skewness)
    2. Rhythmicity: Zero-crossing rate of first derivative (indicates regular pulse cycles)
    3. Missing / Flatline indicators
    Returns a dictionary with metrics and composite SQI score in [0.0, 1.0].
    """
    missing_info = detect_missing_and_flatline(filtered_ppg)
    if not missing_info["is_usable"]:
        return {
            **missing_info,
            "skewness": 0.0,
            "pulse_regularity": 0.0,
            "composite_sqi": 0.0,
            "quality_tier": "UNUSABLE"
        }

    valid = filtered_ppg[~np.isnan(filtered_ppg) & ~np.isinf(filtered_ppg)]
    if len(valid) < int(fs * 2):
        return {
            **missing_info,
            "skewness": 0.0,
            "pulse_regularity": 0.0,
            "composite_sqi": 0.0,
            "quality_tier": "UNUSABLE"
        }

    # 1. Skewness
    skew = float(stats.skew(valid))

    # 2. Pulse rate rhythmicity via zero-crossings of first derivative
    diff_sig = np.diff(valid)
    zero_crossings = np.where(np.diff(np.sign(diff_sig)))[0]
    duration_s = len(valid) / fs
    # Expected pulse peaks in human resting range (40 to 180 bpm = 0.67 to 3.0 Hz, 2 crossings per cycle)
    est_bpm = (len(zero_crossings) / 2.0 / duration_s) * 60.0
    rhythm_score = 1.0 if (40.0 <= est_bpm <= 180.0) else 0.40

    # 3. Composite score
    skew_score = np.clip(1.0 - abs(skew) / 2.0, 0.0, 1.0)
    avail_score = 1.0 - (missing_info["nan_ratio"] + missing_info["flatline_ratio"])

    composite = float(0.40 * rhythm_score + 0.30 * skew_score + 0.30 * avail_score)
    composite = float(np.clip(composite, 0.0, 1.0))

    if composite >= 0.70:
        tier = "OPTIMAL"
    elif composite >= 0.50:
        tier = "ACCEPTABLE"
    else:
        tier = "DEGRADED"

    return {
        **missing_info,
        "skewness": skew,
        "estimated_pulse_bpm": float(est_bpm),
        "composite_sqi": composite,
        "quality_tier": tier
    }


def compute_spo2_quality(
    raw_spo2: np.ndarray,
    fs: float = 1.0
) -> Dict[str, Any]:
    """
    Computes Quality & Integrity metrics for 1 Hz SpO2 numerical time-series:
    1. Missing / NaN counts and ratio
    2. Physiological validity: [70%, 100%]
    3. Physiological rate of change (|ΔSpO2| <= 4% / sec)
    """
    if raw_spo2 is None or len(raw_spo2) == 0:
        return {
            "total_samples": 0,
            "nan_count": 0,
            "nan_ratio": 1.0,
            "valid_samples_ratio": 0.0,
            "physiologic_range_ratio": 0.0,
            "abrupt_drop_count": 0,
            "quality_tier": "UNUSABLE"
        }

    n = len(raw_spo2)
    nan_mask = np.isnan(raw_spo2) | np.isinf(raw_spo2)
    nan_count = int(np.sum(nan_mask))
    nan_ratio = nan_count / n

    valid_vals = raw_spo2[~nan_mask]
    if len(valid_vals) == 0:
        return {
            "total_samples": n,
            "nan_count": nan_count,
            "nan_ratio": 1.0,
            "valid_samples_ratio": 0.0,
            "physiologic_range_ratio": 0.0,
            "abrupt_drop_count": 0,
            "quality_tier": "UNUSABLE"
        }

    # Range check (70% - 100%)
    in_range_mask = (valid_vals >= 70.0) & (valid_vals <= 100.0)
    range_ratio = float(np.sum(in_range_mask) / len(valid_vals))

    # Delta / artifact check (rate of change > 4% in 1 sec is an artifact)
    deltas = np.abs(np.diff(valid_vals))
    abrupt_drops = int(np.sum(deltas > 4.0))

    valid_ratio = float((len(valid_vals) / n) * range_ratio)

    if valid_ratio >= 0.85:
        tier = "RELIABLE"
    elif valid_ratio >= 0.50:
        tier = "INTERMITTENT"
    else:
        tier = "DROPOUT_OR_UNRELIABLE"

    return {
        "total_samples": n,
        "nan_count": nan_count,
        "nan_ratio": float(nan_ratio),
        "valid_samples_ratio": valid_ratio,
        "physiologic_range_ratio": range_ratio,
        "abrupt_drop_count": abrupt_drops,
        "min_spo2": float(np.min(valid_vals)),
        "max_spo2": float(np.max(valid_vals)),
        "median_spo2": float(np.median(valid_vals)),
        "quality_tier": tier
    }
