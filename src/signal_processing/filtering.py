"""
Physiological Signal Filtering Module.
Applies zero-phase forward-backward Butterworth and notch filters
to ECG and PPG waveforms. Preserves original raw data alongside filtered outputs.
"""

from typing import Tuple, Optional
import numpy as np
from scipy import signal

from config.settings import settings


def interpolate_nans_1d(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolates small NaN gaps in 1D arrays for continuous digital filtering.
    Returns the interpolated array and the boolean mask of originally missing values.
    """
    missing_mask = np.isnan(arr) | np.isinf(arr)
    if not np.any(missing_mask):
        return arr.copy(), missing_mask

    cleaned = arr.copy()
    valid_idx = np.where(~missing_mask)[0]
    if len(valid_idx) == 0:
        # All NaN array
        return np.zeros_like(arr), missing_mask

    invalid_idx = np.where(missing_mask)[0]
    cleaned[invalid_idx] = np.interp(invalid_idx, valid_idx, cleaned[valid_idx])
    return cleaned, missing_mask


def filter_ecg(
    raw_ecg: np.ndarray,
    fs: float = 125.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 3,
    notch_freq: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filters raw ECG signal using a zero-phase forward-backward Butterworth bandpass
    filter (0.5 - 40.0 Hz).
    Note: At fs=125 Hz with highcut=40.0 Hz, 50 Hz powerline hum is already attenuated
    by -35.3 dB in the stopband, rendering a secondary notch filter redundant.
    Notch filtering is only applied if explicitly requested and highcut >= notch_freq.
    Preserves raw data; returns (filtered_ecg, raw_ecg).
    """
    if raw_ecg is None or len(raw_ecg) == 0:
        raise ValueError("ECG signal array is empty or None.")

    # Interpolate missing values for filtering
    clean_input, missing_mask = interpolate_nans_1d(raw_ecg)

    # 1. Zero-phase Butterworth Bandpass
    nyquist = 0.5 * fs
    low = max(0.01, lowcut / nyquist)
    high = min(0.99, highcut / nyquist)
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, clean_input)

    # 2. Notch Filter (only if explicitly requested and within passband/transition)
    if notch_freq is not None and notch_freq < nyquist and highcut >= notch_freq:
        w0 = notch_freq / nyquist
        q = 30.0  # Quality factor
        b_notch, a_notch = signal.iirnotch(w0, q)
        filtered = signal.filtfilt(b_notch, a_notch, filtered)

    # Re-apply missing mask where original data was absent
    filtered[missing_mask] = np.nan
    return filtered, raw_ecg.copy()


def filter_ppg(
    raw_ppg: np.ndarray,
    fs: float = 125.0,
    lowcut: float = 0.5,
    highcut: float = 8.0,
    order: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filters raw PPG signal using a zero-phase forward-backward Butterworth bandpass
    filter (0.5 - 8.0 Hz) to eliminate baseline drift and high-frequency motion noise
    while preserving arterial pulse morphology.
    Preserves raw data; returns (filtered_ppg, raw_ppg).
    """
    if raw_ppg is None or len(raw_ppg) == 0:
        raise ValueError("PPG signal array is empty or None.")

    clean_input, missing_mask = interpolate_nans_1d(raw_ppg)

    nyquist = 0.5 * fs
    low = max(0.01, lowcut / nyquist)
    high = min(0.99, highcut / nyquist)
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, clean_input)

    filtered[missing_mask] = np.nan
    return filtered, raw_ppg.copy()
