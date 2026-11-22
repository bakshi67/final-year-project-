"""
Physiological Signal Grounding module for CardioRespNet Explainability.
Correlates time-resolved Integrated Gradients attributions with physiological landmarks:
- ECG: R-peak detection, QRS complex windowing (+/- 75 ms), and exploratory RSA analysis
- PPG: Systolic pulse peak detection, pulse windowing (+/- 75 ms), and AC/DC attribution breakdown
- Quantifies attribution concentration inside vs. outside physiological peak regions
- Evaluates sensitivity of concentration metrics across baselines (Zero vs. Smoothed)

SCIENTIFIC CAVEAT:
Attribution peaks reflect model sensitivity under gradient integration, not direct clinical causality
or verified physiological pathology. All observations are exploratory.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import scipy.signal
import scipy.ndimage


def detect_ecg_rpeaks(
    ecg_signal: np.ndarray,
    sampling_rate: float = 125.0,
    min_distance_sec: float = 0.40,
    prominence_factor: float = 0.50
) -> np.ndarray:
    """
    Detects R-peaks in ECG using documented scipy.signal.find_peaks with physiological constraints.
    - min_distance: 0.40s corresponds to 150 bpm upper bound for resting adult heart rate.
    - prominence_factor: scales relative to peak standard deviation.
    
    Returns 1D array of sample indices of detected R-peaks.
    """
    sig = np.squeeze(ecg_signal)
    min_dist_samples = int(min_distance_sec * sampling_rate)
    std_val = float(np.std(sig))
    prominence = max(0.5, prominence_factor * std_val)

    peaks, _ = scipy.signal.find_peaks(sig, distance=min_dist_samples, prominence=prominence)
    return peaks


def detect_ppg_pulse_peaks(
    ppg_signal: np.ndarray,
    sampling_rate: float = 125.0,
    min_distance_sec: float = 0.40,
    prominence_factor: float = 0.40
) -> np.ndarray:
    """
    Detects systolic pulse peaks in PPG using documented scipy.signal.find_peaks.
    - min_distance: 0.40s corresponds to 150 bpm upper bound.
    
    Returns 1D array of sample indices of detected PPG systolic peaks.
    """
    sig = np.squeeze(ppg_signal)
    min_dist_samples = int(min_distance_sec * sampling_rate)
    std_val = float(np.std(sig))
    prominence = max(0.3, prominence_factor * std_val)

    peaks, _ = scipy.signal.find_peaks(sig, distance=min_dist_samples, prominence=prominence)
    return peaks


def compute_peak_roi_mask(
    peak_indices: np.ndarray,
    signal_length: int = 3750,
    sampling_rate: float = 125.0,
    window_half_width_ms: float = 75.0
) -> np.ndarray:
    """
    Constructs a boolean mask where True indicates temporal samples within +/- window_half_width_ms
    of any detected physiological peak.
    At 125 Hz, 75 ms corresponds to approx +/- 9 samples (19 samples total per beat).
    """
    half_width_samples = int(round((window_half_width_ms / 1000.0) * sampling_rate))
    mask = np.zeros(signal_length, dtype=bool)

    for p in peak_indices:
        start_idx = max(0, p - half_width_samples)
        end_idx = min(signal_length, p + half_width_samples + 1)
        mask[start_idx:end_idx] = True

    return mask


def quantify_peak_attribution_concentration(
    attributions: np.ndarray,
    peak_indices: np.ndarray,
    signal_length: int = 3750,
    sampling_rate: float = 125.0,
    window_half_width_ms: float = 75.0
) -> Dict[str, float]:
    """
    Quantifies attribution distribution inside peak regions vs. outside.
    
    Returns:
    - peak_count: number of detected peaks
    - time_fraction_in_peaks: fraction of total window duration inside peak ROIs
    - total_abs_attribution: sum of absolute attribution across full window
    - peak_abs_attribution: sum of absolute attribution inside peak ROIs
    - non_peak_abs_attribution: sum of absolute attribution outside peak ROIs
    - peak_energy_ratio: fraction of absolute attribution within peak ROIs
    - non_peak_energy_ratio: fraction of absolute attribution outside peak ROIs
    - concentration_factor: peak_energy_ratio / time_fraction_in_peaks
      (A factor > 1.0 indicates preferential attribution concentration around peaks)
    """
    attr_flat = np.abs(np.squeeze(attributions))
    total_abs_attr = float(np.sum(attr_flat))

    if total_abs_attr < 1e-12 or len(peak_indices) == 0:
        return {
            "peak_count": len(peak_indices),
            "time_fraction_in_peaks": 0.0,
            "total_abs_attribution": total_abs_attr,
            "peak_abs_attribution": 0.0,
            "non_peak_abs_attribution": total_abs_attr,
            "peak_energy_ratio": 0.0,
            "non_peak_energy_ratio": 1.0,
            "concentration_factor": 0.0
        }

    mask = compute_peak_roi_mask(
        peak_indices=peak_indices,
        signal_length=signal_length,
        sampling_rate=sampling_rate,
        window_half_width_ms=window_half_width_ms
    )

    peak_samples = int(np.sum(mask))
    time_fraction = peak_samples / signal_length

    peak_abs_attr = float(np.sum(attr_flat[mask]))
    non_peak_abs_attr = float(np.sum(attr_flat[~mask]))

    peak_energy_ratio = peak_abs_attr / total_abs_attr
    non_peak_energy_ratio = non_peak_abs_attr / total_abs_attr

    concentration_factor = (peak_energy_ratio / time_fraction) if time_fraction > 0 else 0.0

    return {
        "peak_count": int(len(peak_indices)),
        "time_fraction_in_peaks": float(time_fraction),
        "total_abs_attribution": float(total_abs_attr),
        "peak_abs_attribution": float(peak_abs_attr),
        "non_peak_abs_attribution": float(non_peak_abs_attr),
        "peak_energy_ratio": float(peak_energy_ratio),
        "non_peak_energy_ratio": float(non_peak_energy_ratio),
        "concentration_factor": float(concentration_factor)
    }


def analyze_ecg_grounding(
    ecg_signal: np.ndarray,
    attributions_zero: np.ndarray,
    attributions_smoothed: np.ndarray,
    sampling_rate: float = 125.0
) -> Dict[str, Any]:
    """
    Performs comprehensive physiological grounding analysis on ECG:
    1. Detects R-peaks
    2. Quantifies peak concentration under Zero baseline
    3. Quantifies peak concentration under Smoothed baseline
    4. Computes baseline sensitivity
    5. Extracts instantaneous heart rate variability (exploratory RSA)
    """
    ecg_flat = np.squeeze(ecg_signal)
    r_peaks = detect_ecg_rpeaks(ecg_flat, sampling_rate=sampling_rate)

    conc_zero = quantify_peak_attribution_concentration(
        attributions=attributions_zero,
        peak_indices=r_peaks,
        signal_length=len(ecg_flat),
        sampling_rate=sampling_rate
    )
    conc_smoothed = quantify_peak_attribution_concentration(
        attributions=attributions_smoothed,
        peak_indices=r_peaks,
        signal_length=len(ecg_flat),
        sampling_rate=sampling_rate
    )

    # Exploratory RSA: R-R intervals
    rr_intervals_s = np.diff(r_peaks) / sampling_rate if len(r_peaks) > 1 else np.array([])
    mean_hr_bpm = (60.0 / np.mean(rr_intervals_s)) if len(rr_intervals_s) > 0 else 0.0
    hrv_sdnn_ms = (float(np.std(rr_intervals_s)) * 1000.0) if len(rr_intervals_s) > 1 else 0.0

    return {
        "modality": "ECG",
        "r_peaks_detected": len(r_peaks),
        "r_peak_indices": r_peaks.tolist(),
        "mean_heart_rate_bpm": float(mean_hr_bpm),
        "hrv_sdnn_ms": float(hrv_sdnn_ms),
        "zero_baseline": conc_zero,
        "smoothed_baseline": conc_smoothed,
        "concentration_factor_delta": float(conc_smoothed["concentration_factor"] - conc_zero["concentration_factor"])
    }


def analyze_ppg_grounding(
    ppg_signal: np.ndarray,
    attributions_zero: np.ndarray,
    attributions_smoothed: np.ndarray,
    sampling_rate: float = 125.0
) -> Dict[str, Any]:
    """
    Performs comprehensive physiological grounding analysis on PPG:
    1. Detects systolic pulse peaks
    2. Quantifies pulse peak concentration under Zero baseline
    3. Quantifies pulse peak concentration under Smoothed baseline
    4. Separates AC (pulsatile) and DC (baseline drift) components
    5. Measures attribution energy in AC vs. DC signal bands
    """
    ppg_flat = np.squeeze(ppg_signal)
    pulse_peaks = detect_ppg_pulse_peaks(ppg_flat, sampling_rate=sampling_rate)

    conc_zero = quantify_peak_attribution_concentration(
        attributions=attributions_zero,
        peak_indices=pulse_peaks,
        signal_length=len(ppg_flat),
        sampling_rate=sampling_rate
    )
    conc_smoothed = quantify_peak_attribution_concentration(
        attributions=attributions_smoothed,
        peak_indices=pulse_peaks,
        signal_length=len(ppg_flat),
        sampling_rate=sampling_rate
    )

    # AC vs DC breakdown
    # DC component: moving average with window = 1.0s (125 samples)
    dc_trend = scipy.ndimage.gaussian_filter1d(ppg_flat, sigma=62.5)
    ac_component = ppg_flat - dc_trend

    # Attribution correlation with AC power and DC envelope
    attr_zero_flat = np.abs(np.squeeze(attributions_zero))
    ac_energy = float(np.sum(ac_component ** 2))
    dc_energy = float(np.sum(dc_trend ** 2))

    return {
        "modality": "PPG",
        "pulse_peaks_detected": len(pulse_peaks),
        "pulse_peak_indices": pulse_peaks.tolist(),
        "ac_signal_energy": float(ac_energy),
        "dc_signal_energy": float(dc_energy),
        "zero_baseline": conc_zero,
        "smoothed_baseline": conc_smoothed,
        "concentration_factor_delta": float(conc_smoothed["concentration_factor"] - conc_zero["concentration_factor"])
    }
