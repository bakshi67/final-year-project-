"""
Test Suite for Signal Acquisition, Processing, and Quality Indexing.
Verifies:
1. Successful recording loading
2. Channel identification (ECG, PPG, SpO2)
3. Sampling frequency verification (125 Hz vs 1 Hz)
4. Missing-data and flatline detection
5. Signal length and timestamp consistency
6. Filtering output validity
7. Preservation of original raw data
8. Processed serialization integrity
"""

import sys
import os
import json
from pathlib import Path
import pytest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acquisition.bidmc_loader import BIDMCLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg, interpolate_nans_1d
from src.signal_processing.sqi import (
    detect_missing_and_flatline,
    compute_ecg_sqi,
    compute_ppg_sqi,
    compute_spo2_quality
)
from src.signal_processing.pipeline import BIDMCPipeline
from config.settings import settings


@pytest.fixture(scope="module")
def loader():
    return BIDMCLoader()


@pytest.fixture(scope="module")
def rec_bidmc01(loader):
    return loader.load_recording("bidmc01")


def test_successful_recording_loading(rec_bidmc01):
    """Test 1: Recording loads without errors and contains all expected dictionary keys."""
    assert rec_bidmc01 is not None
    assert rec_bidmc01["recording_id"] == "bidmc01"
    required_keys = [
        "waveform_fs", "time_waveforms_s", "raw_ecg", "ecg_lead_name",
        "raw_ppg", "ppg_channel_name", "numerics_fs", "time_numerics_s",
        "raw_spo2", "breath_annotation_samples"
    ]
    for key in required_keys:
        assert key in rec_bidmc01, f"Missing key in data packet: {key}"


def test_channel_identification(rec_bidmc01):
    """Test 2: Proper channel names identified (ECG lead, PPG PLETH, SpO2)."""
    assert rec_bidmc01["ppg_channel_name"] == "PLETH"
    assert rec_bidmc01["ecg_lead_name"] in ["II", "V", "AVR", "I"]
    assert rec_bidmc01["raw_spo2"] is not None


def test_sampling_frequency_verification(rec_bidmc01):
    """Test 3: Waveforms sampled at 125 Hz and numerics at 1 Hz."""
    assert rec_bidmc01["waveform_fs"] == 125.0
    assert rec_bidmc01["numerics_fs"] == 1.0


def test_signal_length_and_timestamp_consistency(rec_bidmc01):
    """Test 4: Signal arrays match timestamp arrays exactly in length and duration."""
    wf_len = len(rec_bidmc01["time_waveforms_s"])
    assert len(rec_bidmc01["raw_ecg"]) == wf_len
    assert len(rec_bidmc01["raw_ppg"]) == wf_len
    assert wf_len == 60001
    assert pytest.approx(rec_bidmc01["time_waveforms_s"][-1], 0.01) == 480.0

    num_len = len(rec_bidmc01["time_numerics_s"])
    assert len(rec_bidmc01["raw_spo2"]) == num_len
    assert num_len == 481
    assert pytest.approx(rec_bidmc01["time_numerics_s"][-1], 0.01) == 480.0


def test_preservation_of_original_data(rec_bidmc01):
    """Test 5: Original raw signal is preserved untouched and returned unaltered."""
    original_ecg = rec_bidmc01["raw_ecg"].copy()
    original_ppg = rec_bidmc01["raw_ppg"].copy()

    filtered_ecg, preserved_ecg = filter_ecg(original_ecg, fs=125.0)
    filtered_ppg, preserved_ppg = filter_ppg(original_ppg, fs=125.0)

    # Verify input arrays were not modified in place
    np.testing.assert_array_equal(original_ecg, rec_bidmc01["raw_ecg"])
    np.testing.assert_array_equal(original_ppg, rec_bidmc01["raw_ppg"])

    # Verify preserved arrays are bit-for-bit identical to originals
    np.testing.assert_array_equal(preserved_ecg, original_ecg)
    np.testing.assert_array_equal(preserved_ppg, original_ppg)

    # Verify filtered arrays are distinct from raw (filtering actually altered noise)
    assert not np.array_equal(filtered_ecg, original_ecg)
    assert not np.array_equal(filtered_ppg, original_ppg)


def test_filtering_output_validity(rec_bidmc01):
    """Test 6: Filtered signals have expected length, finite values, and reduced DC baseline drift."""
    filtered_ecg, _ = filter_ecg(rec_bidmc01["raw_ecg"], fs=125.0)
    filtered_ppg, _ = filter_ppg(rec_bidmc01["raw_ppg"], fs=125.0)

    assert len(filtered_ecg) == len(rec_bidmc01["raw_ecg"])
    assert len(filtered_ppg) == len(rec_bidmc01["raw_ppg"])

    # Baseline wander attenuation: mean of bandpassed signal should be close to 0
    assert abs(np.nanmean(filtered_ecg)) < 0.10
    assert abs(np.nanmean(filtered_ppg)) < 0.10

    # Ensure no unexpected NaNs were introduced
    assert np.isnan(filtered_ecg).sum() == np.isnan(rec_bidmc01["raw_ecg"]).sum()


def test_missing_data_and_quality_detection():
    """Test 7: Missing data, flatline, and SQI correctly identify anomalies."""
    # Synthetic signal with 20% NaNs and 20% flatline
    synthetic = np.sin(np.linspace(0, 20 * np.pi, 1000))
    synthetic[100:300] = np.nan
    synthetic[500:700] = 1.0  # Constant flatline

    metrics = detect_missing_and_flatline(synthetic)
    assert metrics["nan_count"] == 200
    assert metrics["nan_ratio"] == 0.20
    assert metrics["flatline_samples"] >= 199
    assert metrics["is_usable"] is False

    # Real clinical dropout check on bidmc19
    loader = BIDMCLoader()
    rec19 = loader.load_recording("bidmc19")
    spo2_q = compute_spo2_quality(rec19["raw_spo2"])
    assert spo2_q["quality_tier"] == "DROPOUT_OR_UNRELIABLE"
    assert spo2_q["nan_count"] > 0 or spo2_q["median_spo2"] == 0.0


def test_pipeline_serialization():
    """Test 8: Pipeline processes recording and produces readable .npz file."""
    pipeline = BIDMCPipeline()
    result = pipeline.process_recording("bidmc01")
    npz_path = Path(result["output_path"])
    assert npz_path.exists()

    # Load back npz and verify arrays and metadata
    with np.load(npz_path, allow_pickle=True) as data:
        assert "raw_ecg" in data
        assert "filtered_ecg" in data
        assert "raw_ppg" in data
        assert "filtered_ppg" in data
        assert "raw_spo2" in data
        assert "metadata_json" in data
        meta = json.loads(str(data["metadata_json"]))
        assert meta["recording_id"] == "bidmc01"
        assert meta["waveform_fs"] == 125.0
        assert meta["numerics_fs"] == 1.0
        assert "ecg_sqi" in meta
        assert "ppg_sqi" in meta
