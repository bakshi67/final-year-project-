"""
Test Suite for CapnoBase Acquisition, Loader, and Benchmark Isolation.
Verifies:
1. Successful case loading (0009_8min)
2. Sampling frequency verification (300.0 Hz)
3. Signal channels (PPG, ECG, CO2)
4. Expert breath and pulse annotations
5. Zero-phase filtering at 300 Hz
6. External benchmark isolation constraint enforcement
7. Physical directory separation from BIDMC
"""

import sys
import json
from pathlib import Path
import pytest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acquisition.capnobase_loader import CapnoBaseLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.capnobase_pipeline import CapnoBasePipeline
from config.settings import settings


@pytest.fixture(scope="module")
def capno_loader():
    return CapnoBaseLoader()


@pytest.fixture(scope="module")
def sample_case(capno_loader):
    return capno_loader.load_case("0009_8min")


def test_capnobase_case_loading(sample_case):
    """Test 1: Case loads successfully with all required dictionary fields."""
    assert sample_case is not None
    assert sample_case["case_id"] == "0009_8min"
    required_keys = [
        "fs_hz", "time_s", "raw_ppg", "raw_ecg", "raw_co2",
        "expert_breath_samples", "expert_pulse_peak_samples",
        "expert_r_peak_samples", "ventilation_mode", "benchmark_constraint"
    ]
    for k in required_keys:
        assert k in sample_case, f"Missing key in CapnoBase case: {k}"


def test_capnobase_sampling_frequency(sample_case):
    """Test 2: Sampling frequency is verified at 300.0 Hz."""
    assert sample_case["fs_hz"] == 300.0
    # 8 minutes inclusive endpoints at 300 Hz = 480 s * 300 + 1 = 144,001 samples
    assert len(sample_case["time_s"]) == 144001
    assert len(sample_case["raw_ppg"]) == 144001
    assert len(sample_case["raw_ecg"]) == 144001
    assert len(sample_case["raw_co2"]) == 144001


def test_expert_annotations_presence(sample_case):
    """Test 3: Expert-annotated breaths, pulse peaks, and R-peaks are non-empty."""
    assert len(sample_case["expert_breath_samples"]) > 0
    assert len(sample_case["expert_pulse_peak_samples"]) > 0
    assert len(sample_case["expert_r_peak_samples"]) > 0
    # Check that sample indices are within recording bounds
    max_sample = sample_case["expert_breath_samples"][-1]
    assert max_sample < 144000


def test_capnobase_filtering_validity(sample_case):
    """Test 4: Filtering at 300 Hz succeeds and preserves original array intact."""
    orig_ppg = sample_case["raw_ppg"].copy()
    orig_ecg = sample_case["raw_ecg"].copy()

    filt_ppg, pres_ppg = filter_ppg(orig_ppg, fs=300.0)
    filt_ecg, pres_ecg = filter_ecg(orig_ecg, fs=300.0)

    # In-place safety check
    np.testing.assert_array_equal(orig_ppg, pres_ppg)
    np.testing.assert_array_equal(orig_ecg, pres_ecg)

    # Output dimensions check
    assert len(filt_ppg) == 144001
    assert len(filt_ecg) == 144001

    # Attenuation of DC drift
    assert abs(np.nanmean(filt_ppg)) < 0.10
    assert abs(np.nanmean(filt_ecg)) < 0.10


def test_benchmark_isolation_constraint(sample_case):
    """Test 5: Explicit external benchmark isolation tag is present and non-bypassable."""
    assert sample_case["benchmark_constraint"] == "FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN"
    assert sample_case["dataset_origin"] == "CapnoBase_IEEE_TBME_Benchmark"


def test_separate_dataset_directories():
    """Test 6: BIDMC and CapnoBase processed directories are physically separate."""
    bidmc_proc_dir = settings.PROCESSED_DATA_DIR / "bidmc"
    capno_proc_dir = settings.PROCESSED_DATA_DIR / "capnobase"

    assert bidmc_proc_dir.exists()
    assert capno_proc_dir.exists()
    assert bidmc_proc_dir != capno_proc_dir

    # Check file counts
    bidmc_files = list(bidmc_proc_dir.glob("*_processed.npz"))
    capno_files = list(capno_proc_dir.glob("*_processed.npz"))

    assert len(bidmc_files) == 53
    assert len(capno_files) == 42


def test_capnobase_npz_serialization():
    """Test 7: CapnoBase processed NPZ files retain structure, annotations, and metadata."""
    pipeline = CapnoBasePipeline()
    res = pipeline.process_case("0009_8min")
    npz_path = Path(res["output_path"])
    assert npz_path.exists()

    with np.load(npz_path, allow_pickle=True) as data:
        assert "time_s" in data
        assert "raw_ppg" in data
        assert "filtered_ppg" in data
        assert "raw_ecg" in data
        assert "filtered_ecg" in data
        assert "raw_co2" in data
        assert "expert_breath_samples" in data
        meta = json.loads(str(data["metadata_json"]))
        assert meta["case_id"] == "0009_8min"
        assert meta["fs_hz"] == 300.0
        assert meta["benchmark_constraint"] == "FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN"
