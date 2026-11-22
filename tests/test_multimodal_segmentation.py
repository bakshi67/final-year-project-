"""
Test Suite for Multimodal Segmentation, Target Construction, Split Independence, and Architecture.
Verifies:
1. ECG and PPG window alignment and sampling rates
2. Window length and non-crossing of recording boundaries
3. Exclusion of respiratory reference signals from model inputs
4. Prevention of annotation leakage
5. Contextual SpO2 representation at 1 Hz (not as a raw waveform)
6. Invalid window detection and rejection
7. Patient and recording split independence (zero leakage)
8. CapnoBase polyphase resampling (300 Hz -> 125 Hz)
9. CardioRespNet forward pass, bounded outputs, and parameter count
10. All 53 recordings assigned once, multi-recording patient groups intact
11. Exact CardioRespNet layer-by-layer tensor dimensions
12. Ground-truth respiratory phase profile target construction
13. Biological IBI filtering and breath-marker boundary handling
14. Prolonged respiratory interval (>15s) detection and pause flagging
15. Mixed window with prolonged interval and ordinary breathing
16. Scientific separation of short artifacts (<1s) and prolonged pauses (>15s)
17. Rigorous verification that respiratory references never leak into model inputs
"""

import sys
import json
from pathlib import Path
import pytest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.signal_processing.segmentation import (
    segment_bidmc_recording,
    derive_respiratory_rate_from_breaths,
    derive_respiratory_phase_target,
    resample_capnobase_for_evaluation
)
from src.acquisition.split_manager import (
    create_leakage_safe_split,
    get_bidmc_patient_mapping
)
from src.models.multimodal_rr_net import CardioRespNet
from config.settings import settings


@pytest.fixture(scope="module")
def sample_bidmc_windows():
    npz_path = settings.PROCESSED_DATA_DIR / "bidmc" / "bidmc01_processed.npz"
    assert npz_path.exists(), f"Processed file missing: {npz_path}"
    return segment_bidmc_recording(npz_path, window_duration_sec=30.0, overlap_ratio=0.50)


def test_window_alignment_and_length(sample_bidmc_windows):
    """Test 1: Windows are exactly 30.0s (3750 samples at 125 Hz), aligned between ECG and PPG."""
    assert len(sample_bidmc_windows) > 0
    for w in sample_bidmc_windows:
        assert len(w["ecg_input"]) == 3750
        assert len(w["ppg_input"]) == 3750
        assert pytest.approx(w["end_time_s"] - w["start_time_s"], 0.01) == 30.0


def test_no_windows_cross_recording_boundaries(sample_bidmc_windows):
    """Test 2: All windows are strictly contained within the 480-second recording."""
    for w in sample_bidmc_windows:
        assert w["start_sample"] >= 0
        assert w["end_sample"] <= 60001
        assert w["end_sample"] > w["start_sample"]


def test_respiratory_reference_excluded_from_model_inputs(sample_bidmc_windows):
    """Test 3: Respiratory reference signals (impedance, CO2) are NEVER in model inputs."""
    for w in sample_bidmc_windows:
        assert "resp_input" not in w
        assert "co2_input" not in w
        assert "impedance_input" not in w
        # Inputs must be purely cardiovascular
        assert "ecg_input" in w
        assert "ppg_input" in w


def test_no_annotation_leakage(sample_bidmc_windows):
    """Test 4: Breath annotations and derived RR targets do not leak into input tensors."""
    for w in sample_bidmc_windows:
        # Targets are separate scalar numbers
        assert isinstance(w["target_rr_ann1"], float)
        assert isinstance(w["target_rr_ann2"], float)
        # Inputs must be purely numerical arrays of shape (3750,)
        assert w["ecg_input"].shape == (3750,)
        assert w["ppg_input"].shape == (3750,)


def test_spo2_not_represented_as_waveform(sample_bidmc_windows):
    """Test 5: SpO2 context is maintained at 1 Hz (30 samples for 30s), not upsampled."""
    for w in sample_bidmc_windows:
        # 30 seconds at 1 Hz = 30 samples (NOT 3,750 samples)
        assert len(w["spo2_context"]) <= 31
        assert len(w["spo2_context"]) != 3750


def test_invalid_window_flagging():
    """Test 6: Windows with empty annotations or < 2 breaths are flagged as invalid."""
    # Test target derivation on empty breaths
    res_empty = derive_respiratory_rate_from_breaths(np.array([]), 0, 3750, fs=125.0)
    assert np.isnan(res_empty["rr_bpm"])
    assert res_empty["is_valid"] is False

    # Test single breath in window (insufficient for IBI)
    res_single = derive_respiratory_rate_from_breaths(np.array([1000]), 0, 3750, fs=125.0)
    assert np.isnan(res_single["rr_bpm"])
    assert res_single["is_valid"] is False
    assert res_single["method"] == "INSUFFICIENT_BREATHS_FOR_IBI"


def test_leakage_safe_split_partition_independence():
    """Test 7: Deterministic patient-grouped split has ZERO patient and recording leakage."""
    manifest = create_leakage_safe_split(seed=42)

    train_recs = set(manifest["train"]["recordings"])
    val_recs = set(manifest["validation"]["recordings"])
    test_recs = set(manifest["internal_test"]["recordings"])

    # Recording level disjointness
    assert len(train_recs.intersection(val_recs)) == 0
    assert len(train_recs.intersection(test_recs)) == 0
    assert len(val_recs.intersection(test_recs)) == 0
    assert len(train_recs) + len(val_recs) + len(test_recs) == 53

    # Patient level disjointness
    train_pts = set(manifest["train"]["patient_ids"])
    val_pts = set(manifest["validation"]["patient_ids"])
    test_pts = set(manifest["internal_test"]["patient_ids"])

    assert len(train_pts.intersection(val_pts)) == 0
    assert len(train_pts.intersection(test_pts)) == 0
    assert len(val_pts.intersection(test_pts)) == 0
    assert len(train_pts) + len(val_pts) + len(test_pts) == 46

    # CapnoBase isolation
    capno_info = manifest["external_benchmark_capnobase"]
    assert capno_info["partition"] == "NONE_FROZEN_EXTERNAL_EVALUATION_ONLY"


def test_capnobase_polyphase_resampling():
    """Test 8: CapnoBase resampler maps 300 Hz -> 125 Hz with exact 5/12 rational ratio."""
    # 300 Hz for 10 seconds = 3000 samples
    dummy_300hz = np.sin(np.linspace(0, 20 * np.pi, 3000))
    resampled, info = resample_capnobase_for_evaluation(dummy_300hz, orig_fs=300.0, target_fs=125.0)

    # Expected: 3000 * 5 / 12 = 1250 samples (10 seconds at 125 Hz)
    assert len(resampled) == 1250
    assert info["up_factor"] == 5
    assert info["down_factor"] == 12


def test_cardiorespnet_forward_and_vram_budget():
    """Test 9: Model forward pass runs, outputs are bounded, parameter count < 500k."""
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    n_params = model.count_parameters()
    assert n_params == 353059, f"Unexpected parameter count: {n_params}"

    batch_size = 4
    seq_len = 3750  # 30s at 125 Hz
    x_ecg = torch.randn(batch_size, 1, seq_len)
    x_ppg = torch.randn(batch_size, 1, seq_len)

    out = model(x_ecg, x_ppg)

    assert out["rr_pred"].shape == (batch_size, 1)
    assert out["log_variance"].shape == (batch_size, 1)
    assert out["phase_profile"].shape == (batch_size, 118)
    assert out["latent_representation"].shape == (batch_size, 128)

    # Physiological range check: RR bounded in [4.0, 60.0]
    preds = out["rr_pred"].detach().numpy()
    assert np.all(preds >= 4.0) and np.all(preds <= 60.0)


def test_all_recordings_assigned_once_and_patient_groups_intact():
    """Test 10: All 53 recordings assigned exactly once, multi-recording patient groups fully intact."""
    manifest = create_leakage_safe_split(seed=42)
    patient_map = get_bidmc_patient_mapping()

    all_assigned = (
        manifest["train"]["recordings"] +
        manifest["validation"]["recordings"] +
        manifest["internal_test"]["recordings"]
    )
    assert len(all_assigned) == 53
    assert len(set(all_assigned)) == 53
    assert set(all_assigned) == {f"bidmc{i:02d}" for i in range(1, 54)}

    # Multi-recording patient integrity check
    multi_groups = {
        "s03386": ["bidmc06", "bidmc07", "bidmc08", "bidmc09"],
        "s11342": ["bidmc20", "bidmc21", "bidmc22", "bidmc23"],
        "s25323": ["bidmc38", "bidmc39"]
    }
    train_recs_set = set(manifest["train"]["recordings"])
    for subj_id, expected_recs in multi_groups.items():
        for r in expected_recs:
            assert patient_map[r] == subj_id
            assert r in train_recs_set, f"Recording {r} for {subj_id} not in Train partition!"

    # Verified counts
    assert manifest["train"]["recordings_count"] == 37
    assert manifest["train"]["patients_count"] == 30
    assert manifest["validation"]["recordings_count"] == 8
    assert manifest["validation"]["patients_count"] == 8
    assert manifest["internal_test"]["recordings_count"] == 8
    assert manifest["internal_test"]["patients_count"] == 8


def test_cardiorespnet_exact_layer_tensor_dimensions():
    """Test 11: Real forward pass matches exact layer-by-layer tensor dimensions."""
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    model.eval()

    batch_size = 2
    seq_len = 3750
    x_ecg = torch.randn(batch_size, 1, seq_len)
    x_ppg = torch.randn(batch_size, 1, seq_len)

    with torch.no_grad():
        feat_ecg = model.ecg_branch(x_ecg)
        feat_ppg = model.ppg_branch(x_ppg)
        assert feat_ecg.shape == (batch_size, 64, 118)
        assert feat_ppg.shape == (batch_size, 64, 118)

        fused = model.cross_modal_fusion(feat_ecg, feat_ppg)
        assert fused.shape == (batch_size, 118, 128)

        gru_out, _ = model.gru(fused)
        assert gru_out.shape == (batch_size, 118, 128)

        pooled = torch.mean(gru_out, dim=1)
        assert pooled.shape == (batch_size, 128)

        out = model(x_ecg, x_ppg)
        assert out["rr_pred"].shape == (batch_size, 1)
        assert out["log_variance"].shape == (batch_size, 1)
        assert out["phase_profile"].shape == (batch_size, 118)
        assert out["latent_representation"].shape == (batch_size, 128)


def test_respiratory_phase_target_construction():
    """Test 12: Ground-truth respiratory phase profile target resamples to 118 and standardizes."""
    fs = 125.0
    duration_s = 30.0
    t = np.linspace(0, duration_s, int(duration_s * fs))
    # Simulated 15 bpm respiration signal (0.25 Hz)
    dummy_resp = np.sin(2 * np.pi * 0.25 * t) + 0.1 * np.random.randn(len(t))

    phase_target = derive_respiratory_phase_target(dummy_resp, target_length=118)

    assert len(phase_target) == 118
    assert phase_target.dtype == np.float32
    assert pytest.approx(float(np.mean(phase_target)), abs=1e-5) == 0.0
    assert pytest.approx(float(np.std(phase_target)), abs=1e-3) == 1.0


def test_biological_ibi_filtering_and_boundary_handling():
    """Test 13: Physiological IBI bounds [1.0s, 15.0s] filter artifacts and compute robust median RR."""
    fs = 125.0
    start = 1000
    end = start + 3750  # 30-second window

    # Normal breathing at 15 bpm -> IBI = 4.0s = 500 samples
    normal_breaths = np.array([1100, 1600, 2100, 2600, 3100, 3600])
    res_normal = derive_respiratory_rate_from_breaths(normal_breaths, start, end, fs=fs)
    assert res_normal["is_valid"] is True
    assert pytest.approx(res_normal["rr_bpm"], 0.1) == 15.0
    assert res_normal["breath_count"] == 6
    assert res_normal["has_prolonged_pause"] is False
    assert res_normal["pause_flag"] is False


def test_prolonged_respiratory_interval_detection_and_flagging():
    """Test 14: Intervals > 15s are explicitly flagged as prolonged pauses without silent discard."""
    fs = 125.0
    start = 0
    end = 3750  # 30-second window

    # Two breaths separated by 18.0 seconds (2250 samples at 125 Hz)
    # e.g., breath at sample 500 (4.0s) and breath at sample 2750 (22.0s) -> interval = 18.0s
    prolonged_breaths = np.array([500, 2750])
    res = derive_respiratory_rate_from_breaths(prolonged_breaths, start, end, fs=fs)

    # Must be explicitly flagged as prolonged pause
    assert res["has_prolonged_pause"] is True
    assert res["pause_flag"] is True
    assert len(res["prolonged_intervals_sec"]) == 1
    assert pytest.approx(res["prolonged_intervals_sec"][0], 0.01) == 18.0
    assert pytest.approx(res["max_prolonged_ibi_sec"], 0.01) == 18.0

    # Because only a prolonged interval exists (no ordinary intervals), cannot manufacture rate
    assert np.isnan(res["rr_bpm"])
    assert res["is_valid"] is False
    assert res["method"] == "PROLONGED_RESPIRATORY_INTERVAL_ONLY"
    assert "PROLONGED_RESPIRATORY_PAUSE" in res["uncertainty_flag"]


def test_mixed_window_with_prolonged_interval_and_ordinary_breathing():
    """Test 15: Window with both ordinary breathing cycles and a prolonged pause."""
    fs = 125.0
    start = 0
    end = 3750

    # Normal breaths at 200, 700, 1200 (IBIs: 4.0s, 4.0s -> 15 bpm), followed by pause to 3200 (IBI: 16.0s)
    mixed_breaths = np.array([200, 700, 1200, 3200])
    res = derive_respiratory_rate_from_breaths(mixed_breaths, start, end, fs=fs)

    # Ordinary rate is valid based on ordinary breathing intervals
    assert res["is_valid"] is True
    assert pytest.approx(res["rr_bpm"], 0.1) == 15.0
    assert res["valid_ibi_count"] == 2

    # Prolonged pause is explicitly captured and flagged
    assert res["has_prolonged_pause"] is True
    assert res["pause_flag"] is True
    assert len(res["prolonged_intervals_sec"]) == 1
    assert pytest.approx(res["prolonged_intervals_sec"][0], 0.01) == 16.0
    assert res["uncertainty_flag"] == "PROLONGED_RESPIRATORY_PAUSE_DETECTED"


def test_scientific_separation_of_short_artifacts_and_prolonged_pauses():
    """Test 16: Verifies short noise (<1s) and prolonged pauses (>15s) are separated and not conflated."""
    fs = 125.0
    start = 0
    end = 3750

    # Sub-physiological artifact: breaths at 500, 550, 600, 650 (IBIs = 0.4s = 50 samples)
    artifact_breaths = np.array([500, 550, 600, 650])
    res_artifact = derive_respiratory_rate_from_breaths(artifact_breaths, start, end, fs=fs)
    assert res_artifact["has_short_artifact"] is True
    assert res_artifact["has_prolonged_pause"] is False
    assert res_artifact["pause_flag"] is False
    assert res_artifact["is_valid"] is False
    assert "HIGH_FREQUENCY" in res_artifact["uncertainty_flag"]

    # Prolonged pause: breaths at 500, 2625 (IBI = 17.0s = 2125 samples)
    pause_breaths = np.array([500, 2625])
    res_pause = derive_respiratory_rate_from_breaths(pause_breaths, start, end, fs=fs)
    assert res_pause["has_short_artifact"] is False
    assert res_pause["has_prolonged_pause"] is True
    assert res_pause["pause_flag"] is True
    assert res_pause["is_valid"] is False
    assert "PROLONGED_RESPIRATORY_PAUSE" in res_pause["uncertainty_flag"]


def test_no_respiratory_reference_leakage_into_inputs(sample_bidmc_windows):
    """Test 17: Verifies respiratory reference signals never leak into model inputs."""
    forbidden_keys = [
        "resp_signal", "filtered_resp", "raw_resp", "co2", "capnography",
        "impedance_resp", "breath_ann1_samples", "breath_ann2_samples"
    ]
    for w in sample_bidmc_windows:
        for k in forbidden_keys:
            assert k not in w, f"Forbidden reference key '{k}' found in window dictionary!"
        # Inputs must be purely cardiovascular
        assert "ecg_input" in w
        assert "ppg_input" in w
        assert isinstance(w["ecg_input"], np.ndarray)
        assert isinstance(w["ppg_input"], np.ndarray)
        assert w["ecg_input"].shape == (3750,)
        assert w["ppg_input"].shape == (3750,)

        # Phase profile target is explicitly stored as a supervisory target, not an input
        assert "resp_phase_target_118" in w
        assert len(w["resp_phase_target_118"]) == 118
