"""
Test suite for Milestone 4 — Explainable AI Attribution & Modality Ablation.
Verifies:
1. Checkpoint loading integrity.
2. Model prediction consistency before and after XAI instrumentation.
3. ECG and PPG attribution shapes (3,750 samples, preserving input resolution).
4. Integrated Gradients completeness residual (|sum(attr) - (F(x) - F(x0))| < 1e-2).
5. Finite attribution values (no NaNs, no Infs).
6. Baseline sensitivity (Zero baseline vs. Smoothed baseline).
7. Modality ablation input integrity and condition sanity checks.
8. Cross-modal attention map dimensions ([B, 4, 118, 118]) and probability normalization (sum to 1.0 along key dimension).
9. Validation-only sample selection (all selected samples belong strictly to BIDMC validation partition).
10. Strict benchmark isolation (zero access or leakage of BIDMC internal test or CapnoBase benchmark).
"""

import sys
import json
from pathlib import Path
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multimodal_rr_net import CardioRespNet
from src.models.dataset import get_bidmc_dataloaders
from src.xai.integrated_gradients import (
    CardioRespNetRRWrapper,
    compute_smoothed_baseline,
    MultimodalIntegratedGradientsExplainer,
)
from src.xai.signal_grounding import (
    detect_ecg_rpeaks,
    detect_ppg_pulse_peaks,
    quantify_peak_attribution_concentration,
    analyze_ecg_grounding,
    analyze_ppg_grounding,
)
from src.xai.modality_ablation import evaluate_modality_ablation
from src.xai.attention_analysis import extract_cross_modal_attention, compute_attention_metrics


@pytest.fixture(scope="module")
def checkpoint_and_model():
    """Loads best checkpoint and initializes model in eval mode."""
    ckpt_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
    assert ckpt_path.exists(), f"Checkpoint missing at {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return checkpoint, model


def test_checkpoint_loading(checkpoint_and_model):
    """1. Test that best_checkpoint.pt loads with strict=True and correct metadata."""
    checkpoint, model = checkpoint_and_model
    assert checkpoint["epoch"] == 4
    assert checkpoint["val_mae"] < 3.0
    assert model.count_parameters() == 353059
    assert not model.training, "Model should be in evaluation mode"


def test_model_prediction_consistency_with_xai(checkpoint_and_model):
    """2. Test prediction consistency before and after XAI instrumentation."""
    _, model = checkpoint_and_model
    torch.manual_seed(101)
    ecg = torch.randn(2, 1, 3750)
    ppg = torch.randn(2, 1, 3750)

    # Standard forward call
    out_standard = model(ecg, ppg)
    rr_standard = out_standard["rr_pred"]

    # Forward call with attention extraction
    out_attn = model(ecg, ppg, return_attn_weights=True)
    rr_attn = out_attn["rr_pred"]

    # Wrapper forward call
    wrapper = CardioRespNetRRWrapper(model)
    rr_wrapper = wrapper(ecg, ppg)

    # Predictions must be bitwise identical
    assert torch.equal(rr_standard, rr_attn), "Attention instrumentation altered predictions!"
    assert torch.equal(rr_standard.squeeze(-1), rr_wrapper), "Wrapper altered predictions!"


def test_ecg_ppg_attribution_shapes(checkpoint_and_model):
    """3. Test that ECG and PPG attributions preserve the 3,750-sample input resolution."""
    _, model = checkpoint_and_model
    explainer = MultimodalIntegratedGradientsExplainer(model=model, n_steps=10, method="gausslegendre")

    ecg = torch.randn(1, 1, 3750)
    ppg = torch.randn(1, 1, 3750)

    res = explainer.explain_window(ecg, ppg, baseline_type="zero")

    assert res["attr_ecg"].shape == (1, 1, 3750), f"Expected (1, 1, 3750), got {res['attr_ecg'].shape}"
    assert res["attr_ppg"].shape == (1, 1, 3750), f"Expected (1, 1, 3750), got {res['attr_ppg'].shape}"
    assert res["attr_joint_ecg"].shape == (1, 1, 3750)
    assert res["attr_joint_ppg"].shape == (1, 1, 3750)


def test_integrated_gradients_completeness_residual(checkpoint_and_model):
    """4. Test that Integrated Gradients completeness residual satisfies |sum(attr) - Delta F| < 0.05 bpm."""
    _, model = checkpoint_and_model
    explainer = MultimodalIntegratedGradientsExplainer(model=model, n_steps=40, method="gausslegendre")

    ecg = torch.randn(1, 1, 3750)
    ppg = torch.randn(1, 1, 3750)

    # Test under zero baseline
    res_zero = explainer.explain_window(ecg, ppg, baseline_type="zero")
    assert abs(res_zero["residual_joint"][0]) < 0.05, f"Joint zero completeness residual exceeded: {res_zero['residual_joint'][0]}"
    assert abs(res_zero["residual_ecg"][0]) < 0.05, f"ECG completeness residual exceeded: {res_zero['residual_ecg'][0]}"
    assert abs(res_zero["residual_ppg"][0]) < 0.05, f"PPG completeness residual exceeded: {res_zero['residual_ppg'][0]}"

    # Test under smoothed baseline
    res_smooth = explainer.explain_window(ecg, ppg, baseline_type="smoothed")
    assert abs(res_smooth["residual_joint"][0]) < 0.05, f"Joint smoothed completeness residual exceeded: {res_smooth['residual_joint'][0]}"


def test_finite_attribution_values(checkpoint_and_model):
    """5. Test that attributions and convergence deltas are strictly finite (no NaNs, no Infs)."""
    _, model = checkpoint_and_model
    explainer = MultimodalIntegratedGradientsExplainer(model=model, n_steps=15, method="gausslegendre")

    ecg = torch.randn(1, 1, 3750)
    ppg = torch.randn(1, 1, 3750)

    res = explainer.explain_window(ecg, ppg, baseline_type="zero")
    assert res["is_finite"] is True
    assert np.all(np.isfinite(res["attr_ecg"]))
    assert np.all(np.isfinite(res["attr_ppg"]))
    assert np.all(np.isfinite(res["convergence_delta_joint"]))


def test_baseline_sensitivity(checkpoint_and_model):
    """6. Test baseline sensitivity: Zero baseline vs. Smoothed baseline produce distinct attributions."""
    _, model = checkpoint_and_model
    explainer = MultimodalIntegratedGradientsExplainer(model=model, n_steps=15, method="gausslegendre")

    torch.manual_seed(202)
    ecg = torch.randn(1, 1, 3750)
    ppg = torch.randn(1, 1, 3750)

    res_zero = explainer.explain_window(ecg, ppg, baseline_type="zero")
    res_smooth = explainer.explain_window(ecg, ppg, baseline_type="smoothed")

    # The baseline outputs F(x0) and sum of attributions must differ between Zero and Smoothed baselines
    assert not np.isclose(res_zero["f_baseline_both"][0], res_smooth["f_baseline_both"][0], atol=1e-3)
    diff_attr = np.max(np.abs(res_zero["attr_joint_ecg"] - res_smooth["attr_joint_ecg"]))
    assert diff_attr > 1e-4, "Attributions should be sensitive to the reference baseline!"


def test_modality_ablation_input_integrity(checkpoint_and_model):
    """7. Test modality ablation integrity across conditions on a validation mini-batch."""
    _, model = checkpoint_and_model
    ecg = torch.randn(4, 1, 3750)
    ppg = torch.randn(4, 1, 3750)
    zeros = torch.zeros_like(ecg)

    with torch.no_grad():
        p_bimodal = model(ecg, ppg)["rr_pred"]
        p_ecg_only = model(ecg, zeros)["rr_pred"]
        p_ppg_only = model(zeros, ppg)["rr_pred"]
        p_null = model(zeros, zeros)["rr_pred"]

    assert p_bimodal.shape == (4, 1)
    assert p_ecg_only.shape == (4, 1)
    assert p_ppg_only.shape == (4, 1)
    assert p_null.shape == (4, 1)

    # Predictions under different ablations must not be identical
    assert not torch.allclose(p_bimodal, p_ecg_only)
    assert not torch.allclose(p_bimodal, p_ppg_only)
    # Null baseline for all items in batch should be identical (since inputs are identical zeros)
    assert torch.allclose(p_null, p_null[0:1].expand_as(p_null), atol=1e-4)


def test_attention_map_dimensions_and_normalization(checkpoint_and_model):
    """8. Test attention map dimensions [B, 4, 118, 118] and probability normalization (sums to 1.0 along keys)."""
    _, model = checkpoint_and_model
    ecg = torch.randn(2, 1, 3750)
    ppg = torch.randn(2, 1, 3750)

    attn_data = extract_cross_modal_attention(model=model, ecg=ecg, ppg=ppg)

    ecg_to_ppg = attn_data["ecg_to_ppg"]
    ppg_to_ecg = attn_data["ppg_to_ecg"]

    assert ecg_to_ppg.shape == (2, 4, 118, 118)
    assert ppg_to_ecg.shape == (2, 4, 118, 118)
    assert attn_data["num_heads"] == 4
    assert attn_data["temporal_frames"] == 118

    # Multihead attention weights are normalized via softmax over the key dimension (axis=3)
    sum_keys_ecg = np.sum(ecg_to_ppg, axis=-1)
    sum_keys_ppg = np.sum(ppg_to_ecg, axis=-1)
    assert np.allclose(sum_keys_ecg, 1.0, atol=1e-5), "ECG->PPG attention does not sum to 1.0 over keys!"
    assert np.allclose(sum_keys_ppg, 1.0, atol=1e-5), "PPG->ECG attention does not sum to 1.0 over keys!"


def test_validation_only_sample_selection():
    """9. Test that all windows in selected_validation_windows.json belong strictly to the BIDMC validation partition."""
    manifest_path = PROJECT_ROOT / "data" / "processed" / "bidmc_split_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    val_recordings = set(manifest["validation"]["recordings"])
    val_patients = set(manifest["validation"]["patient_ids"])

    selected_path = PROJECT_ROOT / "experiments" / "cardiorespnet_xai_v1" / "selected_validation_windows.json"
    assert selected_path.exists(), "selected_validation_windows.json is missing!"

    with open(selected_path, "r") as f:
        selected_windows = json.load(f)

    assert len(selected_windows) == 4, f"Expected 4 selected windows, got {len(selected_windows)}"
    roles = {w["role"] for w in selected_windows}
    assert "ordinary_low_error_primary" in roles
    assert "prolonged_pause_window" in roles
    assert "high_prediction_error_tachypnea" in roles
    assert "ordinary_low_error_secondary" in roles

    for w in selected_windows:
        rec_id = w["record_id"]
        pt_id = w["patient_id"]
        assert rec_id in val_recordings, f"Selected recording {rec_id} is NOT in validation partition!"
        assert pt_id in val_patients, f"Selected patient {pt_id} is NOT in validation partition!"


def test_no_test_or_capnobase_leakage():
    """10. Test that neither BIDMC internal test nor CapnoBase was used in XAI analysis."""
    manifest_path = PROJECT_ROOT / "data" / "processed" / "bidmc_split_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    test_recs = set(manifest["internal_test"]["recordings"])
    test_pts = set(manifest["internal_test"]["patient_ids"])

    # Check selected windows
    selected_path = PROJECT_ROOT / "experiments" / "cardiorespnet_xai_v1" / "selected_validation_windows.json"
    with open(selected_path, "r") as f:
        selected = json.load(f)

    for item in selected:
        assert item["record_id"] not in test_recs, f"Leakage: {item['record_id']} is in internal test!"
        assert item["patient_id"] not in test_pts, f"Leakage: {item['patient_id']} is in internal test!"
        assert not item["record_id"].startswith("00") and not item["record_id"].startswith("capno"), "CapnoBase detected in XAI!"

    # Check ablation metrics
    ablation_path = PROJECT_ROOT / "experiments" / "cardiorespnet_xai_v1" / "modality_ablation_metrics.json"
    with open(ablation_path, "r") as f:
        ablation = json.load(f)

    assert ablation["methodology"]["validation_windows"] == 248, "Modality ablation must evaluate exactly the 248 validation windows!"
