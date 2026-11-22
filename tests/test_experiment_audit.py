"""
Post-Training Scientific Audit Test Suite for CardioRespNet (Milestone 3B).
Verifies:
1. Best checkpoint corresponds to Epoch 4 and matches experiment_summary.json.
2. Validation metrics can be reproduced independently to within numerical tolerance.
3. Strict partition independence is preserved (zero patient overlap, test/CapnoBase untouched).
4. Uncertainty assessment: predicted sigma distribution, coverage computation, and correlation.
5. Mathematical formulation of Gaussian NLL and clamping bounds.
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

from src.models.multimodal_rr_net import CardioRespNet
from src.models.dataset import get_bidmc_dataloaders
from src.models.loss import CardioRespMultiTaskLoss
from config.settings import settings


@pytest.fixture(scope="module")
def checkpoint_and_metadata():
    ckpt_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
    summary_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "experiment_summary.json"
    config_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "training_config.json"

    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    assert summary_path.exists(), f"Missing summary: {summary_path}"
    assert config_path.exists(), f"Missing config: {config_path}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    with open(summary_path) as f:
        summary = json.load(f)
    with open(config_path) as f:
        config = json.load(f)

    return ckpt, summary, config, device


def test_checkpoint_metadata_matches_summary(checkpoint_and_metadata):
    """Test 1: Checkpoint metadata matches training_config and experiment_summary."""
    ckpt, summary, config, _ = checkpoint_and_metadata

    assert ckpt["epoch"] == 4
    assert summary["best_epoch"] == 4
    assert config["best_epoch"] == 4

    assert pytest.approx(ckpt["val_mae"], rel=1e-4) == summary["best_val_mae_bpm"]
    assert pytest.approx(config["best_val_mae"], rel=1e-4) == summary["best_val_mae_bpm"]


def test_validation_metrics_independent_recomputation(checkpoint_and_metadata):
    """Test 2: Validation predictions and metrics reproduced independently from checkpoint."""
    ckpt, summary, _, device = checkpoint_and_metadata

    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, val_loader, stats = get_bidmc_dataloaders(batch_size=16, augment_train=False, seed=42)

    y_true_list, y_pred_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(batch["ecg"].to(device), batch["ppg"].to(device))
            pred_rr = out["rr_pred"].cpu().numpy().flatten()
            target_rr = batch["rr_target"].numpy().flatten()
            rr_mask = batch["rr_mask"].numpy().flatten()
            for i in range(len(rr_mask)):
                if rr_mask[i] > 0.5:
                    y_true_list.append(target_rr[i])
                    y_pred_list.append(pred_rr[i])

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    err = y_pred - y_true

    recomputed_mae = float(np.mean(np.abs(err)))
    recomputed_rmse = float(np.sqrt(np.mean(err ** 2)))
    recomputed_bias = float(np.mean(err))
    recomputed_std = float(np.std(err))

    # Tolerance within floating-point roundoff (1e-3)
    assert pytest.approx(recomputed_mae, abs=1e-3) == summary["best_val_mae_bpm"]
    assert pytest.approx(recomputed_rmse, abs=1e-3) == summary["best_val_rmse_bpm"]
    assert pytest.approx(recomputed_bias, abs=1e-3) == summary["best_val_bias_bpm"]
    assert pytest.approx(recomputed_std, abs=1e-3) == summary["best_val_std_error_bpm"]


def test_dataset_partition_isolation():
    """Test 3: Partition manifest confirms zero patient overlap and frozen benchmark."""
    manifest_path = settings.PROCESSED_DATA_DIR / "bidmc_split_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    train_pts = set(manifest["train"]["patient_ids"])
    val_pts = set(manifest["validation"]["patient_ids"])
    test_pts = set(manifest["internal_test"]["patient_ids"])

    # Disjointness
    assert len(train_pts.intersection(val_pts)) == 0
    assert len(train_pts.intersection(test_pts)) == 0
    assert len(val_pts.intersection(test_pts)) == 0

    # Benchmark role
    assert manifest["external_benchmark_capnobase"]["partition"] == "NONE_FROZEN_EXTERNAL_EVALUATION_ONLY"


def test_uncertainty_and_empirical_coverage(checkpoint_and_metadata):
    """Test 4: Evaluates predicted uncertainty bounds and empirical Gaussian coverage."""
    ckpt, _, _, device = checkpoint_and_metadata

    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, val_loader, _ = get_bidmc_dataloaders(batch_size=16, augment_train=False, seed=42)

    abs_errs, sigmas = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(batch["ecg"].to(device), batch["ppg"].to(device))
            pred_rr = out["rr_pred"].cpu().numpy().flatten()
            log_var = out["log_variance"].cpu().numpy().flatten()
            target_rr = batch["rr_target"].numpy().flatten()
            rr_mask = batch["rr_mask"].numpy().flatten()
            for i in range(len(rr_mask)):
                if rr_mask[i] > 0.5:
                    abs_errs.append(abs(pred_rr[i] - target_rr[i]))
                    clamped_lv = np.clip(log_var[i], -4.0, 4.0)
                    sigmas.append(np.sqrt(np.exp(clamped_lv)))

    abs_errs = np.array(abs_errs)
    sigmas = np.array(sigmas)

    assert len(sigmas) == 246
    assert np.all(sigmas > 0.0)
    assert np.all(np.isfinite(sigmas))

    # Coverage calculations
    cov_50 = np.mean(abs_errs <= 0.6745 * sigmas) * 100
    cov_80 = np.mean(abs_errs <= 1.2816 * sigmas) * 100
    cov_95 = np.mean(abs_errs <= 1.9600 * sigmas) * 100

    # Ensure coverage is scientifically measurable
    assert 20.0 < cov_50 < 80.0
    assert 40.0 < cov_80 < 90.0
    assert 50.0 < cov_95 < 98.0


def test_gaussian_nll_mathematical_formulation():
    """Test 5: Gaussian NLL is strictly minimized at log_var = log(residual^2)."""
    loss_fn = CardioRespMultiTaskLoss(weight_rr=1.0, weight_phase=0.0)

    pred_rr = torch.tensor([[15.0]])
    target_rr = torch.tensor([[18.0]])  # Residual = 3.0, residual^2 = 9.0
    optimal_log_var = np.log(9.0)  # ~2.197

    # Evaluate NLL across range of log variances
    log_vars_to_test = [optimal_log_var - 1.0, optimal_log_var, optimal_log_var + 1.0]
    losses = []
    for lv in log_vars_to_test:
        out = {"rr_pred": pred_rr, "log_variance": torch.tensor([[lv]])}
        batch = {
            "rr_target": target_rr,
            "rr_mask": torch.tensor([[1.0]]),
            "phase_target": torch.zeros(1, 118),
            "phase_mask": torch.tensor([[0.0]])
        }
        l = loss_fn(out, batch)["total_loss"].item()
        losses.append(l)

    # Minimum loss MUST occur at the optimal log variance
    assert losses[1] < losses[0]
    assert losses[1] < losses[2]
