"""
Test Suite for CardioRespNet Training Pipeline (Milestone 3B).
Verifies:
1. DataLoader input shapes and target shapes
2. Correct training/validation partition separation (zero patient leakage)
3. Invalid RR target loss masking (zero gradient for masked samples)
4. Invalid phase target loss masking
5. Finite loss values and finite gradients
6. Successful forward and backward passes on GPU/CPU
7. Checkpoint saving and loading integrity
8. Numerical reproducibility with fixed random seed
"""

import sys
import json
import tempfile
from pathlib import Path
import pytest
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multimodal_rr_net import CardioRespNet
from src.models.loss import CardioRespMultiTaskLoss
from src.models.dataset import get_bidmc_dataloaders, BIDMCWindowDataset
from config.settings import settings


@pytest.fixture(scope="module")
def dataloaders():
    train_ld, val_ld, stats = get_bidmc_dataloaders(batch_size=8, augment_train=False, seed=42)
    return train_ld, val_ld, stats


def test_dataloader_input_and_target_shapes(dataloaders):
    """Test 1: DataLoader produces batches with exact expected tensor shapes."""
    train_ld, val_ld, stats = dataloaders
    batch = next(iter(train_ld))

    # Inputs (ECG, PPG only)
    assert batch["ecg"].shape == (8, 1, 3750)
    assert batch["ppg"].shape == (8, 1, 3750)
    assert batch["ecg"].dtype == torch.float32
    assert batch["ppg"].dtype == torch.float32

    # Targets & Masks
    assert batch["rr_target"].shape == (8, 1)
    assert batch["rr_mask"].shape == (8, 1)
    assert batch["phase_target"].shape == (8, 118)
    assert batch["phase_mask"].shape == (8, 1)
    assert batch["pause_flag"].shape == (8, 1)


def test_train_val_partition_separation_in_dataloaders(dataloaders):
    """Test 2: Verifies zero patient or recording overlap in actual loaded datasets."""
    train_ld, val_ld, stats = dataloaders

    manifest_path = settings.PROCESSED_DATA_DIR / "bidmc_split_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    train_recs = set(manifest["train"]["recordings"])
    val_recs = set(manifest["validation"]["recordings"])
    train_pts = set(manifest["train"]["patient_ids"])
    val_pts = set(manifest["validation"]["patient_ids"])

    # Strict partition counts
    assert stats["train_recordings"] == 37
    assert stats["val_recordings"] == 8
    assert stats["train_patients"] == 30
    assert stats["val_patients"] == 8

    # Zero overlap
    assert len(train_recs.intersection(val_recs)) == 0
    assert len(train_pts.intersection(val_pts)) == 0

    # Window counts
    assert stats["train_windows"] == 1147
    assert stats["val_windows"] == 248


def test_invalid_rr_target_masking():
    """Test 3: Invalid RR targets receive zero gradient updates through masking."""
    loss_fn = CardioRespMultiTaskLoss(weight_rr=1.0, weight_phase=0.0)

    # Synthetic batch of size 2: item 0 valid, item 1 invalid (masked out)
    pred_rr = torch.tensor([[15.0], [25.0]], requires_grad=True)
    log_var = torch.tensor([[0.0], [0.0]], requires_grad=True)
    target_rr = torch.tensor([[15.0], [999.0]])  # Item 1 has ridiculous target
    rr_mask = torch.tensor([[1.0], [0.0]])  # Item 1 is masked out

    outputs = {"rr_pred": pred_rr, "log_variance": log_var}
    batch = {
        "rr_target": target_rr,
        "rr_mask": rr_mask,
        "phase_target": torch.zeros(2, 118),
        "phase_mask": torch.zeros(2, 1)
    }

    loss_dict = loss_fn(outputs, batch)
    loss = loss_dict["total_loss"]
    loss.backward()

    # Gradient for masked item (index 1) MUST be zero despite huge target difference!
    assert pred_rr.grad[1].item() == 0.0
    assert log_var.grad[1].item() == 0.0
    # Gradient for valid item (index 0) was computed
    assert pred_rr.grad[0].item() == 0.0  # (15 - 15) = 0


def test_invalid_phase_target_masking():
    """Test 4: Invalid phase targets receive zero loss and zero gradient."""
    loss_fn = CardioRespMultiTaskLoss(weight_rr=0.0, weight_phase=1.0)

    pred_phase = torch.ones(2, 118, requires_grad=True)
    target_phase = torch.zeros(2, 118)
    phase_mask = torch.tensor([[0.0], [1.0]])  # Item 0 masked out, item 1 valid

    outputs = {
        "rr_pred": torch.tensor([[15.0], [15.0]]),
        "log_variance": torch.tensor([[0.0], [0.0]]),
        "phase_profile": pred_phase
    }
    batch = {
        "rr_target": torch.zeros(2, 1),
        "rr_mask": torch.zeros(2, 1),
        "phase_target": target_phase,
        "phase_mask": phase_mask
    }

    loss_dict = loss_fn(outputs, batch)
    loss = loss_dict["total_loss"]
    loss.backward()

    # Item 0 is masked -> gradient must be 0
    assert torch.all(pred_phase.grad[0] == 0.0)
    # Item 1 is valid -> gradient is non-zero
    assert torch.all(pred_phase.grad[1] != 0.0)


def test_finite_loss_and_gradients_forward_backward():
    """Test 5 & 6: Successful forward and backward pass with all finite outputs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(device)
    loss_fn = CardioRespMultiTaskLoss().to(device)

    batch_size = 4
    x_ecg = torch.randn(batch_size, 1, 3750, device=device)
    x_ppg = torch.randn(batch_size, 1, 3750, device=device)
    batch_targets = {
        "rr_target": torch.tensor([[16.0], [18.0], [14.0], [20.0]], device=device),
        "rr_mask": torch.tensor([[1.0], [1.0], [1.0], [0.0]], device=device),
        "phase_target": torch.randn(batch_size, 118, device=device),
        "phase_mask": torch.tensor([[1.0], [1.0], [1.0], [1.0]], device=device)
    }

    outputs = model(x_ecg, x_ppg)
    assert torch.all(torch.isfinite(outputs["rr_pred"]))
    assert torch.all(torch.isfinite(outputs["log_variance"]))
    assert torch.all(torch.isfinite(outputs["phase_profile"]))

    loss_dict = loss_fn(outputs, batch_targets)
    total_loss = loss_dict["total_loss"]
    assert torch.isfinite(total_loss)
    assert total_loss.item() > 0.0

    total_loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} has no gradient!"
            assert torch.all(torch.isfinite(param.grad)), f"Parameter {name} gradient has NaNs or Infs!"


def test_checkpoint_saving_and_loading():
    """Test 7: Checkpoint serialization preserves model weights and state exactly."""
    model1 = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    model2 = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        checkpoint = {
            "epoch": 5,
            "model_state_dict": model1.state_dict(),
            "val_mae": 2.34
        }
        torch.save(checkpoint, tmp_path)

        loaded = torch.load(tmp_path, weights_only=True)
        model2.load_state_dict(loaded["model_state_dict"])
        assert loaded["epoch"] == 5
        assert loaded["val_mae"] == 2.34

        # Verify weights match
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_reproducibility_with_same_seed():
    """Test 8: Two model initializations with the same seed produce identical weights."""
    torch.manual_seed(42)
    m1 = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)

    torch.manual_seed(42)
    m2 = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2), "Model parameters differ despite identical random seed!"
