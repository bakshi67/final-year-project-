"""
Integrated Gradients implementation using Captum for CardioRespNet.
Computes feature attributions on raw ECG and PPG input sample space (30 seconds @ 125 Hz = 3,750 samples)
towards continuous respiratory rate prediction (rr_pred).
Strictly adheres to axiomatic properties:
- Completeness: sum(attributions) = F(x) - F(x0)
- Implementation invariance
- Baseline sensitivity (Zero baseline vs. Smoothed reference baseline)
- Unimodal attribution with the alternate modality fixed at input value
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
mpl_dir = PROJECT_ROOT / "logs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import numpy as np
import scipy.ndimage
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from src.models.multimodal_rr_net import CardioRespNet


class CardioRespNetRRWrapper(nn.Module):
    """
    Wrapper module exposing only the scalar continuous respiratory rate prediction
    for Captum attribution methods.
    Accepts (ecg, ppg) tuple and outputs 1D tensor of predicted RR in bpm.
    """

    def __init__(self, model: CardioRespNet):
        super().__init__()
        self.model = model

    def forward(self, ecg: torch.Tensor, ppg: torch.Tensor) -> torch.Tensor:
        out = self.model(ecg, ppg)
        # Returns [B] scalar RR prediction
        return out["rr_pred"].squeeze(-1)


def compute_smoothed_baseline(waveform: torch.Tensor, sigma: float = 62.5) -> torch.Tensor:
    """
    Computes a smoothed reference baseline for biomedical waveforms using Gaussian filtering.
    At 125 Hz, sigma=62.5 samples corresponds to 0.5 seconds, attenuating high-frequency
    cardiac pulses (QRS complexes, systolic peaks) while preserving ultra-low frequency trend.
    
    waveform: Tensor of shape [B, 1, T] or [1, T]
    """
    device = waveform.device
    arr = waveform.detach().cpu().numpy()
    smoothed = np.empty_like(arr)
    # Filter along the time axis (last dimension)
    for b in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            smoothed[b, c] = scipy.ndimage.gaussian_filter1d(arr[b, c], sigma=sigma, mode="reflect")
    return torch.from_numpy(smoothed).to(dtype=waveform.dtype, device=device)


class MultimodalIntegratedGradientsExplainer:
    """
    Computes Integrated Gradients attributions for CardioRespNet.
    Evaluates:
    - ECG-only attribution (PPG held constant at input value)
    - PPG-only attribution (ECG held constant at input value)
    - Joint bimodal attribution (both varying from baseline)
    - Completeness verification and convergence delta checks
    - Baseline sensitivity comparison (Zero vs. Smoothed)
    """

    def __init__(
        self,
        model: CardioRespNet,
        n_steps: int = 50,
        method: str = "gausslegendre"
    ):
        self.model = model
        self.model.eval()
        self.n_steps = n_steps
        self.method = method
        self.wrapper = CardioRespNetRRWrapper(model)
        self.ig = IntegratedGradients(self.wrapper)

    def explain_window(
        self,
        ecg: torch.Tensor,
        ppg: torch.Tensor,
        baseline_type: str = "zero"
    ) -> Dict[str, Any]:
        """
        Computes separate and joint attributions for a single window or batch.
        
        Args:
            ecg: Tensor of shape [B, 1, 3750]
            ppg: Tensor of shape [B, 1, 3750]
            baseline_type: 'zero' or 'smoothed'
            
        Returns:
            Dictionary containing attributions, model outputs, completeness checks,
            and numerical stability metrics.
        """
        assert ecg.dim() == 3 and ppg.dim() == 3, f"Expected 3D tensors [B, 1, T], got {ecg.shape}, {ppg.shape}"
        assert ecg.shape[-1] == 3750 and ppg.shape[-1] == 3750, f"Expected 3750 samples, got {ecg.shape[-1]}"

        device = next(self.model.parameters()).device
        ecg = ecg.to(device)
        ppg = ppg.to(device)

        # 1. Construct baselines
        if baseline_type == "zero":
            baseline_ecg = torch.zeros_like(ecg)
            baseline_ppg = torch.zeros_like(ppg)
        elif baseline_type == "smoothed":
            baseline_ecg = compute_smoothed_baseline(ecg, sigma=62.5)
            baseline_ppg = compute_smoothed_baseline(ppg, sigma=62.5)
        else:
            raise ValueError(f"Unknown baseline_type: {baseline_type}. Use 'zero' or 'smoothed'.")

        # Target predictions
        with torch.no_grad():
            f_input = self.wrapper(ecg, ppg)  # F(x)
            f_baseline_both = self.wrapper(baseline_ecg, baseline_ppg)  # F(x0_both)
            f_baseline_ecg = self.wrapper(baseline_ecg, ppg)  # F(x0_ecg, ppg)
            f_baseline_ppg = self.wrapper(ecg, baseline_ppg)  # F(ecg, x0_ppg)

        # Save previous cudnn state and temporarily disable cuDNN for eval-mode RNN backward
        prev_cudnn = torch.backends.cudnn.enabled
        try:
            torch.backends.cudnn.enabled = False

            # 2. ECG Attribution with PPG held strictly constant
            # Passing baseline=(baseline_ecg, ppg) ensures d(ppg)/d(alpha) = 0 along the path
            attr_ecg_tuple, delta_ecg = self.ig.attribute(
                inputs=(ecg, ppg),
                baselines=(baseline_ecg, ppg),
                n_steps=self.n_steps,
                method=self.method,
                return_convergence_delta=True
            )
            attr_ecg = attr_ecg_tuple[0]  # [B, 1, 3750]

            # 3. PPG Attribution with ECG held strictly constant
            # Passing baseline=(ecg, baseline_ppg) ensures d(ecg)/d(alpha) = 0 along the path
            attr_ppg_tuple, delta_ppg = self.ig.attribute(
                inputs=(ecg, ppg),
                baselines=(ecg, baseline_ppg),
                n_steps=self.n_steps,
                method=self.method,
                return_convergence_delta=True
            )
            attr_ppg = attr_ppg_tuple[1]  # [B, 1, 3750]

            # 4. Joint Attribution (both varying from their baselines)
            attr_joint_tuple, delta_joint = self.ig.attribute(
                inputs=(ecg, ppg),
                baselines=(baseline_ecg, baseline_ppg),
                n_steps=self.n_steps,
                method=self.method,
                return_convergence_delta=True
            )
            attr_joint_ecg = attr_joint_tuple[0]
            attr_joint_ppg = attr_joint_tuple[1]
        finally:
            torch.backends.cudnn.enabled = prev_cudnn

        # 5. Completeness validation: sum(attributions) - (F(input) - F(baseline))
        sum_attr_ecg = attr_ecg.sum(dim=(1, 2))  # [B]
        delta_f_ecg = f_input - f_baseline_ecg    # [B]
        residual_ecg = sum_attr_ecg - delta_f_ecg

        sum_attr_ppg = attr_ppg.sum(dim=(1, 2))  # [B]
        delta_f_ppg = f_input - f_baseline_ppg    # [B]
        residual_ppg = sum_attr_ppg - delta_f_ppg

        sum_attr_joint = (attr_joint_ecg.sum(dim=(1, 2)) + attr_joint_ppg.sum(dim=(1, 2)))  # [B]
        delta_f_joint = f_input - f_baseline_both  # [B]
        residual_joint = sum_attr_joint - delta_f_joint

        # Numerical stability check (finite values)
        is_finite = bool(
            torch.all(torch.isfinite(attr_ecg)) and
            torch.all(torch.isfinite(attr_ppg)) and
            torch.all(torch.isfinite(residual_ecg)) and
            torch.all(torch.isfinite(residual_ppg))
        )

        return {
            "baseline_type": baseline_type,
            "f_input": f_input.detach().cpu().numpy(),
            "f_baseline_both": f_baseline_both.detach().cpu().numpy(),
            "f_baseline_ecg": f_baseline_ecg.detach().cpu().numpy(),
            "f_baseline_ppg": f_baseline_ppg.detach().cpu().numpy(),
            # ECG-only attribution (PPG fixed)
            "attr_ecg": attr_ecg.detach().cpu().numpy(),  # [B, 1, 3750]
            "sum_attr_ecg": sum_attr_ecg.detach().cpu().numpy(),
            "delta_f_ecg": delta_f_ecg.detach().cpu().numpy(),
            "residual_ecg": residual_ecg.detach().cpu().numpy(),
            "convergence_delta_ecg": delta_ecg.detach().cpu().numpy(),
            # PPG-only attribution (ECG fixed)
            "attr_ppg": attr_ppg.detach().cpu().numpy(),  # [B, 1, 3750]
            "sum_attr_ppg": sum_attr_ppg.detach().cpu().numpy(),
            "delta_f_ppg": delta_f_ppg.detach().cpu().numpy(),
            "residual_ppg": residual_ppg.detach().cpu().numpy(),
            "convergence_delta_ppg": delta_ppg.detach().cpu().numpy(),
            # Joint attribution
            "attr_joint_ecg": attr_joint_ecg.detach().cpu().numpy(),
            "attr_joint_ppg": attr_joint_ppg.detach().cpu().numpy(),
            "sum_attr_joint": sum_attr_joint.detach().cpu().numpy(),
            "delta_f_joint": delta_f_joint.detach().cpu().numpy(),
            "residual_joint": residual_joint.detach().cpu().numpy(),
            "convergence_delta_joint": delta_joint.detach().cpu().numpy(),
            # Quality & Stability
            "is_finite": is_finite,
            "n_steps": self.n_steps,
            "method": self.method
        }
