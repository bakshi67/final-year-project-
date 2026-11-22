"""
Scientifically Appropriate Multi-Task Loss Functions for CardioRespNet.
Components:
1. Gaussian Negative Log-Likelihood Loss (with clamped log-variance for numerical stability)
   for continuous RR estimation and aleatoric uncertainty learning.
2. Masked Mean Squared Error Loss for auxiliary temporal respiratory phase profile learning.
3. Explicit loss masking so invalid targets receive zero gradient updates.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CardioRespMultiTaskLoss(nn.Module):
    """
    Multi-Task Loss for CardioRespNet.
    
    Loss = lambda_rr * L_NLL(rr) + lambda_phase * L_MSE(phase)
    
    where:
    - L_NLL is Gaussian Negative Log-Likelihood with clamped log-variance:
        L_NLL = 0.5 * exp(-s) * (y - y_hat)^2 + 0.5 * s
        s = clamp(log_variance, min=-4.0, max=4.0)
    - L_MSE is the mean squared error between predicted and target phase profiles (118 frames).
    - Masks (rr_mask, phase_mask) ensure windows without valid reference targets do not contribute.
    """

    def __init__(
        self,
        weight_rr: float = 1.0,
        weight_phase: float = 0.25,
        min_log_var: float = -4.0,
        max_log_var: float = 4.0,
        eps: float = 1e-6
    ):
        super().__init__()
        self.weight_rr = weight_rr
        self.weight_phase = weight_phase
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var
        self.eps = eps

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Computes masked multi-task loss.
        """
        # 1. RR NLL Loss
        pred_rr = model_outputs["rr_pred"]  # [B, 1]
        log_var = model_outputs["log_variance"]  # [B, 1]
        target_rr = batch["rr_target"]  # [B, 1]
        rr_mask = batch["rr_mask"]  # [B, 1]

        # Numerically stable clamping of log variance
        clamped_log_var = torch.clamp(log_var, min=self.min_log_var, max=self.max_log_var)
        precision = torch.exp(-clamped_log_var)

        sq_error = (pred_rr - target_rr) ** 2
        elementwise_nll = 0.5 * precision * sq_error + 0.5 * clamped_log_var

        # Mask invalid targets
        valid_rr_count = torch.sum(rr_mask)
        if valid_rr_count > 0:
            loss_rr = torch.sum(elementwise_nll * rr_mask) / (valid_rr_count + self.eps)
        else:
            loss_rr = torch.tensor(0.0, device=pred_rr.device)

        # 2. Auxiliary Respiratory Phase Profile Loss
        loss_phase = torch.tensor(0.0, device=pred_rr.device)
        valid_phase_count = torch.tensor(0.0, device=pred_rr.device)

        if self.weight_phase > 0.0 and "phase_profile" in model_outputs and "phase_target" in batch:
            pred_phase = model_outputs["phase_profile"]  # [B, 118]
            target_phase = batch["phase_target"]  # [B, 118]
            phase_mask = batch["phase_mask"]  # [B, 1]

            # Per-sample MSE over temporal dimension
            sample_phase_mse = torch.mean((pred_phase - target_phase) ** 2, dim=-1, keepdim=True)  # [B, 1]
            valid_phase_count = torch.sum(phase_mask)
            if valid_phase_count > 0:
                loss_phase = torch.sum(sample_phase_mse * phase_mask) / (valid_phase_count + self.eps)

        # 3. Weighted Total Loss
        total_loss = self.weight_rr * loss_rr + self.weight_phase * loss_phase

        return {
            "total_loss": total_loss,
            "rr_loss": loss_rr,
            "phase_loss": loss_phase,
            "valid_rr_samples": valid_rr_count,
            "valid_phase_samples": valid_phase_count
        }
