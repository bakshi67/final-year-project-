"""
Cross-Modal Attention Analysis module for CardioRespNet.
Extracts and analyzes the 4-head cross-modal attention maps between ECG and PPG
across the 118 decimated temporal frames (corresponding to 30 seconds of physiological waveforms):
- ECG-to-PPG attention maps (query: ECG, key/value: PPG)
- PPG-to-ECG attention maps (query: PPG, key/value: ECG)
- Per-head attention distribution, entropy, and temporal dispersion
- Cross-window comparison across selected validation cases

SCIENTIFIC CAVEAT:
Attention weights represent learned query-key similarity matrices in latent space, NOT causal importance
or faithful feature attribution. Attention maps should be viewed as routing weights rather than explanations.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from src.models.multimodal_rr_net import CardioRespNet


def extract_cross_modal_attention(
    model: CardioRespNet,
    ecg: torch.Tensor,
    ppg: torch.Tensor
) -> Dict[str, np.ndarray]:
    """
    Runs model in eval mode and extracts raw 4-head attention weights.
    
    Inputs:
        ecg: [1, 1, 3750] or [B, 1, 3750]
        ppg: [1, 1, 3750] or [B, 1, 3750]
        
    Outputs:
        Dictionary containing:
        - ecg_to_ppg: array of shape [B, 4, 118, 118]
        - ppg_to_ecg: array of shape [B, 4, 118, 118]
        - temporal_positions: 118
        - num_heads: 4
    """
    model.eval()
    device = next(model.parameters()).device
    ecg = ecg.to(device)
    ppg = ppg.to(device)

    with torch.no_grad():
        out = model(ecg, ppg, return_attn_weights=True)

    attn_dict = out["attention_weights"]
    ecg_to_ppg = attn_dict["ecg_to_ppg"].cpu().numpy()  # [B, 4, 118, 118]
    ppg_to_ecg = attn_dict["ppg_to_ecg"].cpu().numpy()  # [B, 4, 118, 118]

    return {
        "ecg_to_ppg": ecg_to_ppg,
        "ppg_to_ecg": ppg_to_ecg,
        "num_heads": ecg_to_ppg.shape[1],
        "temporal_frames": ecg_to_ppg.shape[2],
        "batch_size": ecg_to_ppg.shape[0]
    }


def compute_attention_metrics(attention_matrix: np.ndarray) -> Dict[str, float]:
    """
    Computes statistical and structural metrics on an attention matrix of shape [4, 118, 118]:
    - entropy per head: measure of dispersion across keys
    - diagonal concentration: fraction of attention mass falling along main diagonal (|i - j| <= 3)
    - head variance: variance of attention distributions across the 4 heads
    """
    assert attention_matrix.ndim == 3, f"Expected [4, 118, 118], got {attention_matrix.shape}"
    num_heads, seq_len, _ = attention_matrix.shape

    eps = 1e-12
    # Entropy: - sum(p * log(p)) along key dimension (axis=2)
    p = np.clip(attention_matrix, eps, 1.0)
    entropy_per_pos = -np.sum(p * np.log(p), axis=2)  # [4, 118]
    mean_entropy_per_head = np.mean(entropy_per_pos, axis=1)  # [4]
    max_possible_entropy = np.log(seq_len)  # ln(118) approx 4.77

    # Diagonal concentration (|i - j| <= 3 frames, ~0.76 sec at 118 frames for 30s)
    diag_mask = np.abs(np.arange(seq_len)[:, None] - np.arange(seq_len)[None, :]) <= 3
    diag_mass_per_head = np.mean(attention_matrix[:, diag_mask], axis=1) if np.any(diag_mask) else np.zeros(num_heads)

    return {
        "mean_entropy_per_head": mean_entropy_per_head.tolist(),
        "overall_mean_entropy": float(np.mean(mean_entropy_per_head)),
        "normalized_entropy": float(np.mean(mean_entropy_per_head) / max_possible_entropy),
        "mean_diagonal_concentration": float(np.mean(diag_mass_per_head)),
        "head_variance": float(np.var(mean_entropy_per_head))
    }
