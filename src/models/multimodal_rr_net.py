"""
Multimodal Cardio-Respiratory Neural Network (CardioRespNet).
Estimates continuous respiratory rate and respiratory modulation from ECG and PPG waveforms.
Designed for low-VRAM deployment (RTX 3050 Laptop GPU, 4 GB VRAM).
Components:
1. 1D-CNN ECG feature extractor (RIAM & RSA features)
2. 1D-CNN PPG feature extractor (RIIV, RIPAM, RIPWM features)
3. Cross-Modal Attention Fusion
4. Bidirectional GRU temporal envelope encoder
5. Continuous RR regression and uncertainty heads
6. Optional contextual SpO2 branch (for BIDMC-only experiments)
"""

import math
from typing import Dict, Any, Tuple, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DBlock(nn.Module):
    """Residual 1D Convolutional Block with LayerNorm, GELU, and Dropout."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7, stride: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(p=0.15)

        # Shortcut projection if dimensions change
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        out = self.act(out + res)
        return out


class WaveformBranch1D(nn.Module):
    """
    1D-CNN feature backbone for raw/filtered physiological waveforms.
    Downsamples a 125 Hz sequence (e.g. 3,750 samples for 30s) by factor of 32
    into 117 temporal feature frames of dimension d_model.
    """

    def __init__(self, in_channels: int = 1, d_model: int = 64, kernel_sizes: Tuple[int, ...] = (7, 5, 5, 3, 3)):
        super().__init__()
        channels = [16, 32, 48, 64, d_model]
        layers = []
        in_c = in_channels
        for out_c, k_size in zip(channels, kernel_sizes):
            layers.append(Conv1DBlock(in_c, out_c, kernel_size=k_size, stride=2))
            in_c = out_c
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [B, 1, T] -> Output: [B, d_model, T // 32]
        return self.network(x)


class CrossModalAttention(nn.Module):
    """
    Bidirectional Cross-Modal Attention mechanism.
    Allows ECG features to query PPG features and vice-versa, dynamically
    weighting salient respiratory-induced cardiac modulations.
    """

    def __init__(self, d_model: int = 64, num_heads: int = 4):
        super().__init__()
        self.attn_ecg_to_ppg = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.attn_ppg_to_ecg = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.norm_ecg = nn.LayerNorm(d_model)
        self.norm_ppg = nn.LayerNorm(d_model)

    def forward(
        self,
        feat_ecg: torch.Tensor,
        feat_ppg: torch.Tensor,
        return_attn_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        # Input shapes: [B, d_model, T] -> Transpose to [B, T, d_model]
        ecg_seq = feat_ecg.transpose(1, 2)
        ppg_seq = feat_ppg.transpose(1, 2)

        # Cross-attention: ECG queries PPG, PPG queries ECG
        out_ecg, weights_ecg_to_ppg = self.attn_ecg_to_ppg(
            query=ecg_seq,
            key=ppg_seq,
            value=ppg_seq,
            need_weights=return_attn_weights,
            average_attn_weights=False
        )
        out_ppg, weights_ppg_to_ecg = self.attn_ppg_to_ecg(
            query=ppg_seq,
            key=ecg_seq,
            value=ecg_seq,
            need_weights=return_attn_weights,
            average_attn_weights=False
        )

        fused_ecg = self.norm_ecg(ecg_seq + out_ecg)
        fused_ppg = self.norm_ppg(ppg_seq + out_ppg)

        # Concatenate across feature dimension: [B, T, 2 * d_model]
        fused = torch.cat([fused_ecg, fused_ppg], dim=-1)
        if return_attn_weights:
            attn_dict = {
                "ecg_to_ppg": weights_ecg_to_ppg,  # [B, num_heads, T, T]
                "ppg_to_ecg": weights_ppg_to_ecg   # [B, num_heads, T, T]
            }
            return fused, attn_dict
        return fused


class CardioRespNet(nn.Module):
    """
    Multimodal Deep Learning Architecture for Respiratory Rate Estimation.
    Input:
      ecg: [B, 1, T_wf] (125 Hz waveform)
      ppg: [B, 1, T_wf] (125 Hz waveform)
      spo2: Optional [B, 1, T_num] (1 Hz numeric, BIDMC only)
    Output:
      rr_pred: Continuous estimated Respiratory Rate [B, 1] in bpm
      uncertainty: Predictive log-variance [B, 1]
      temporal_resp_phase: Temporal respiratory modulation profile [B, T_latent]
    """

    def __init__(
        self,
        d_model: int = 64,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        use_spo2_context: bool = False
    ):
        super().__init__()
        self.d_model = d_model
        self.use_spo2_context = use_spo2_context

        # 1. Waveform branches
        self.ecg_branch = WaveformBranch1D(in_channels=1, d_model=d_model, kernel_sizes=(7, 5, 5, 3, 3))
        self.ppg_branch = WaveformBranch1D(in_channels=1, d_model=d_model, kernel_sizes=(9, 7, 5, 3, 3))

        # 2. Cross-Modal Fusion
        self.cross_modal_fusion = CrossModalAttention(d_model=d_model, num_heads=4)
        fused_dim = d_model * 2  # 128

        # 3. Optional contextual SpO2 projection (1 Hz numeric, BIDMC only)
        if use_spo2_context:
            self.spo2_encoder = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1)
            )
            fused_dim += 16

        # 4. Bidirectional GRU Sequence Encoder (captures respiratory cycles ~0.1 - 0.4 Hz)
        self.gru = nn.GRU(
            input_size=d_model * 2,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.15 if gru_layers > 1 else 0.0
        )
        gru_out_dim = gru_hidden * 2  # 128

        # 5. Output Heads
        # A. Respiratory Rate (bpm) regression head
        self.rr_head = nn.Sequential(
            nn.Linear(gru_out_dim, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1)
        )

        # B. Aleatoric Uncertainty Head (predicts log-variance for confidence calibration)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(gru_out_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # C. Temporal Respiratory Phase Profile (optional dense modulation)
        self.phase_head = nn.Conv1d(gru_out_dim, 1, kernel_size=1)

    def forward(
        self,
        ecg: torch.Tensor,
        ppg: torch.Tensor,
        spo2: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False
    ) -> Dict[str, Any]:
        """
        Forward pass.
        ecg: [Batch, 1, Seq_len]
        ppg: [Batch, 1, Seq_len]
        """
        # Feature extraction
        feat_ecg = self.ecg_branch(ecg)  # [B, d_model, T_latent]
        feat_ppg = self.ppg_branch(ppg)  # [B, d_model, T_latent]

        # Cross-modal attention fusion
        if return_attn_weights:
            fused_seq, attn_maps = self.cross_modal_fusion(feat_ecg, feat_ppg, return_attn_weights=True)
        else:
            fused_seq = self.cross_modal_fusion(feat_ecg, feat_ppg, return_attn_weights=False)
            attn_maps = None

        # Temporal sequence encoding
        gru_out, _ = self.gru(fused_seq)  # [B, T_latent, 2*gru_hidden]

        # Global temporal pooling for window-level RR regression
        pooled = torch.mean(gru_out, dim=1)  # [B, gru_out_dim]

        # Predict continuous RR (scaled to physiological range 4-60 bpm)
        raw_rr = self.rr_head(pooled)
        # Bounded scaling: RR = 4.0 + 56.0 * Sigmoid(raw_rr)
        rr_pred = 4.0 + 56.0 * torch.sigmoid(raw_rr)

        # Predict log-variance (uncertainty)
        log_var = self.uncertainty_head(pooled)

        # Temporal respiratory phase modulation
        phase_profile = self.phase_head(gru_out.transpose(1, 2)).squeeze(1)  # [B, T_latent]

        out_dict = {
            "rr_pred": rr_pred,
            "log_variance": log_var,
            "phase_profile": phase_profile,
            "latent_representation": pooled
        }
        if return_attn_weights:
            out_dict["attention_weights"] = attn_maps
        return out_dict

    def count_parameters(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2)
    total_params = model.count_parameters()
    print("=" * 60)
    print("CARDIORESPNET ARCHITECTURE VERIFICATION")
    print("=" * 60)
    print(f"Total Trainable Parameters: {total_params:,}")
    print(f"Model Memory Footprint:     {total_params * 4 / (1024 * 1024):.2f} MB")

    # Simulate 30-second window at 125 Hz (3,750 samples)
    batch_size = 8
    seq_len = 3750
    dummy_ecg = torch.randn(batch_size, 1, seq_len)
    dummy_ppg = torch.randn(batch_size, 1, seq_len)

    with torch.no_grad():
        out = model(dummy_ecg, dummy_ppg)

    print("\nTensor Shape Verifications:")
    print(f"  Input ECG Shape:          {dummy_ecg.shape}")
    print(f"  Input PPG Shape:          {dummy_ppg.shape}")
    print(f"  Output RR Shape:          {out['rr_pred'].shape} (Range: [{out['rr_pred'].min():.1f}, {out['rr_pred'].max():.1f}] bpm)")
    print(f"  Output Uncertainty Shape: {out['log_variance'].shape}")
    print(f"  Latent Features Shape:    {out['latent_representation'].shape}")
    print("=" * 60)
