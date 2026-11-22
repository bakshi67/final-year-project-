"""
Explainable AI (XAI) and Interpretability module for CardioRespNet.
Includes:
- Integrated Gradients with Captum (zero and smoothed baselines, completeness checks)
- Physiological Signal Grounding (ECG R-peak and PPG pulse peak concentration analysis)
- Controlled Modality Ablation (inference-time input ablation across validation partition)
- Cross-Modal Attention Analysis (4-head bidirectional attention maps across 118 frames)
"""

from src.xai.integrated_gradients import (
    CardioRespNetRRWrapper,
    compute_smoothed_baseline,
    MultimodalIntegratedGradientsExplainer,
)
from src.xai.signal_grounding import (
    detect_ecg_rpeaks,
    detect_ppg_pulse_peaks,
    compute_peak_roi_mask,
    quantify_peak_attribution_concentration,
    analyze_ecg_grounding,
    analyze_ppg_grounding,
)
from src.xai.modality_ablation import evaluate_modality_ablation
from src.xai.attention_analysis import extract_cross_modal_attention, compute_attention_metrics

__all__ = [
    "CardioRespNetRRWrapper",
    "compute_smoothed_baseline",
    "MultimodalIntegratedGradientsExplainer",
    "detect_ecg_rpeaks",
    "detect_ppg_pulse_peaks",
    "compute_peak_roi_mask",
    "quantify_peak_attribution_concentration",
    "analyze_ecg_grounding",
    "analyze_ppg_grounding",
    "evaluate_modality_ablation",
    "extract_cross_modal_attention",
    "compute_attention_metrics",
]
