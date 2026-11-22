"""
Controlled Inference-Time Modality Ablation Analysis for CardioRespNet.
Evaluates the model-dependence on individual input modalities (ECG vs. PPG)
under four controlled conditions across the entire BIDMC validation partition (248 windows):
1. Bimodal: Original ECG + Original PPG
2. ECG-only input: ECG retained, PPG replaced with baseline (zero baseline in normalized space)
3. PPG-only input: PPG retained, ECG replaced with baseline (zero baseline in normalized space)
4. Null baseline: Both ECG and PPG replaced with baseline (sanity check)

SCIENTIFIC METHODOLOGY & LIMITATIONS:
- This is an inference-time feature ablation / input-replacement experiment, NOT separately trained unimodal models.
- The bimodal network was trained with joint cross-modal attention; replacing a modality with zeros induces an
  out-of-distribution (OOD) covariate shift at the inputs.
- Performance drops under ablation reflect both modality reliance and sensitivity to OOD input corruption.
- Genuine assessment of unimodal task feasibility requires training dedicated unimodal architectures (future work).
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from src.models.multimodal_rr_net import CardioRespNet
from src.models.dataset import get_bidmc_dataloaders


def evaluate_modality_ablation(
    model: CardioRespNet,
    val_loader: DataLoader,
    device: torch.device
) -> Dict[str, Any]:
    """
    Runs inference-time ablation across all validation windows for the 4 conditions:
    'bimodal', 'ecg_only_ablation', 'ppg_only_ablation', 'null_baseline'.
    
    Computes for each condition:
    - MAE
    - RMSE
    - Bias (mean signed error)
    - Std of Error
    - Prediction drift relative to original bimodal prediction (mean, std, median)
    """
    model.eval()

    conditions = ["bimodal", "ecg_only_ablation", "ppg_only_ablation", "null_baseline"]
    predictions: Dict[str, List[float]] = {c: [] for c in conditions}
    targets: List[float] = []
    masks: List[float] = []
    record_ids: List[str] = []
    window_indices: List[int] = []

    with torch.no_grad():
        for batch in val_loader:
            ecg = batch["ecg"].to(device)  # [B, 1, 3750]
            ppg = batch["ppg"].to(device)  # [B, 1, 3750]
            rr_target = batch["rr_target"].cpu().numpy().flatten()
            rr_mask = batch["rr_mask"].cpu().numpy().flatten()

            targets.extend(rr_target.tolist())
            masks.extend(rr_mask.tolist())
            record_ids.extend(batch["record_id"])
            window_indices.extend(batch["window_index"].cpu().numpy().tolist())

            zeros_ecg = torch.zeros_like(ecg)
            zeros_ppg = torch.zeros_like(ppg)

            # 1. Bimodal
            out_bimodal = model(ecg, ppg)
            pred_bimodal = out_bimodal["rr_pred"].cpu().numpy().flatten().tolist()
            predictions["bimodal"].extend(pred_bimodal)

            # 2. ECG retained, PPG replaced with zero baseline
            out_ecg_only = model(ecg, zeros_ppg)
            pred_ecg_only = out_ecg_only["rr_pred"].cpu().numpy().flatten().tolist()
            predictions["ecg_only_ablation"].extend(pred_ecg_only)

            # 3. PPG retained, ECG replaced with zero baseline
            out_ppg_only = model(zeros_ecg, ppg)
            pred_ppg_only = out_ppg_only["rr_pred"].cpu().numpy().flatten().tolist()
            predictions["ppg_only_ablation"].extend(pred_ppg_only)

            # 4. Both replaced with zero baseline
            out_null = model(zeros_ecg, zeros_ppg)
            pred_null = out_null["rr_pred"].cpu().numpy().flatten().tolist()
            predictions["null_baseline"].extend(pred_null)

    # Compute metrics on valid windows (rr_mask == 1.0)
    arr_targets = np.array(targets)
    arr_masks = np.array(masks) > 0.5
    bimodal_preds = np.array(predictions["bimodal"])

    results = {}
    for cond in conditions:
        preds = np.array(predictions[cond])
        # Metrics vs Ground Truth (valid windows only)
        val_targets = arr_targets[arr_masks]
        val_preds = preds[arr_masks]

        errors = val_preds - val_targets
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        bias = float(np.mean(errors))
        std_err = float(np.std(errors))

        # Prediction drift relative to bimodal
        drift = preds - bimodal_preds
        drift_mean = float(np.mean(drift))
        drift_std = float(np.std(drift))
        drift_abs_median = float(np.median(np.abs(drift)))

        results[cond] = {
            "mae_bpm": mae,
            "rmse_bpm": rmse,
            "bias_bpm": bias,
            "std_error_bpm": std_err,
            "drift_mean_bpm": drift_mean,
            "drift_std_bpm": drift_std,
            "drift_abs_median_bpm": drift_abs_median,
            "total_windows_evaluated": int(len(preds)),
            "valid_windows_evaluated": int(np.sum(arr_masks))
        }

    summary = {
        "conditions": results,
        "methodology": {
            "type": "Inference-time feature replacement / ablation",
            "baseline_used": "Zero vector in z-score normalized space",
            "validation_windows": len(targets),
            "valid_ground_truth_windows": int(np.sum(arr_masks)),
            "notes": (
                "Evaluates model resilience and reliance on each modality under input zeroing. "
                "Noticeable degradation reflects both modality dependence and OOD input shock. "
                "Does NOT represent dedicated unimodal training."
            )
        }
    }
    return summary
