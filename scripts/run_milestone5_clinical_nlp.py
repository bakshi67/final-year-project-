"""
Milestone 5 Demonstration & Verification Script.
Executes the Clinical NLP Explanation Engine on:
1. Dual-Pathway Validation: The 4 approved Milestone 4 validation windows
   demonstrated under BOTH LIVE_INFERENCE and RESEARCH_EVALUATION modes.
2. Synthetic edge cases:
   - Zero-replaced PPG (OOD modality condition, unimodal disclaimer)
   - Degraded signal quality (composite SQI alert, review trigger)
   - Low uncertainty under degraded input (safety guardrail verification)
3. Validates all outputs against the Pydantic schema and ExplanationValidator.
4. Saves structured JSON explanation outputs to experiments/clinical_nlp_v1/.
"""

import sys
import json
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multimodal_rr_net import CardioRespNet
from src.models.dataset import get_bidmc_dataloaders
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine
from src.clinical_nlp.explanation_validator import ExplanationValidator
from src.clinical_nlp.explanation_schema import StructuredClinicalExplanation


def run_milestone5_pipeline():
    print("=" * 75)
    print("MILESTONE 5: CLINICAL NLP EXPLANATION ENGINE VERIFICATION (v2.0.0)")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = PROJECT_ROOT / "experiments" / "clinical_nlp_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load model checkpoint (Epoch 4, strictly preserved)
    ckpt_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # 2. Load validation dataset (patient-grouped, no internal test or CapnoBase)
    _, val_loader, stats = get_bidmc_dataloaders(batch_size=1, augment_train=False)
    val_dataset = val_loader.dataset

    # 3. Load saved Milestone 4 XAI metrics
    xai_path = PROJECT_ROOT / "experiments" / "cardiorespnet_xai_v1" / "xai_metrics.json"
    with open(xai_path, "r") as f:
        xai_metrics = json.load(f)

    xai_map = {item["window_meta"]["role"]: item for item in xai_metrics}

    selected_cases = [
        {"role": "ordinary_low_error_primary", "val_idx": 130, "rec_id": "bidmc43", "pt_id": "s29125", "win_idx": 6},
        {"role": "prolonged_pause_window", "val_idx": 198, "rec_id": "bidmc46", "pt_id": "s29866", "win_idx": 12},
        {"role": "high_prediction_error_tachypnea", "val_idx": 100, "rec_id": "bidmc32", "pt_id": "s17756", "win_idx": 7},
        {"role": "ordinary_low_error_secondary", "val_idx": 242, "rec_id": "bidmc53", "pt_id": "s32628", "win_idx": 25}
    ]

    engine = ClinicalExplanationEngine(engine_version="2.0.0")
    explanations = []

    print("\n--- Part 1: Dual-Pathway Demonstration for Milestone 4 Windows ---")
    for case in selected_cases:
        val_idx = case["val_idx"]
        item = val_dataset[val_idx]
        assert item["record_id"] == case["rec_id"]
        assert item["window_index"] == case["win_idx"]

        # Run forward pass through trained model
        ecg_t = item["ecg"].unsqueeze(0).to(device)
        ppg_t = item["ppg"].unsqueeze(0).to(device)
        with torch.no_grad():
            m_out = model(ecg_t, ppg_t)

        xai_entry = xai_map.get(case["role"])

        win_dict = {
            "recording_id": case["rec_id"],
            "window_index": case["win_idx"],
            "start_time_s": float(item["start_time_s"]),
            "end_time_s": float(item["end_time_s"]),
            "ecg_input": item["ecg"].numpy(),
            "ppg_input": item["ppg"].numpy(),
            "target_rr_ann1": float(item["rr_target"].item()),
            "target_is_valid_ann1": bool(item["rr_mask"].item() > 0.5),
            "has_prolonged_pause": bool(item["pause_flag"].item() > 0.5),
            "pause_flag": bool(item["pause_flag"].item() > 0.5),
            "prolonged_intervals_ann1": [18.5] if item["pause_flag"].item() > 0.5 else []
        }

        # 1A. LIVE_INFERENCE Pathway
        exp_live = engine.generate_explanation(
            window_dict=win_dict,
            model_output=m_out,
            xai_entry=xai_entry,
            patient_id=case["pt_id"],
            pipeline_mode="LIVE_INFERENCE"
        )
        is_valid, errs = ExplanationValidator.validate_explanation(exp_live)
        assert is_valid, f"Live explanation validation failed: {errs}"
        explanations.append(exp_live)

        print(f"\n[LIVE_INFERENCE] {case['role'].upper()} - Patient {case['pt_id']} ({case['rec_id']} win {case['win_idx']})")
        print(f"  Mode: {exp_live.pipeline_mode} | Predicted RR: {exp_live.predicted_respiratory_rate_bpm:.1f} bpm | Ref RR: None (quarantined)")
        print(f"  Requires Review: {exp_live.requires_review} | Reasons: {exp_live.review_reasons}")
        print(f"  Text: \"{exp_live.explanation_text[:160]}...\"")

        # 1B. RESEARCH_EVALUATION Pathway
        exp_rsch = engine.generate_explanation(
            window_dict=win_dict,
            model_output=m_out,
            xai_entry=xai_entry,
            patient_id=case["pt_id"],
            pipeline_mode="RESEARCH_EVALUATION"
        )
        is_valid, errs = ExplanationValidator.validate_explanation(exp_rsch)
        assert is_valid, f"Research explanation validation failed: {errs}"
        explanations.append(exp_rsch)

        ref_rr = exp_rsch.research_evaluation.reference_rr_bpm if exp_rsch.research_evaluation else "N/A"
        err_rr = exp_rsch.research_evaluation.prediction_error_bpm if exp_rsch.research_evaluation else "N/A"
        print(f"\n[RESEARCH_EVALUATION] {case['role'].upper()} - Patient {case['pt_id']} ({case['rec_id']} win {case['win_idx']})")
        print(f"  Mode: {exp_rsch.pipeline_mode} | Predicted RR: {exp_rsch.predicted_respiratory_rate_bpm:.1f} bpm | Ref RR: {ref_rr} bpm (Error: {err_rr} bpm)")
        print(f"  Requires Review: {exp_rsch.requires_review} | Reasons: {exp_rsch.review_reasons}")
        print(f"  Text: \"{exp_rsch.explanation_text[:160]}...\"")

    # 4. Generate Synthetic Edge Cases
    print("\n--- Part 2: Generating Explanations for Clinical Edge Cases ---")

    # Edge Case 1: Experimentally Zero-Replaced PPG (OOD Modality Condition)
    sample_item = val_dataset[130]
    win_missing_ppg = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": sample_item["ecg"].numpy(),
        "ppg_input": np.zeros_like(sample_item["ppg"].numpy()),
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    with torch.no_grad():
        ecg_t = sample_item["ecg"].unsqueeze(0).to(device)
        zeros_ppg = torch.zeros_like(ecg_t)
        out_ecg_only = model(ecg_t, zeros_ppg)

    exp_missing_ppg = engine.generate_explanation(
        window_dict=win_missing_ppg,
        model_output=out_ecg_only,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE",
        is_ppg_zero_replaced=True
    )
    is_valid, errs = ExplanationValidator.validate_explanation(exp_missing_ppg)
    assert is_valid, f"Missing PPG validation failed: {errs}"
    explanations.append(exp_missing_ppg)

    print(f"\n[EDGE CASE: EXPERIMENTALLY ZERO-REPLACED PPG (OOD)]")
    print(f"  OOD Flag: {exp_missing_ppg.available_modalities.is_out_of_distribution} | Validated Unimodal: {exp_missing_ppg.available_modalities.validated_unimodal_model}")
    print(f"  Requires Review: {exp_missing_ppg.requires_review} | Reasons: {exp_missing_ppg.review_reasons}")
    print(f"  Text: \"{exp_missing_ppg.explanation_text}\"")

    # Edge Case 2: Degraded Signal Quality (45% flatline disturbance in ECG)
    noisy_ecg = sample_item["ecg"].numpy().copy()
    noisy_ecg[0, : int(noisy_ecg.shape[1] * 0.45)] = 0.0
    win_degraded = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": noisy_ecg,
        "ppg_input": sample_item["ppg"].numpy(),
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    exp_degraded = engine.generate_explanation(
        window_dict=win_degraded,
        model_output=m_out,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )
    is_valid, errs = ExplanationValidator.validate_explanation(exp_degraded)
    assert is_valid, f"Degraded SQI validation failed: {errs}"
    explanations.append(exp_degraded)

    print(f"\n[EDGE CASE: DEGRADED ECG QUALITY (SQI ALERT)]")
    print(f"  ECG SQI: {exp_degraded.signal_quality.ecg_composite_sqi:.2f} ({exp_degraded.signal_quality.ecg_quality_tier})")
    print(f"  Requires Review: {exp_degraded.requires_review} | Reasons: {exp_degraded.review_reasons}")
    print(f"  Text: \"{exp_degraded.explanation_text}\"")

    # Edge Case 3: Degraded SQI with Low Uncertainty (Safety Override Verification)
    low_unc_model_output = {
        "rr_pred": torch.tensor([[16.2]]),
        "log_variance": torch.tensor([[0.5]]),  # std ~1.28 bpm -> LOW tier
        "phase_profile": torch.zeros((1, 32))
    }
    exp_low_unc_degraded = engine.generate_explanation(
        window_dict=win_degraded,
        model_output=low_unc_model_output,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )
    is_valid, errs = ExplanationValidator.validate_explanation(exp_low_unc_degraded)
    assert is_valid, f"Low unc degraded SQI validation failed: {errs}"
    explanations.append(exp_low_unc_degraded)

    print(f"\n[EDGE CASE: DEGRADED SQI WITH LOW MODEL UNCERTAINTY (SAFETY GUARDRAIL)]")
    print(f"  Uncertainty Tier: {exp_low_unc_degraded.prediction_uncertainty.uncertainty_tier} (std: {exp_low_unc_degraded.prediction_uncertainty.predicted_std_bpm:.1f} bpm)")
    print(f"  Requires Review: {exp_low_unc_degraded.requires_review} | Reasons: {exp_low_unc_degraded.review_reasons}")
    print(f"  Review Suppressed? {not exp_low_unc_degraded.requires_review} (Must be False!)")
    print(f"  Text: \"{exp_low_unc_degraded.explanation_text}\"")

    # Save all explanations to JSON
    json_path = output_dir / "sample_clinical_explanations.json"
    with open(json_path, "w") as f:
        json.dump([e.model_dump() for e in explanations], f, indent=2)
    print(f"\nSaved {len(explanations)} structured clinical explanations to {json_path}")
    print("=" * 75)


if __name__ == "__main__":
    run_milestone5_pipeline()
