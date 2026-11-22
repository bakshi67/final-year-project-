"""
Explanation Generator for Clinical NLP Engine.
Orchestrates:
1. Strict pathway execution: LIVE_INFERENCE vs. RESEARCH_EVALUATION
2. Evidence extraction with OOD detection and zero-replacement tracking
3. Deterministic narrative construction via evidence-grounded templates
4. Rigorous post-generation validation and numerical provenance checking
5. Output of validated StructuredClinicalExplanation
"""

import sys
import uuid
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Literal
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clinical_nlp.explanation_schema import StructuredClinicalExplanation
from src.clinical_nlp.evidence_extractor import EvidenceExtractor
from src.clinical_nlp.clinical_templates import (
    render_prediction_lead,
    render_signal_quality_section,
    render_uncertainty_section,
    render_attribution_section,
    render_pause_alert_section,
    render_range_observation,
    render_research_evaluation_section,
    render_clinical_disclaimer,
)
from src.clinical_nlp.explanation_validator import ExplanationValidator


class ClinicalExplanationEngine:
    """
    Main engine for transforming CardioRespNet outputs and XAI artifacts
    into structured, auditable clinical explanations.
    Guarantees strict isolation between live clinical inference and research benchmarking.
    """

    def __init__(self, engine_version: str = "2.0.0"):
        self.engine_version = engine_version

    def generate_explanation(
        self,
        window_dict: Dict[str, Any],
        model_output: Dict[str, Any],
        xai_entry: Optional[Dict[str, Any]] = None,
        patient_id: Optional[str] = None,
        event_id: Optional[str] = None,
        pipeline_mode: Literal["LIVE_INFERENCE", "RESEARCH_EVALUATION"] = "LIVE_INFERENCE",
        is_ecg_zero_replaced: bool = False,
        is_ppg_zero_replaced: bool = False
    ) -> StructuredClinicalExplanation:
        """
        Generates a validated StructuredClinicalExplanation.
        
        Args:
            window_dict: Dictionary containing window metadata and input waveforms
            model_output: Dictionary containing CardioRespNet outputs (rr_pred, log_variance)
            xai_entry: Optional XAI metrics dictionary from Integrated Gradients
            patient_id: Optional patient identifier
            event_id: Optional unique event ID
            pipeline_mode: 'LIVE_INFERENCE' (default) or 'RESEARCH_EVALUATION'
            is_ecg_zero_replaced: True if ECG was experimentally zeroed (ablation)
            is_ppg_zero_replaced: True if PPG was experimentally zeroed (ablation)
        """
        rec_id = str(window_dict.get("recording_id", "unknown_rec"))
        win_idx = int(window_dict.get("window_index", 0))
        start_time_s = float(window_dict.get("start_time_s", 0.0))
        end_time_s = float(window_dict.get("end_time_s", start_time_s + 30.0))
        duration_s = float(end_time_s - start_time_s)

        if event_id is None:
            prefix = "live" if pipeline_mode == "LIVE_INFERENCE" else "rsch"
            event_id = f"evt_{prefix}_{rec_id}_w{win_idx}_{uuid.uuid4().hex[:8]}"

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # 1. Extract Waveforms and Raw Inputs
        ecg_input = window_dict.get("ecg_input")
        ppg_input = window_dict.get("ppg_input")

        ecg_arr = np.squeeze(ecg_input) if isinstance(ecg_input, np.ndarray) else None
        ppg_arr = np.squeeze(ppg_input) if isinstance(ppg_input, np.ndarray) else None

        # 2. Extract SQI First (needed for modality classification)
        sqi = EvidenceExtractor.extract_signal_quality(ecg_arr, ppg_arr)

        # 3. Extract Modality Availability with OOD detection
        modalities = EvidenceExtractor.extract_modality_availability(
            ecg_input=ecg_arr,
            ppg_input=ppg_arr,
            ecg_sqi_tier=sqi.ecg_quality_tier,
            ppg_sqi_tier=sqi.ppg_quality_tier,
            is_ecg_zero_replaced=is_ecg_zero_replaced,
            is_ppg_zero_replaced=is_ppg_zero_replaced
        )

        # 4. Extract Model Outputs
        raw_rr_pred = model_output.get("rr_pred")
        if raw_rr_pred is not None:
            if hasattr(raw_rr_pred, "item"):
                predicted_rr = float(raw_rr_pred.item())
            else:
                predicted_rr = float(raw_rr_pred)
            predicted_rr = round(predicted_rr, 2)
        else:
            predicted_rr = None

        raw_log_var = model_output.get("log_variance")
        if raw_log_var is not None and hasattr(raw_log_var, "item"):
            raw_log_var = float(raw_log_var.item())
        uncertainty = EvidenceExtractor.extract_model_uncertainty(raw_log_var)

        # 5. Extract XAI, Pause Evidence, and Research Evaluation
        attribution = EvidenceExtractor.extract_attribution_observations(xai_entry)
        pause_evidence = EvidenceExtractor.extract_prolonged_pause_evidence(window_dict, pipeline_mode=pipeline_mode)
        research_eval = EvidenceExtractor.extract_research_evaluation(predicted_rr, window_dict, pipeline_mode=pipeline_mode)

        # 6. Assemble Review Triggers
        review_reasons = []
        if modalities.is_out_of_distribution:
            review_reasons.append("OUT_OF_DISTRIBUTION_MODALITY_CONDITION")
        if modalities.ecg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED":
            review_reasons.append("ECG_EXPERIMENTALLY_ZERO_REPLACED")
        if modalities.ppg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED":
            review_reasons.append("PPG_EXPERIMENTALLY_ZERO_REPLACED")
        if not sqi.is_usable:
            review_reasons.append("COMPROMISED_SIGNAL_QUALITY")
        if pause_evidence.requires_clinical_review:
            review_reasons.append("PROLONGED_RESPIRATORY_PAUSE_FLAG")
        if uncertainty.uncertainty_tier == "ELEVATED":
            review_reasons.append("ELEVATED_PREDICTIVE_UNCERTAINTY")
        if research_eval and research_eval.is_high_error_window:
            review_reasons.append("HIGH_BENCHMARK_ERROR")

        requires_review = len(review_reasons) > 0

        # 7. Construct Narrative Paragraphs
        paragraphs = []
        paragraphs.append(render_prediction_lead(predicted_rr, duration_s, start_time_s, end_time_s, rec_id, modalities))
        paragraphs.append(render_signal_quality_section(sqi, modalities))
        paragraphs.append(render_uncertainty_section(uncertainty, modalities, sqi))

        if attribution is not None:
            attr_text = render_attribution_section(attribution)
            if attr_text:
                paragraphs.append(attr_text)

        pause_text = render_pause_alert_section(pause_evidence, pipeline_mode=pipeline_mode)
        if pause_text:
            paragraphs.append(pause_text)

        range_text = render_range_observation(predicted_rr)
        if range_text:
            paragraphs.append(range_text)

        res_text = render_research_evaluation_section(research_eval, pipeline_mode=pipeline_mode)
        if res_text:
            paragraphs.append(res_text)

        paragraphs.append(render_clinical_disclaimer())

        explanation_text = " ".join(p.strip() for p in paragraphs if p and p.strip())

        # 8. Compile Evidence References and Limitations
        evidence_refs = [
            f"recording:{rec_id}",
            f"window_index:{win_idx}",
            f"time_span:{start_time_s:.1f}s-{end_time_s:.1f}s",
            "model_architecture:CardioRespNet_v1",
            f"pipeline_mode:{pipeline_mode}"
        ]
        if sqi.ecg_composite_sqi is not None:
            evidence_refs.append(f"ecg_sqi:{sqi.ecg_composite_sqi:.2f}")
        if sqi.ppg_composite_sqi is not None:
            evidence_refs.append(f"ppg_sqi:{sqi.ppg_composite_sqi:.2f}")
        if uncertainty.predicted_std_bpm is not None:
            evidence_refs.append(f"uncertainty_std_bpm:{uncertainty.predicted_std_bpm:.2f}")
        if attribution and attribution.completeness_residual_bpm is not None:
            evidence_refs.append(f"ig_residual_bpm:{attribution.completeness_residual_bpm:.6f}")
        if pipeline_mode == "RESEARCH_EVALUATION" and research_eval and research_eval.reference_rr_bpm is not None:
            evidence_refs.append(f"research_reference_rr:{research_eval.reference_rr_bpm:.2f}")

        limitations = [
            "Predictive uncertainty represents aleatoric model variance and has not undergone formal clinical calibration.",
            "Integrated Gradients attributions reflect gradient sensitivity and do not establish underlying biological causation.",
            "CardioRespNet estimates respiratory rate from cardiovascular waveforms and may degrade under intense motion artifact."
        ]
        if modalities.is_out_of_distribution:
            limitations.append(
                "Model operated under out-of-distribution input conditions (missing or zero-replaced modality); no dedicated unimodal model exists."
            )
        if pipeline_mode == "RESEARCH_EVALUATION" and pause_evidence.reference_pause_flag:
            limitations.append(
                "Prolonged respiratory interval flags reflect reference annotation pauses in research data and do not constitute an apnea diagnosis."
            )

        # 9. Instantiate StructuredClinicalExplanation
        explanation = StructuredClinicalExplanation(
            pipeline_mode=pipeline_mode,
            event_id=event_id,
            timestamp_iso=now_iso,
            recording_id=rec_id,
            patient_id=patient_id,
            window_index=win_idx,
            start_time_s=start_time_s,
            end_time_s=end_time_s,
            predicted_respiratory_rate_bpm=predicted_rr,
            prediction_uncertainty=uncertainty,
            signal_quality=sqi,
            available_modalities=modalities,
            attribution_observations=attribution,
            prolonged_pause_evidence=pause_evidence,
            research_evaluation=research_eval,
            explanation_text=explanation_text,
            evidence_references=evidence_refs,
            limitations=limitations,
            requires_review=requires_review,
            review_reasons=review_reasons,
            explanation_version=self.engine_version
        )

        # 10. Run Full Post-Generation Validation
        is_valid, validation_errors = ExplanationValidator.validate_explanation(explanation)
        if not is_valid:
            error_msg = "; ".join(validation_errors)
            raise ValueError(f"Clinical Explanation Validation Failed: {error_msg}")

        return explanation
