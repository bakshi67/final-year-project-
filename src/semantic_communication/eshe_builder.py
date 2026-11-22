"""
ESHE (Explainable Semantic Health Event) Builder.
Deterministically constructs validated ESHEEvent messages from Milestone 5
StructuredClinicalExplanation instances and physiological evidence.
"""

import hashlib
from typing import Optional, Dict, Any, List
import numpy as np

from src.clinical_nlp.explanation_schema import (
    StructuredClinicalExplanation,
)
from src.semantic_communication.eshe_schema import (
    ESHEEvent,
    ESHEEventType,
    SignalQualitySummary,
    XAIEvidenceSummary,
    OriginalSignalReference,
    ESHEResearchMetadata,
)


class ESHEBuilder:
    """
    Deterministic builder for Explainable Semantic Health Events (ESHE).
    Consumes validated clinical explanations and evidence structures to build
    strictly partitioned machine-readable health events.
    """

    @staticmethod
    def classify_event_type(
        explanation: StructuredClinicalExplanation
    ) -> ESHEEventType:
        """
        Deterministically classifies the primary engineering event type.
        Follows a strict hierarchy from severe OOD/missing states to standard estimates.
        """
        mods = explanation.available_modalities
        sqi = explanation.signal_quality
        unc = explanation.prediction_uncertainty

        # 1. Experimental OOD condition (e.g. zero-replaced channel)
        if (
            mods.is_out_of_distribution and (
                mods.ecg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED" or
                mods.ppg_status == "MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
            )
        ):
            return ESHEEventType.EXPERIMENTAL_OOD_WARNING

        # 2. Modality unavailable / missing
        if (
            not mods.ecg_available or not mods.ppg_available or
            mods.ecg_status == "MODALITY_MISSING" or mods.ppg_status == "MODALITY_MISSING"
        ):
            return ESHEEventType.MODALITY_UNAVAILABLE

        # 3. Signal quality compromised
        if not sqi.is_usable or sqi.ecg_quality_tier in ("DEGRADED", "UNUSABLE") or sqi.ppg_quality_tier in ("DEGRADED", "UNUSABLE"):
            return ESHEEventType.SIGNAL_QUALITY_WARNING

        # 4. Elevated predictive uncertainty
        if unc.uncertainty_tier == "ELEVATED":
            return ESHEEventType.MODEL_UNCERTAINTY_WARNING

        # 5. Manual review required (e.g. rate outlier, pause flag in research mode)
        if explanation.requires_review:
            return ESHEEventType.MANUAL_REVIEW_REQUIRED

        # 6. Standard validated estimate
        return ESHEEventType.RESPIRATORY_RATE_ESTIMATE

    @staticmethod
    def compute_priority_inputs(
        explanation: StructuredClinicalExplanation
    ) -> List[str]:
        """
        Determines priority modalities based on channel availability,
        signal quality, and Integrated Gradients concentration factors.
        """
        mods = explanation.available_modalities
        sqi = explanation.signal_quality
        xai = explanation.attribution_observations

        ecg_ok = mods.ecg_available and sqi.ecg_quality_tier in ("OPTIMAL", "ACCEPTABLE")
        ppg_ok = mods.ppg_available and sqi.ppg_quality_tier in ("OPTIMAL", "ACCEPTABLE")

        if ecg_ok and ppg_ok:
            if xai is not None and xai.ecg_rpeak_concentration_factor and xai.ppg_pulse_concentration_factor:
                # If ECG concentration is substantially higher than PPG
                if xai.ecg_rpeak_concentration_factor > 1.5 * xai.ppg_pulse_concentration_factor:
                    return ["ECG"]
                elif xai.ppg_pulse_concentration_factor > 1.5 * xai.ecg_rpeak_concentration_factor:
                    return ["PPG"]
            return ["ECG", "PPG"]
        elif ecg_ok:
            return ["ECG"]
        elif ppg_ok:
            return ["PPG"]
        else:
            return []

    @staticmethod
    def build_signal_reference(
        explanation: StructuredClinicalExplanation,
        raw_ecg: Optional[np.ndarray] = None,
        raw_ppg: Optional[np.ndarray] = None,
        storage_uri: Optional[str] = None
    ) -> OriginalSignalReference:
        """Constructs linkage to source signal records with optional cryptographic checksum."""
        checksum = None
        if raw_ecg is not None or raw_ppg is not None:
            hasher = hashlib.sha256()
            if raw_ecg is not None:
                hasher.update(raw_ecg.tobytes())
            if raw_ppg is not None:
                hasher.update(raw_ppg.tobytes())
            checksum = hasher.hexdigest()

        return OriginalSignalReference(
            recording_id=explanation.recording_id,
            patient_id=explanation.patient_id,
            window_index=explanation.window_index,
            sampling_rate_hz=125.0,
            duration_sec=float(explanation.end_time_s - explanation.start_time_s),
            storage_uri=storage_uri,
            waveform_checksum_sha256=checksum
        )

    @classmethod
    def from_clinical_explanation(
        cls,
        explanation: StructuredClinicalExplanation,
        raw_ecg: Optional[np.ndarray] = None,
        raw_ppg: Optional[np.ndarray] = None,
        storage_uri: Optional[str] = None,
        source_model: str = "CardioRespNet_v1"
    ) -> ESHEEvent:
        """
        Creates a validated ESHEEvent directly from a StructuredClinicalExplanation.
        Guarantees exact preservation of safety flags, evidence fields, and pathway separation.
        """
        # 1. Classify event type
        event_type = cls.classify_event_type(explanation)

        # 2. Priority inputs
        priority_inputs = cls.compute_priority_inputs(explanation)

        # 3. Signal Quality Summary
        sq = explanation.signal_quality
        sq_summary = SignalQualitySummary(
            ecg_composite_sqi=sq.ecg_composite_sqi,
            ecg_quality_tier=sq.ecg_quality_tier,
            ppg_composite_sqi=sq.ppg_composite_sqi,
            ppg_quality_tier=sq.ppg_quality_tier,
            is_usable=sq.is_usable,
            quality_alert=sq.quality_alert,
            thresholds_note=sq.thresholds_note
        )

        # 4. Modality Status Map
        mods = explanation.available_modalities
        modality_status = {
            "ECG": mods.ecg_status,
            "PPG": mods.ppg_status
        }
        available_list = []
        if mods.ecg_available:
            available_list.append("ECG")
        if mods.ppg_available:
            available_list.append("PPG")

        # 5. XAI Evidence Summary
        xai_summary = None
        if explanation.attribution_observations is not None:
            attr = explanation.attribution_observations
            xai_summary = XAIEvidenceSummary(
                ecg_rpeak_concentration_factor=attr.ecg_rpeak_concentration_factor,
                ecg_peak_energy_ratio=attr.ecg_peak_energy_ratio,
                ppg_pulse_concentration_factor=attr.ppg_pulse_concentration_factor,
                ppg_pulse_energy_ratio=attr.ppg_pulse_energy_ratio,
                completeness_residual_bpm=attr.completeness_residual_bpm,
                baseline_type=attr.baseline_type,
                attribution_summary=attr.attribution_summary
            )

        # 6. Original Signal Reference
        sig_ref = cls.build_signal_reference(
            explanation=explanation,
            raw_ecg=raw_ecg,
            raw_ppg=raw_ppg,
            storage_uri=storage_uri
        )

        # 7. Research Metadata (RESEARCH_EVALUATION mode ONLY)
        research_meta = None
        if explanation.pipeline_mode == "RESEARCH_EVALUATION":
            ref_rr = None
            ann_id = None
            pred_err = None
            is_high_err = None
            if explanation.research_evaluation is not None:
                ref_rr = explanation.research_evaluation.reference_rr_bpm
                ann_id = explanation.research_evaluation.annotator_id
                pred_err = explanation.research_evaluation.prediction_error_bpm
                is_high_err = explanation.research_evaluation.is_high_error_window

            pause_flag = explanation.prolonged_pause_evidence.reference_pause_flag
            pause_intervals = explanation.prolonged_pause_evidence.prolonged_intervals_sec

            research_meta = ESHEResearchMetadata(
                reference_rr_bpm=ref_rr,
                annotator_id=ann_id,
                prediction_error_bpm=pred_err,
                is_high_error_window=is_high_err,
                reference_pause_flag=pause_flag,
                prolonged_intervals_sec=pause_intervals
            )

        # 8. Deterministic ESHE Event ID
        mode_prefix = "eshe_live" if explanation.pipeline_mode == "LIVE_INFERENCE" else "eshe_rsch"
        eshe_id = f"{mode_prefix}_{explanation.recording_id}_w{explanation.window_index}_{explanation.event_id[-8:]}"

        # 9. Instantiate ESHEEvent
        event = ESHEEvent(
            event_id=eshe_id,
            schema_version="1.0.0",
            pipeline_mode=explanation.pipeline_mode,
            timestamp=explanation.timestamp_iso,
            window_start_sec=explanation.start_time_s,
            window_end_sec=explanation.end_time_s,
            event_type=event_type,
            predicted_rr_bpm=explanation.predicted_respiratory_rate_bpm,
            model_uncertainty_sigma=explanation.prediction_uncertainty.predicted_std_bpm,
            uncertainty_status=explanation.prediction_uncertainty.uncertainty_tier,
            signal_quality=sq_summary,
            available_modalities=available_list,
            modality_status=modality_status,
            is_out_of_distribution=mods.is_out_of_distribution,
            validated_unimodal_model=False,
            explanation=explanation.explanation_text,
            xai_evidence=xai_summary,
            requires_review=explanation.requires_review,
            review_reasons=explanation.review_reasons,
            priority_inputs=priority_inputs,
            source_model=source_model,
            original_signal_reference=sig_ref,
            research_metadata=research_meta
        )

        return event
