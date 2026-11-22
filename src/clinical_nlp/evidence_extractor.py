"""
Evidence Extractor for Clinical NLP Engine.
Extracts, validates, and normalizes raw evidence with strict pathway separation:
- LIVE_INFERENCE mode: Only real-time signals, SQI, and model outputs. Quarantines all ground-truth labels.
- RESEARCH_EVALUATION mode: Includes reference annotations, benchmark metrics, and retrospective error.
Explicitly distinguishes:
- MODALITY_MISSING vs. MODALITY_LOW_QUALITY vs. MODALITY_EXPERIMENTALLY_ZERO_REPLACED
- Uncalibrated aleatoric uncertainty from calibrated confidence
"""

import sys
import math
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi
from src.clinical_nlp.explanation_schema import (
    SignalQualityMetrics,
    ModalityAvailability,
    AttributionObservations,
    ModelUncertainty,
    ProlongedPauseEvidence,
    ResearchEvaluationContext,
)


class EvidenceExtractor:
    """
    Extracts structured evidence packets with strict live vs. research pathway isolation.
    """

    @staticmethod
    def extract_modality_availability(
        ecg_input: Optional[np.ndarray],
        ppg_input: Optional[np.ndarray],
        ecg_sqi_tier: str,
        ppg_sqi_tier: str,
        is_ecg_zero_replaced: bool = False,
        is_ppg_zero_replaced: bool = False
    ) -> ModalityAvailability:
        """
        Determines sensor availability and categorizes modality status:
        - NORMAL: Sensor present, active, and SQI is acceptable/optimal
        - MODALITY_MISSING: Sensor absent, None, or all zeros in live data
        - MODALITY_LOW_QUALITY: Sensor present but SQI is DEGRADED or UNUSABLE
        - MODALITY_EXPERIMENTALLY_ZERO_REPLACED: Explicitly zeroed in ablation stress-test
        Flags out-of-distribution (OOD) status and asserts validated_unimodal_model=False.
        """
        # ECG Status
        if is_ecg_zero_replaced:
            ecg_status = "MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
            ecg_avail = False
        elif ecg_input is None or len(ecg_input) == 0 or np.all(ecg_input == 0.0):
            ecg_status = "MODALITY_MISSING"
            ecg_avail = False
        elif ecg_sqi_tier in ("DEGRADED", "UNUSABLE"):
            ecg_status = "MODALITY_LOW_QUALITY"
            ecg_avail = True
        else:
            ecg_status = "NORMAL"
            ecg_avail = True

        # PPG Status
        if is_ppg_zero_replaced:
            ppg_status = "MODALITY_EXPERIMENTALLY_ZERO_REPLACED"
            ppg_avail = False
        elif ppg_input is None or len(ppg_input) == 0 or np.all(ppg_input == 0.0):
            ppg_status = "MODALITY_MISSING"
            ppg_avail = False
        elif ppg_sqi_tier in ("DEGRADED", "UNUSABLE"):
            ppg_status = "MODALITY_LOW_QUALITY"
            ppg_avail = True
        else:
            ppg_status = "NORMAL"
            ppg_avail = True

        bimodal = bool(ecg_status == "NORMAL" and ppg_status == "NORMAL")
        is_ood = bool(
            is_ecg_zero_replaced or is_ppg_zero_replaced or
            ecg_status == "MODALITY_MISSING" or ppg_status == "MODALITY_MISSING"
        )

        missing = []
        if not ecg_avail:
            missing.append("ECG")
        if not ppg_avail:
            missing.append("PPG")

        return ModalityAvailability(
            ecg_available=ecg_avail,
            ppg_available=ppg_avail,
            bimodal=bimodal,
            ecg_status=ecg_status,
            ppg_status=ppg_status,
            is_out_of_distribution=is_ood,
            validated_unimodal_model=False,
            missing_modalities=missing
        )

    @staticmethod
    def extract_signal_quality(
        ecg_input: Optional[np.ndarray],
        ppg_input: Optional[np.ndarray],
        fs: float = 125.0
    ) -> SignalQualityMetrics:
        """
        Computes standardized SQI metrics for provided waveforms.
        Returns explicit UNAVAILABLE tiers for absent channels.
        Documents that quality tiers are engineering categories, not clinical validation tiers.
        """
        # ECG SQI
        if ecg_input is not None and len(ecg_input) > 0 and not np.all(ecg_input == 0.0):
            ecg_sqi_dict = compute_ecg_sqi(ecg_input, fs=fs)
            ecg_comp = float(ecg_sqi_dict["composite_sqi"])
            ecg_tier = str(ecg_sqi_dict["quality_tier"])
            ecg_usable = bool(ecg_sqi_dict["is_usable"])
        else:
            ecg_comp = None
            ecg_tier = "UNAVAILABLE"
            ecg_usable = False

        # PPG SQI
        if ppg_input is not None and len(ppg_input) > 0 and not np.all(ppg_input == 0.0):
            ppg_sqi_dict = compute_ppg_sqi(ppg_input, fs=fs)
            ppg_comp = float(ppg_sqi_dict["composite_sqi"])
            ppg_tier = str(ppg_sqi_dict["quality_tier"])
            ppg_usable = bool(ppg_sqi_dict["is_usable"])
        else:
            ppg_comp = None
            ppg_tier = "UNAVAILABLE"
            ppg_usable = False

        alerts = []
        if ecg_tier in ("DEGRADED", "UNUSABLE"):
            alerts.append(f"ECG quality is {ecg_tier}")
        if ppg_tier in ("DEGRADED", "UNUSABLE"):
            alerts.append(f"PPG quality is {ppg_tier}")
        if ecg_tier == "UNAVAILABLE":
            alerts.append("ECG input is missing or zeroed")
        if ppg_tier == "UNAVAILABLE":
            alerts.append("PPG input is missing or zeroed")

        quality_alert = "; ".join(alerts) if alerts else None
        overall_usable = bool(ecg_usable and ppg_usable)

        return SignalQualityMetrics(
            ecg_composite_sqi=ecg_comp,
            ecg_quality_tier=ecg_tier,
            ppg_composite_sqi=ppg_comp,
            ppg_quality_tier=ppg_tier,
            is_usable=overall_usable,
            quality_alert=quality_alert
        )

    @staticmethod
    def extract_model_uncertainty(
        log_variance: Optional[float]
    ) -> ModelUncertainty:
        """
        Extracts predictive variance and maps to uncertainty tiers.
        Documents that this is uncalibrated aleatoric model variance.
        """
        if log_variance is None or not math.isfinite(log_variance):
            return ModelUncertainty(
                predicted_log_variance=None,
                predicted_std_bpm=None,
                uncertainty_tier="UNAVAILABLE",
                is_calibrated=False
            )

        log_var = float(log_variance)
        clamped_log_var = float(np.clip(log_var, -4.0, 4.0))
        std_bpm = float(math.exp(0.5 * clamped_log_var))

        if std_bpm < 1.70:
            tier = "LOW"
        elif std_bpm < 2.50:
            tier = "MODERATE"
        else:
            tier = "ELEVATED"

        return ModelUncertainty(
            predicted_log_variance=round(log_var, 4),
            predicted_std_bpm=round(std_bpm, 2),
            uncertainty_tier=tier,
            is_calibrated=False
        )

    @staticmethod
    def extract_attribution_observations(
        xai_entry: Optional[Dict[str, Any]]
    ) -> Optional[AttributionObservations]:
        """
        Extracts verified XAI attribution summaries from Milestone 4 artifacts.
        Uses cautious, non-causal phrasing.
        """
        if not xai_entry:
            return None

        g_ecg = xai_entry.get("grounding_ecg", {})
        z_ecg = g_ecg.get("zero_baseline", {})
        ecg_conc = z_ecg.get("concentration_factor")
        ecg_ratio = z_ecg.get("peak_energy_ratio")

        g_ppg = xai_entry.get("grounding_ppg", {})
        z_ppg = g_ppg.get("zero_baseline", {})
        ppg_conc = z_ppg.get("concentration_factor")
        ppg_ratio = z_ppg.get("peak_energy_ratio")

        comp_zero = xai_entry.get("completeness_zero", {})
        residual = comp_zero.get("residual_joint")
        bl_type = xai_entry.get("baseline_type", "zero")

        summary_parts = []
        if ecg_conc is not None and ecg_ratio is not None:
            summary_parts.append(
                f"ECG attribution shows {ecg_conc:.2f}x concentration around detected R-peaks "
                f"({ecg_ratio * 100:.1f}% of attribution mass within +/-75 ms)"
            )
        if ppg_conc is not None and ppg_ratio is not None:
            summary_parts.append(
                f"PPG attribution shows {ppg_conc:.2f}x concentration around systolic peaks "
                f"({ppg_ratio * 100:.1f}% of attribution mass within +/-75 ms)"
            )
        if not summary_parts:
            summary_parts.append("Attribution measurements recorded without peak concentration decomposition")

        summary_text = "; ".join(summary_parts)

        return AttributionObservations(
            ecg_rpeak_concentration_factor=round(float(ecg_conc), 2) if ecg_conc is not None else None,
            ecg_peak_energy_ratio=round(float(ecg_ratio), 4) if ecg_ratio is not None else None,
            ppg_pulse_concentration_factor=round(float(ppg_conc), 2) if ppg_conc is not None else None,
            ppg_pulse_energy_ratio=round(float(ppg_ratio), 4) if ppg_ratio is not None else None,
            completeness_residual_bpm=round(float(residual), 6) if residual is not None else None,
            baseline_type=bl_type,
            attribution_summary=summary_text
        )

    @staticmethod
    def extract_prolonged_pause_evidence(
        window_dict: Dict[str, Any],
        pipeline_mode: str = "LIVE_INFERENCE"
    ) -> ProlongedPauseEvidence:
        """
        Extracts prolonged respiratory pause evidence with strict pathway separation.
        - LIVE_INFERENCE: Suppresses all reference annotation pauses. Marks live detector unavailable.
        - RESEARCH_EVALUATION: Extracts reference annotation pause flag for retrospective research.
        """
        if pipeline_mode == "LIVE_INFERENCE":
            # In live inference, reference annotations do not exist.
            # There is currently no standalone live signal-based pause detector deployed.
            return ProlongedPauseEvidence(
                evidence_source="LIVE_DETECTOR_UNAVAILABLE",
                reference_pause_flag=None,
                live_pause_detected=False,
                prolonged_intervals_sec=[],
                max_interval_sec=None,
                requires_clinical_review=False
            )
        else:
            # RESEARCH_EVALUATION mode: explicit reference annotation evidence
            has_pause = bool(window_dict.get("has_prolonged_pause", False) or window_dict.get("pause_flag", False))
            intervals = window_dict.get("prolonged_intervals_ann1", []) or window_dict.get("prolonged_intervals_sec", [])
            clean_intervals = [float(x) for x in intervals if math.isfinite(float(x))]
            max_int = max(clean_intervals) if clean_intervals else None

            return ProlongedPauseEvidence(
                evidence_source="RESEARCH_REFERENCE_ANNOTATION",
                reference_pause_flag=has_pause,
                live_pause_detected=None,
                prolonged_intervals_sec=clean_intervals,
                max_interval_sec=round(max_int, 2) if max_int is not None else None,
                requires_clinical_review=has_pause
            )

    @staticmethod
    def extract_research_evaluation(
        predicted_rr: Optional[float],
        window_dict: Dict[str, Any],
        pipeline_mode: str = "LIVE_INFERENCE"
    ) -> Optional[ResearchEvaluationContext]:
        """
        Extracts independent reference target annotations for research comparison.
        STRICT BOUNDARY: Returns None unconditionally in LIVE_INFERENCE mode.
        """
        if pipeline_mode == "LIVE_INFERENCE":
            return None

        raw_ref = window_dict.get("target_rr_ann1") or window_dict.get("target_rr")
        is_valid = window_dict.get("target_is_valid_ann1", True)

        if raw_ref is None or not math.isfinite(float(raw_ref)) or not is_valid:
            return None

        ref_rr = float(raw_ref)
        if predicted_rr is not None and math.isfinite(predicted_rr):
            err = abs(float(predicted_rr) - ref_rr)
            high_err = bool(err > 5.0)
        else:
            err = None
            high_err = None

        return ResearchEvaluationContext(
            reference_rr_bpm=round(ref_rr, 2),
            annotator_id="Annotator 1",
            prediction_error_bpm=round(err, 2) if err is not None else None,
            is_high_error_window=high_err
        )
