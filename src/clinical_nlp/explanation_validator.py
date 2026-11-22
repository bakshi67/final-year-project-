"""
Explanation Validator for Clinical NLP Engine.
Enforces strict validation rules:
- Strict evidence-pathway separation: LIVE_INFERENCE mode cannot contain research benchmarks or ground truth
- Prohibits unsupported medical diagnoses, therapeutic prescriptions, or causal physiological claims
- Enforces numerical provenance (every reported number must originate from evidence)
- Asserts logical consistency between structured metrics and narrative text
- Asserts that low model uncertainty cannot suppress warnings for poor SQI or missing modalities
"""

import re
from typing import List, Tuple, Set, Optional
from src.clinical_nlp.explanation_schema import StructuredClinicalExplanation


# Prohibited affirmative diagnostic, prescriptive, and causal assertions
PROHIBITED_PHRASES = [
    "diagnosed with",
    "has apnea",
    "patient has apnea",
    "suffers from",
    "is healthy",
    "patient is healthy",
    "confirms health",
    "normal vital signs prove",
    "prescribe",
    "prescription",
    "administer",
    "proves rsa",
    "proves riam",
    "proves pulse arrival time",
    "proves pat",
    "causal proof",
]


class ExplanationValidator:
    """Validates structured clinical explanations against evidence rules and safety boundaries."""

    @staticmethod
    def check_prohibited_phrases(text: str) -> List[str]:
        """Detects unauthorized clinical diagnoses, physiological claims, or prescriptions."""
        text_lower = text.lower()
        errors = []
        for phrase in PROHIBITED_PHRASES:
            if phrase in text_lower:
                errors.append(f"Prohibited phrasing detected: '{phrase}'")

        # Phrases prohibited UNLESS embedded in a formal disclaimer
        disclaimer_phrases = [
            ("treatment recommendation", ["does not provide", "not a", "disclaimer", "notice", "research prototype", "does not constitute"]),
            ("clinical diagnosis", ["does not constitute", "does not provide", "does not represent", "not a", "disclaimer", "notice", "research prototype", "no clinical"]),
        ]
        for phrase, allowed_prefixes in disclaimer_phrases:
            if phrase in text_lower:
                idx = 0
                while True:
                    pos = text_lower.find(phrase, idx)
                    if pos == -1:
                        break
                    sentence_start = max(0, text_lower.rfind(".", 0, pos), text_lower.rfind(";", 0, pos))
                    surrounding = text_lower[sentence_start:pos + len(phrase)]
                    if not any(pref in surrounding for pref in allowed_prefixes):
                        errors.append(f"Prohibited affirmative phrasing detected: '{phrase}'")
                    idx = pos + len(phrase)

        return errors

    @staticmethod
    def check_pathway_separation(explanation: StructuredClinicalExplanation) -> List[str]:
        """
        Enforces absolute boundary between LIVE_INFERENCE and RESEARCH_EVALUATION pathways.
        Asserts that research benchmarks cannot leak into live clinical explanations.
        """
        errors = []
        mode = explanation.pipeline_mode
        text_lower = explanation.explanation_text.lower()

        if mode == "LIVE_INFERENCE":
            # 1. Schema fields quarantine
            if explanation.research_evaluation is not None:
                errors.append("Pathway Leakage: research_evaluation context is present in LIVE_INFERENCE mode.")
            if explanation.prolonged_pause_evidence.reference_pause_flag is not None:
                errors.append("Pathway Leakage: reference_pause_flag is populated in LIVE_INFERENCE mode.")
            if explanation.prolonged_pause_evidence.evidence_source == "RESEARCH_REFERENCE_ANNOTATION":
                errors.append("Pathway Leakage: RESEARCH_REFERENCE_ANNOTATION source present in LIVE_INFERENCE mode.")

            # 2. Text quarantine
            research_keywords = [
                "research benchmark",
                "ground-truth",
                "reference annotation",
                "reference respiratory rate",
                "prediction error:",
                "annotator 1",
                "annotator 2"
            ]
            for kw in research_keywords:
                if kw in text_lower:
                    errors.append(f"Pathway Leakage: Research-only term '{kw}' detected in LIVE_INFERENCE text.")

            # 3. Reference IDs quarantine
            for ref in explanation.evidence_references:
                if ref.startswith("research_reference_rr:") or ref.startswith("annotator:"):
                    errors.append(f"Pathway Leakage: Research reference key '{ref}' in LIVE_INFERENCE evidence references.")

        elif mode == "RESEARCH_EVALUATION":
            if explanation.prolonged_pause_evidence.reference_pause_flag is not None:
                assert explanation.prolonged_pause_evidence.evidence_source == "RESEARCH_REFERENCE_ANNOTATION"

        return errors

    @staticmethod
    def check_uncertainty_and_review_safety(explanation: StructuredClinicalExplanation) -> List[str]:
        """
        Enforces that low model uncertainty cannot suppress required reviews when
        signal quality is degraded or modalities are missing / out-of-distribution.
        """
        errors = []
        is_ood = explanation.available_modalities.is_out_of_distribution
        bad_sqi = not explanation.signal_quality.is_usable
        low_unc = explanation.prediction_uncertainty.uncertainty_tier == "LOW"

        if (is_ood or bad_sqi) and not explanation.requires_review:
            errors.append("Safety Violation: requires_review must be True when modalities are OOD or signal quality is unusable.")

        if is_ood and "OUT_OF_DISTRIBUTION_MODALITY_CONDITION" not in explanation.review_reasons:
            errors.append("Safety Violation: OUT_OF_DISTRIBUTION_MODALITY_CONDITION missing from review_reasons for OOD input.")

        return errors

    @staticmethod
    def check_numerical_provenance(explanation: StructuredClinicalExplanation) -> List[str]:
        """
        Extracts numbers from explanation text and verifies they match structured evidence values.
        Allows standard threshold constants (e.g. 15.0, 75, 5.0, 25.3) and rounding to 1-2 decimal places.
        """
        text = explanation.explanation_text
        # Matches numbers even when followed by units like 's', 'x', '%', 'ms' but ignores alphanumeric IDs like 'bidmc43'
        pattern = r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![0-9])"
        raw_numbers = re.findall(pattern, text)
        text_floats = [float(n) for n in raw_numbers]

        allowed_constants: Set[float] = {
            1.0, 4.0, 5.0, 8.0, 15.0, 24.0, 25.3, 30.0, 60.0, 75.0, 118.0, 125.0
        }

        evidence_values: List[float] = [
            float(explanation.start_time_s),
            float(explanation.end_time_s),
            float(explanation.end_time_s - explanation.start_time_s),
        ]

        if explanation.predicted_respiratory_rate_bpm is not None:
            evidence_values.append(float(explanation.predicted_respiratory_rate_bpm))

        if explanation.prediction_uncertainty.predicted_std_bpm is not None:
            evidence_values.append(float(explanation.prediction_uncertainty.predicted_std_bpm))

        if explanation.signal_quality.ecg_composite_sqi is not None:
            evidence_values.append(float(explanation.signal_quality.ecg_composite_sqi))

        if explanation.signal_quality.ppg_composite_sqi is not None:
            evidence_values.append(float(explanation.signal_quality.ppg_composite_sqi))

        attr = explanation.attribution_observations
        if attr:
            if attr.ecg_rpeak_concentration_factor is not None:
                evidence_values.append(float(attr.ecg_rpeak_concentration_factor))
            if attr.ecg_peak_energy_ratio is not None:
                evidence_values.append(float(attr.ecg_peak_energy_ratio * 100.0))
            if attr.ppg_pulse_concentration_factor is not None:
                evidence_values.append(float(attr.ppg_pulse_concentration_factor))
            if attr.ppg_pulse_energy_ratio is not None:
                evidence_values.append(float(attr.ppg_pulse_energy_ratio * 100.0))

        for interval in explanation.prolonged_pause_evidence.prolonged_intervals_sec:
            evidence_values.append(float(interval))

        res_eval = explanation.research_evaluation
        if res_eval:
            if res_eval.reference_rr_bpm is not None:
                evidence_values.append(float(res_eval.reference_rr_bpm))
            if res_eval.prediction_error_bpm is not None:
                evidence_values.append(float(res_eval.prediction_error_bpm))

        errors = []
        for val in text_floats:
            matched = False
            for c in allowed_constants:
                if abs(val - c) < 0.15:
                    matched = True
                    break
            if matched:
                continue

            for ev in evidence_values:
                if abs(val - ev) < 0.15:
                    matched = True
                    break

            if not matched:
                errors.append(f"Number {val} in explanation text does not match any valid evidence measurement")

        return errors

    @staticmethod
    def check_logical_consistency(explanation: StructuredClinicalExplanation) -> List[str]:
        """Checks for internal contradictions between structured flags and narrative text."""
        errors = []
        text_lower = explanation.explanation_text.lower()

        if explanation.available_modalities.is_out_of_distribution:
            if "out-of-distribution" not in text_lower:
                errors.append("Contradiction: Input is out-of-distribution, but text omits OOD warning.")

        if not explanation.signal_quality.is_usable:
            if "caution" not in text_lower and "warning" not in text_lower and "alert" not in text_lower:
                errors.append("Contradiction: Signal quality is marked unusable, but text contains no caution/warning.")

        if explanation.requires_review:
            if len(explanation.review_reasons) == 0:
                errors.append("Review flag is True, but no review_reasons are listed.")

        return errors

    @classmethod
    def validate_explanation(cls, explanation: StructuredClinicalExplanation) -> Tuple[bool, List[str]]:
        """Runs all validation checks on a generated explanation."""
        errors: List[str] = []
        errors.extend(cls.check_prohibited_phrases(explanation.explanation_text))
        errors.extend(cls.check_pathway_separation(explanation))
        errors.extend(cls.check_uncertainty_and_review_safety(explanation))
        errors.extend(cls.check_numerical_provenance(explanation))
        errors.extend(cls.check_logical_consistency(explanation))

        is_valid = len(errors) == 0
        return is_valid, errors
