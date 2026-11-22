"""
Clinical NLP Explanation Engine package for CardioRespNet.
Translates neural network predictions, signal quality indices, and XAI attributions
into structured, evidence-grounded, non-diagnostic clinical explanations.
"""

from src.clinical_nlp.explanation_schema import (
    SignalQualityMetrics,
    ModalityAvailability,
    AttributionObservations,
    ModelUncertainty,
    ProlongedPauseEvidence,
    ResearchEvaluationContext,
    StructuredClinicalExplanation,
)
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
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine

__all__ = [
    "SignalQualityMetrics",
    "ModalityAvailability",
    "AttributionObservations",
    "ModelUncertainty",
    "ProlongedPauseEvidence",
    "ResearchEvaluationContext",
    "StructuredClinicalExplanation",
    "EvidenceExtractor",
    "render_prediction_lead",
    "render_signal_quality_section",
    "render_uncertainty_section",
    "render_attribution_section",
    "render_pause_alert_section",
    "render_range_observation",
    "render_research_evaluation_section",
    "render_clinical_disclaimer",
    "ExplanationValidator",
    "ClinicalExplanationEngine",
]
