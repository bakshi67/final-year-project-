# Milestone 5 Implementation Report: Clinical NLP Explanation Engine (v2.0.0)

This report documents the implementation, safety verification, and empirical demonstration of the **Clinical NLP Explanation Engine** (`src/clinical_nlp/`) for the Explainable Semantic Communication Framework.

---

## 1. System Architecture

The engine bridges the quantitative outputs of deep learning (`CardioRespNet`), signal quality indices (SQI), and Explainable AI (Integrated Gradients) with clinical governance, transforming numeric tensors into auditable, deterministic, evidence-grounded natural language explanations:

```
Telemetry Waveforms & Window Packet
   │
   ├──> SQI Engine (Kurtosis, Welch PSD, Skewness, Flatline)
   │        │
   │        ▼
   ├──> CardioRespNet Forward Pass (rr_pred, log_variance, phase_profile)
   │        │
   │        ▼
   └──> Integrated Gradients XAI Module (R-peak & Pulse Peak Concentration)
            │
            ▼
   ┌───────────────────────────────────────────────────────────────┐
   │                       src/clinical_nlp/                       │
   │                                                               │
   │  1. EvidenceExtractor                                         │
   │     • Tiers SQI, extracts uncertainty, XAI, pause evidence    │
   │     • Categorizes modality status (NORMAL, LOW, OOD, ZERO)    │
   │     • Enforces dual-pathway isolation (LIVE vs RESEARCH)      │
   │                                                               │
   │  2. ClinicalExplanationEngine                                 │
   │     • Assembles review triggers and modular paragraphs        │
   │     • Dispatches between LIVE_INFERENCE and RESEARCH modes    │
   │                                                               │
   │  3. ExplanationValidator                                      │
   │     • Verifies pathway separation (zero research leakage)     │
   │     • Verifies numerical provenance, disclaimers, logic       │
   │     • Asserts low uncertainty cannot suppress safety review   │
   │                                                               │
   │  4. StructuredClinicalExplanation (Pydantic v2 Schema)        │
   └───────────────────────────────────────────────────────────────┘
            │
            ▼
   Validated JSON & Clinical Narrative Output
```

---

## 2. Input Evidence Sources

All narrative statements are grounded in four verified sources:
1. **Waveforms & Signal Quality:**
   - 125 Hz filtered ECG and PPG waveforms.
   - `compute_ecg_sqi`: kurtosis, QRS band power ratio (5–15 Hz), flatline ratio, composite SQI $[0, 1]$, quality tier (`OPTIMAL`, `ACCEPTABLE`, `DEGRADED`, `UNUSABLE`).
   - `compute_ppg_sqi`: derivative zero-crossing rhythmicity, skewness, composite SQI, quality tier.
2. **Model Heads (`CardioRespNet`):**
   - `rr_pred`: continuous scalar respiratory rate $[4.0, 60.0]$ bpm.
   - `log_variance`: aleatoric uncertainty $\log(\sigma^2)$, converted to standard deviation $\sigma = \exp(0.5 \times \text{log\_var})$ in bpm.
3. **Explainable AI (Integrated Gradients):**
   - Concentration factor ($C$) and peak energy ratio within $\pm 75\text{ ms}$ of detected ECG R-peaks.
   - Concentration factor and peak energy ratio within $\pm 75\text{ ms}$ of detected PPG systolic peaks.
   - Axiomatic completeness residual ($\sum \text{attr} - \Delta F$).
4. **Annotation Metadata (Quarantined in Live Inference):**
   - Prolonged respiratory interval flag (`pause_flag = True` if interval $> 15.0$ seconds).
   - Independent reference targets (Annotator 1) for research benchmarking.

---

## 3. Explanation Schema

The data contract is formalized via Pydantic v2 in [src/clinical_nlp/explanation_schema.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/src/clinical_nlp/explanation_schema.py):
- `StructuredClinicalExplanation`: Root schema containing metadata, predicted rate, model uncertainty, signal quality, modality availability, XAI attribution, prolonged pause evidence, research evaluation, explanation text, evidence references, limitations, and review flags.
- **Strict Pathway Separation:** `pipeline_mode` is explicitly `LIVE_INFERENCE` or `RESEARCH_EVALUATION`.
- **Modality Safety Fields:** `is_out_of_distribution` (bool), `validated_unimodal_model` (bool, hardcoded `False`), and `ecg_status`/`ppg_status` enums.
- **Strict Distinction:** Model uncertainty (`ModelUncertainty`) and signal quality (`SignalQualityMetrics`) are stored as separate models.
- **Explicit Missingness:** Absent modalities or uncomputable targets are stored as `None` or explicit `UNAVAILABLE` statuses, preventing synthetic data fabrication.

---

## 4. NLP Generation Approach

Milestone 5 implements a **deterministic, rule-based clinical template generator** ([clinical_templates.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/src/clinical_nlp/clinical_templates.py)):
- **Zero Hallucination:** Eliminates the risk of stochastic token generation, medical drift, or fabricated findings inherent in generative LLMs.
- **Dual Pathway Isolation:** Suppresses ground truth and reference pause alerts in `LIVE_INFERENCE` mode.
- **Modular Assembly:** Synthesizes dedicated paragraphs for:
  1. Lead estimation and modality sources.
  2. Signal quality and sensor alerts.
  3. Predictive uncertainty and uncalibrated variance caveats.
  4. Non-causal XAI attribution observations.
  5. Retrospective reference pause observations (in research mode only).
  6. Dataset range boundary observations.
  7. Retrospective benchmark comparisons (in research mode only).
  8. Mandatory clinical governance disclaimer.

---

## 5. Verified Output Examples

The demonstration script ([scripts/run_milestone5_clinical_nlp.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/scripts/run_milestone5_clinical_nlp.py)) evaluated 11 cases across live inference, research benchmarking, and edge stress tests. All 11 explanations passed automated validation and are stored in [experiments/clinical_nlp_v1/sample_clinical_explanations.json](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/clinical_nlp_v1/sample_clinical_explanations.json).

### Example 1: Ordinary Breathing (Live Inference vs Research Evaluation)
- **Window:** `bidmc43`, Window 6 (90.0s – 120.0s, Patient `s29125`)
- **Predicted RR:** 16.2 bpm | **Aleatoric Uncertainty:** 1.4 bpm (LOW)
- **Live Mode Narrative:**
  > "CardioRespNet estimated a respiratory rate of 16.2 breaths per minute for the analyzed 30-second signal window (90.0s to 120.0s in recording bidmc43). The estimation is derived from synchronized ECG and PPG inputs in standard bimodal operation. Signal Quality: ECG quality is evaluated as OPTIMAL (composite SQI: 0.98), and PPG quality is OPTIMAL (composite SQI: 0.97). Model Uncertainty: The model predicted an aleatoric uncertainty standard deviation of 1.4 bpm (LOW uncertainty tier). This metric reflects neural network output variance rather than a calibrated clinical confidence interval. Model Attribution: ECG attribution shows 3.78x concentration around detected R-peaks (82.3% of attribution mass within +/-75 ms); PPG attribution shows 1.29x concentration around systolic peaks (27.4% of attribution mass within +/-75 ms). Methodological Note: Integrated Gradients attributions reflect the neural network's gradient sensitivity to these temporal intervals; they do not establish which physiological mechanism (such as Respiratory Sinus Arrhythmia or amplitude modulation) the model utilized. Clinical Governance Notice: CardioRespNet is an artificial intelligence research prototype and does not provide medical diagnoses, clinical classifications, or treatment recommendations. A normal-range numerical estimate does not confirm patient physiological health. All outputs require independent clinician verification."
- **Research Evaluation Narrative Additions:**
  > "...Research Benchmark Context: The independent ground-truth respiratory rate from Annotator 1 is 16.2 bpm (absolute error: 0.0 bpm)..."

### Example 2: Prolonged Respiratory Pause Window
- **Window:** `bidmc46`, Window 12 (180.0s – 210.0s, Patient `s29866`)
- **Live Mode:** `reference_pause_flag` is `None`; `requires_review = False` (no live signal-based detector deployed).
- **Research Evaluation Mode:** `requires_review = True` (Triggers: `['PROLONGED_RESPIRATORY_PAUSE_FLAG']`).
  > "...Research Annotation Observation: An extended interval was present in the reference breath annotations for this experimental window (detected intervals: 18.5s). This flag reflects reference annotation timing in an offline research setting; it does not constitute a clinical diagnosis of central or obstructive sleep apnea, nor does it represent a confirmed live apnea event..."

### Example 3: Tachypneic High Error Outlier (Window-Specific Non-Causal Note)
- **Window:** `bidmc32`, Window 7 (105.0s – 135.0s, Patient `s17756`)
- **Predicted RR:** 16.0 bpm | **Reference RR:** 26.1 bpm (Error: 10.1 bpm)
- **Research Evaluation Narrative Note:**
  > "...Research Benchmark Context: The independent ground-truth respiratory rate from Annotator 1 is 26.1 bpm (absolute error: 10.1 bpm). Analysis Note: In this specific evaluation window, an absolute error of 10.1 bpm was observed between the model prediction and reference annotation. Attribution or morphological analysis of this individual window does not establish a causal failure mechanism..."

### Example 4: Experimentally Zero-Replaced PPG (OOD Modality Condition)
- **Window:** `bidmc43`, Window 6 with PPG artificially set to zero
- **Review Required:** **True** (Triggers: `['OUT_OF_DISTRIBUTION_MODALITY_CONDITION', 'PPG_EXPERIMENTALLY_ZERO_REPLACED', 'COMPROMISED_SIGNAL_QUALITY']`)
- **Generated Narrative:**
  > "CardioRespNet estimated a respiratory rate of 17.7 breaths per minute for the analyzed 30-second signal window (90.0s to 120.0s in recording bidmc43). The estimation is derived from ECG input with PPG experimentally replaced with zero (stress-test condition). Out-of-Distribution Warning: CardioRespNet was trained as a bimodal neural network requiring simultaneous ECG and PPG. Operating with a missing or zero-replaced channel creates an out-of-distribution input condition. There is currently no separately trained and validated unimodal model for this configuration. Modality Status: PPG channel is MODALITY_EXPERIMENTALLY_ZERO_REPLACED. Overall signal quality does not meet standard processing usability criteria. Model Uncertainty: The model predicted an aleatoric uncertainty standard deviation of 1.4 bpm (LOW uncertainty tier). This metric reflects neural network output variance rather than a calibrated clinical confidence interval. Important Safety Notice: Low predicted model uncertainty does NOT confirm prediction reliability or override warnings when input modalities are degraded, missing, or operating out-of-distribution. Clinical Governance Notice: CardioRespNet is an artificial intelligence research prototype and does not provide medical diagnoses, clinical classifications, or treatment recommendations. A normal-range numerical estimate does not confirm patient physiological health. All outputs require independent clinician verification."

### Example 5: Degraded SQI with Low Model Uncertainty (Safety Override Test)
- **Review Required:** **True** (Triggers: `['COMPROMISED_SIGNAL_QUALITY']`)
- **Safety Result:** Low uncertainty ($\hat{\sigma} = 1.3$ bpm) **did not suppress** review or warnings.
- **Narrative Guardrail:**
  > "Important Safety Notice: Low predicted model uncertainty does NOT confirm prediction reliability or override warnings when input modalities are degraded, missing, or operating out-of-distribution."

---

## 6. Automated Validation & Safety Enforcement

Every explanation is validated via [explanation_validator.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/src/clinical_nlp/explanation_validator.py):
1. **Pathway Separation Check:** Verifies zero occurrence of research keywords (`"ground-truth"`, `"reference annotation"`, `"annotator 1"`) or reference fields in `LIVE_INFERENCE` mode.
2. **Numerical Provenance:** Regular expressions (`(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![0-9])`) extract all numbers, verifying that each maps to an allowed threshold or explicit measurement. Ungrounded numbers immediately raise a `ValueError`.
3. **Prohibited Phrase Detection:** Affirmative diagnostic and prescriptive terms (`"diagnosed with"`, `"has apnea"`, `"patient is healthy"`, `"prescribe"`, `"proves rsa"`) are strictly blocked.
4. **Uncertainty & Review Safety:** Programmatically enforces that `(is_ood or bad_sqi)` strictly requires `requires_review = True`, regardless of whether uncertainty is `LOW`.
5. **Logical Consistency:** Enforces that missing modalities cannot claim bimodal synchronization, degraded SQI must raise warnings, and pause flags must trigger review flags.

---

## 7. Test Results

The dedicated suite [tests/test_clinical_nlp.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/tests/test_clinical_nlp.py) covers 18 safety and validation scenarios:
- `test_pydantic_schema_validation`: PASSED
- `test_evidence_extraction`: PASSED
- `test_missing_modality_handling`: PASSED
- `test_poor_signal_quality_handling`: PASSED
- `test_uncertainty_handling`: PASSED
- `test_prolonged_pause_flag_handling`: PASSED
- `test_attribution_evidence_grounding`: PASSED
- `test_no_unsupported_diagnosis_generation`: PASSED
- `test_numerical_provenance_validation`: PASSED
- `test_reproducible_deterministic_explanations`: PASSED
- `test_invalid_or_missing_input_handling`: PASSED
- `test_reference_labels_cannot_enter_live_inference`: PASSED
- `test_reference_pause_flags_cannot_become_live_alerts`: PASSED
- `test_research_and_live_schemas_separated`: PASSED
- `test_zero_replaced_ppg_marked_experimental_ood`: PASSED
- `test_low_uncertainty_cannot_suppress_signal_quality_warning`: PASSED
- `test_sqi_categories_use_documented_thresholds`: PASSED
- `test_no_causal_failure_or_mechanism_claims`: PASSED

### Full Project Test Suite Execution:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
**Results:** **72 passed out of 72 tests in 18.41 seconds** across all milestone suites. Zero regressions.

---

## 8. Scientific Limitations & Future Work

1. **Uncalibrated Aleatoric Uncertainty:**
   - *Limitation:* The predicted log-variance $\log(\sigma^2)$ represents model output variance on the training distribution. It does not provide mathematically guaranteed coverage intervals on unseen out-of-distribution patients.
   - *Future Work:* Incorporate split conformal prediction or empirical calibration in Milestone 6 to provide mathematically bounded prediction intervals.
2. **Deterministic vs. Generative NLP:**
   - *Limitation:* The rule-based template library ensures 100% evidence fidelity, zero hallucination, and full numerical provenance, but exhibits restricted lexical variety.
   - *Future Work:* In Milestone 6, semantic communication will transmit the validated structured JSON evidence packets over bandwidth-constrained telemetry links, allowing edge or server-side rendering.
3. **Absence of a Validated Unimodal Model:**
   - *Limitation:* CardioRespNet is an obligate bimodal model. In unimodal zero-replacement ablation, predictions drift toward the empirical training prior ($16.78$ bpm).
   - *Future Work:* Future architectures could incorporate masked modality pretraining or explicit unimodal fallback networks.
