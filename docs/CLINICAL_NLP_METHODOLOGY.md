# Clinical NLP Explanation Engine Methodology (v2.0.0)

This document details the architecture, evidence extraction rules, schema design, deterministic language generation, safety guardrails, evidence-pathway separation, and validation procedures for **Milestone 5** of the Final-Year Research Project: *"Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP"*.

---

## 1. Objectives & Clinical Safety Principles

The primary objective of the Clinical NLP Explanation Engine (`src/clinical_nlp/`) is to translate deep learning predictions, aleatoric uncertainty estimates, signal quality indices (SQI), and Integrated Gradients attributions into structured, clinically intelligible, verifiable, and safety-audited narrative explanations.

### Clinical Safety & Governance Principles
1. **Zero Unsupported Diagnoses:** The engine never generates medical diagnoses (e.g., "patient has apnea", "patient has COPD", "patient is healthy"). Numerical values within normal adult physiological ranges (e.g., 16.2 bpm) must never be framed as proof of physiological health or clinical stability.
2. **Zero Therapeutic Prescriptions:** The engine never recommends medications, ventilator adjustments, or clinical interventions.
3. **Strict Evidence Grounding & Provenance:** Every numerical value and attribution claim in the generated explanation must originate directly from an explicit measurement in the structured evidence packet.
4. **Strict Dual-Pathway Isolation:** Prospective `LIVE_INFERENCE` operation is strictly separated from retrospective `RESEARCH_EVALUATION` benchmarking. Ground truth reference targets, annotator metadata, error metrics, and reference-derived breath pauses are quarantined from live inference.
5. **Separation of Uncertainty and Signal Quality:** Internal model variance (aleatoric uncertainty head) must remain explicitly distinct from external signal corruption (ECG and PPG SQI). Low model uncertainty must never suppress alerts for degraded or missing modalities.
6. **Non-Causal Attribution Phrasing:** Model attribution peaks around cardiac landmarks (e.g., QRS complexes or systolic pulse peaks) are described strictly as algorithmic gradient sensitivity, never as causal proof of biological mechanisms such as Respiratory Sinus Arrhythmia (RSA) or Respiratory-Induced Amplitude Modulation (RIAM).
7. **Non-Diagnostic Pause Alerting:** Extended respiratory intervals ($> 15.0$ seconds) derived from manual research annotations are reported strictly as retrospective annotation observations, accompanied by an explicit disclaimer that they do not constitute confirmed central or obstructive sleep apnea.
8. **Explicit OOD Modality Handling:** The engine explicitly flags missing or experimentally zero-replaced channels as out-of-distribution (OOD) and discloses that no validated unimodal model currently exists.

---

## 2. Input Evidence Sources & Dual-Pathway Architecture

```
+---------------------------------------------------------------------------------------------------+
|                                      INPUT EVIDENCE SOURCES                                       |
+------------------------------------+----------------------------------+---------------------------+
| Telemetry Waveforms & SQI          | CardioRespNet Heads              | Verified XAI Outputs      |
| - Filtered ECG & PPG (125 Hz)      | - rr_pred: scalar RR in [4, 60]  | - ECG R-peak Conc Factor  |
| - compute_ecg_sqi (Kurtosis, QRS)  | - log_variance: aleatoric var    | - PPG Pulse Conc Factor   |
| - compute_ppg_sqi (Rhythm, Skew)   | - phase_head: 118-frame envelope | - IG Completeness Residual|
| - Flatline & Missing Sample Checks | - Attention: [4, 118, 118] maps  | - Baseline: zero/smoothed |
+------------------------------------+----------------------------------+---------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                           EVIDENCE EXTRACTION & PATHWAY DISPATCH                                  |
|                                                                                                   |
|  [PATHWAY A: LIVE_INFERENCE]                       [PATHWAY B: RESEARCH_EVALUATION]               |
|  - Real-time signal waveforms & SQI                - All live evidence PLUS:                      |
|  - Model predictions & aleatoric variance          - Annotator reference respiratory rate         |
|  - Integrated Gradients attribution metrics        - Absolute prediction error (MAE)              |
|  - STRICTLY QUARANTINED: No reference RR,           - Retrospective reference pause annotations    |
|    no annotator IDs, no reference pause flags      - Benchmark identifiers                        |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                                      src/clinical_nlp/                                            |
|                                                                                                   |
|  1. evidence_extractor.py: Normalizes, extracts, and tiers measurements into typed payloads       |
|  2. explanation_schema.py: Validates fields via Pydantic v2 schemas (dual-mode support)          |
|  3. clinical_templates.py: Deterministic rule-based template generation                           |
|  4. explanation_validator.py: Pathway separation, provenance, safety, & consistency checks        |
|  5. explanation_generator.py: End-to-end pipeline orchestrator                                    |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                        OUTPUT: StructuredClinicalExplanation (JSON & Text)                        |
+---------------------------------------------------------------------------------------------------+
```

---

## 3. Strict Dual-Pathway Evidence Separation

To ensure scientific integrity and eliminate benchmark data leakage into remote patient monitoring operations, the system enforces two distinct execution modes:

### 3.1 `LIVE_INFERENCE` Mode
- **Operating Context:** Real-time clinical monitoring or live telemonitoring inference.
- **Allowed Inputs:** Sensor waveforms (ECG, PPG), real-time signal quality metrics, raw model outputs ($\hat{y}, \hat{\sigma}$), Integrated Gradients attributions.
- **Forbidden Inputs / Fields:**
  - `research_evaluation` context is strictly `None`.
  - Reference respiratory rate (`reference_rr_bpm`) is quarantined.
  - Annotator identifiers (`annotator_id`) are quarantined.
  - Prediction error calculations (`prediction_error_bpm`) are quarantined.
  - Reference annotation pause flags (`reference_pause_flag`) are quarantined.
  - Evidence source for prolonged pauses is marked `LIVE_DETECTOR_UNAVAILABLE`.
- **Validation Enforcement:** `ExplanationValidator.check_pathway_separation` raises a critical error if any benchmark keyword (`"ground-truth"`, `"reference annotation"`, `"annotator 1"`, `"prediction error"`) or reference key appears in a `LIVE_INFERENCE` explanation.

### 3.2 `RESEARCH_EVALUATION` Mode
- **Operating Context:** Offline retrospective model validation, benchmark auditing, or algorithm verification.
- **Allowed Inputs:** All live inference inputs PLUS ground-truth breath annotations, reference respiratory rate, absolute prediction error, and reference pause timestamps.
- **Explicit Labeling:** All ground-truth comparisons are explicitly demarcated as research-only observations (`"Research Benchmark Context: The independent ground-truth respiratory rate from Annotator 1 is..."`).
- **Pause Disclaimers:** Any reference-derived extended interval ($> 15.0$ seconds) must carry the explicit disclaimer that it reflects reference annotation timing in an offline research setting and does not constitute a clinical diagnosis of central or obstructive sleep apnea.

---

## 4. Signal Quality Indices & Threshold Characterization

Signal quality is computed on 30-second windows sampled at 125 Hz using standardized statistical and spectral indicators.

### 4.1 ECG Signal Quality Index Formulation
The composite ECG SQI is defined as a weighted linear combination of three normalized sub-indices:
$$\text{SQI}_\text{ECG} = 0.40 \cdot Q_\text{kurt} + 0.40 \cdot Q_\text{spec} + 0.20 \cdot Q_\text{qrs}$$
Where:
- $Q_\text{kurt} \in [0, 1]$ evaluates the kurtosis of the bandpass-filtered waveform relative to Gaussian noise ($k = 5$ baseline).
- $Q_\text{spec} \in [0, 1]$ measures the ratio of QRS spectral power (5–15 Hz) to total power (0.5–40 Hz).
- $Q_\text{qrs} \in [0, 1]$ assesses the regularity and physiological plausibility of detected QRS intervals.

### 4.2 PPG Signal Quality Index Formulation
The composite PPG SQI evaluates waveform morphology and rhythm consistency:
$$\text{SQI}_\text{PPG} = 0.40 \cdot Q_\text{skew} + 0.40 \cdot Q_\text{spec} + 0.20 \cdot Q_\text{rhythm}$$
Where:
- $Q_\text{skew} \in [0, 1]$ assesses skewness characteristics expected in typical arterial pulse waveforms ($s > 0$).
- $Q_\text{spec} \in [0, 1]$ measures spectral concentration within the fundamental pulse band (0.8–3.0 Hz).
- $Q_\text{rhythm} \in [0, 1]$ computes beat-to-beat peak timing stability.

### 4.3 Engineering Categorization vs Clinical Validation
The engine categorizes composite SQI values into four tiers:
- **`OPTIMAL`**: Composite SQI $\ge 0.70$.
- **`ACCEPTABLE`**: $0.50 \le \text{Composite SQI} < 0.70$.
- **`DEGRADED`**: Composite SQI $< 0.50$.
- **`UNUSABLE`**: Flatline ($> 2.0$ seconds), NaN/Inf, or gross sensor disconnection.

> [!IMPORTANT]
> **Provisional Engineering Thresholds Notice:**
> The thresholds ($\ge 0.70$ Optimal, $0.50\text{--}0.70$ Acceptable, $< 0.50$ Degraded) are **provisional engineering boundaries** established during preprocessing optimization on the BIDMC development partition. They are designed for automated pipeline filtering and do not represent clinically validated diagnostic thresholds established by medical regulatory consensus. This disclaimer is formally embedded in `SignalQualityMetrics.thresholds_note`.

---

## 5. Missing Modalities & Out-of-Distribution Handling

CardioRespNet was designed and trained as an **obligate bimodal neural network** requiring simultaneous ECG and PPG waveform inputs. In Milestone 4, modality ablation experiments evaluated input zero-replacement as a stress test.

### 5.1 Modality Status Taxonomy
Every channel is explicitly categorized into one of four mutually exclusive states:
1. `NORMAL`: Sensor active, quality tier `OPTIMAL` or `ACCEPTABLE`.
2. `MODALITY_LOW_QUALITY`: Sensor active, but quality tier `DEGRADED` or `UNUSABLE`.
3. `MODALITY_MISSING`: Sensor completely absent, dropped, or flatlined.
4. `MODALITY_EXPERIMENTALLY_ZERO_REPLACED`: Channel artificially set to zero as a benchmark stress test.

### 5.2 Out-of-Distribution (OOD) Safety Disclaimers
Whenever an input modality is `MODALITY_MISSING` or `MODALITY_EXPERIMENTALLY_ZERO_REPLACED`:
- `is_out_of_distribution` is set to `True`.
- `validated_unimodal_model` is explicitly set to `False`.
- The explanation text includes the explicit warning:
  > *"Out-of-Distribution Warning: CardioRespNet was trained as a bimodal neural network requiring simultaneous ECG and PPG. Operating with a missing or zero-replaced channel creates an out-of-distribution input condition. There is currently no separately trained and validated unimodal model for this configuration."*
- `requires_review` is forced to `True`, appending `OUT_OF_DISTRIBUTION_MODALITY_CONDITION` to `review_reasons`.

### 5.3 Scientific Explanation of Covariate Shift
In Milestone 4, replacing PPG with zeros produced an apparent validation MAE of 2.33 bpm (vs bimodal 2.76 bpm). The Clinical NLP engine does not interpret this as unimodal superiority. The text and documentation explicitly clarify that zero replacement induces a $+1.11$ bpm upward covariate shift that accidentally offset the baseline negative bias ($-1.15$ to $-0.05$ bpm) on this specific validation partition. The model without inputs (null baseline) predicts a near-constant $16.78$ bpm (the empirical training mean), confirming that unimodal zeroing reflects regression to the prior rather than learned physiology.

---

## 6. Uncertainty Head Safety Guardrails

CardioRespNet outputs a scalar prediction $\hat{y}$ and log-variance $\hat{s} = \log(\hat{\sigma}^2)$. The uncertainty standard deviation is:
$$\hat{\sigma} = \exp(0.5 \cdot \hat{s}) \quad [\text{bpm}]$$

### 6.1 Uncertainty Tiers
- **`LOW`**: $\hat{\sigma} < 1.7$ bpm
- **`MODERATE`**: $1.7 \le \hat{\sigma} < 2.5$ bpm
- **`ELEVATED`**: $\hat{\sigma} \ge 2.5$ bpm

### 6.2 Safety Override Prohibition
In poorly conditioned neural networks, uncalibrated uncertainty heads can predict spuriously low uncertainty despite corrupted or missing inputs. To prevent unsafe failure modes:
1. **Low Uncertainty Cannot Override Poor Quality:** If signal quality is `DEGRADED` or `UNUSABLE`, or if modalities are OOD, `requires_review` remains `True` regardless of $\hat{\sigma}$.
2. **Explicit Narrative Guardrail:** When low uncertainty co-occurs with corrupted or OOD inputs, the narrative appends:
   > *"Important Safety Notice: Low predicted model uncertainty does NOT confirm prediction reliability or override warnings when input modalities are degraded, missing, or operating out-of-distribution."*
3. **Validator Enforcement:** `ExplanationValidator.check_uncertainty_and_review_safety` programmatically rejects any explanation where low uncertainty is used to suppress review requirements during sensor corruption.

---

## 7. Non-Causal Attribution Phrasing & Failure Characterization

Integrated Gradients attributions reflect neural network gradient sensitivity ($\frac{\partial F}{\partial x}$).

### 7.1 Non-Causal Framing
Attribution concentration factors ($C_\text{ROI} = \frac{\% \text{ Energy}}{\% \text{ Time}}$) are reported descriptively. Every attribution explanation appends the methodological disclaimer:
> *"Methodological Note: Integrated Gradients attributions reflect the neural network's gradient sensitivity to these temporal intervals; they do not establish which physiological mechanism (such as Respiratory Sinus Arrhythmia or amplitude modulation) the model utilized."*

### 7.2 Removal of Generalized Causal Failure Claims
Earlier drafts asserted that model errors occur primarily during rapid breathing or irregular morphology. Milestone 5 eliminates all generalized failure claims. High error windows ($|\hat{y} - y_\text{ref}| > 5.0$ bpm) are reported purely as window-specific evaluation observations:
> *"Analysis Note: In this specific evaluation window, an absolute error of X.X bpm was observed between the model prediction and reference annotation. Attribution or morphological analysis of this individual window does not establish a causal failure mechanism."*

---

## 8. Automated Validation & Quality Assurance (`explanation_validator.py`)

Every generated explanation must pass five programmatic validation checks before delivery:
1. **Pathway Separation Check:** Verifies zero presence of research keywords or ground truth fields in `LIVE_INFERENCE` mode.
2. **Prohibited Phrase Detection:** Detects unauthorized diagnostic claims (`"diagnosed with"`, `"patient is healthy"`), prescriptions, or mechanistic overstatements (`"proves rsa"`).
3. **Numerical Provenance Verification:** Confirms that every floating point number in the text originates from evidence or allowable threshold constants ($\pm 0.15$ tolerance).
4. **Uncertainty & Review Safety Check:** Asserts that low model uncertainty does not suppress `requires_review` when signals are degraded or OOD.
5. **Logical Consistency Checks:** Validates consistency between structured flags and narrative assertions.
