# Explainable Semantic Health Event (ESHE) Framework Methodology

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 6 — ESHE Framework  
**Module:** `src/semantic_communication/`  
**Schema Version:** 1.0.0  

---

## 1. Research Context and Formulation

In remote patient monitoring (RPM), transmitting continuous raw physiological waveforms (e.g. multi-channel ECG and photoplethysmography at 125 Hz) incurs significant communication bandwidth, storage overhead, and edge processing costs. Furthermore, raw waveforms or black-box point estimates do not convey model uncertainty, input signal quality, attribution grounding, or clinical governance guardrails.

The **Explainable Semantic Health Event (ESHE)** is a structured, machine-readable semantic representation designed to convert deep learning outputs (from `CardioRespNet`), signal quality indices (SQI), Explainable AI attributions (Integrated Gradients), and validated clinical explanations into standardized, compact health-event messages suitable for low-bandwidth communication channels (e.g., MQTT, CoAP, WebSockets).

> [!NOTE]
> **Research Contribution Disclaimer:**  
> ESHE is a proposed research contribution within this thesis framework. It is designed to evaluate semantic communication efficiency and evidence traceability in simulated telemonitoring workflows. It does not represent an established regulatory standard or clinically validated diagnostic protocol. Comparative clinical utility requires future prospective clinical trials.

---

## 2. ESHE Event Schema Specification

The schema is formalized via strict **Pydantic v2** models in [src/semantic_communication/eshe_schema.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_schema.py) with forbidden extra keys (`extra="forbid"`) and explicit physical units:

```python
class ESHEEvent(BaseModel):
    # Identification & Versioning
    event_id: str                      # Globally unique deterministic event ID
    schema_version: str = "1.0.0"       # Semantic schema version
    pipeline_mode: Literal["LIVE_INFERENCE", "RESEARCH_EVALUATION"]
    timestamp: str                     # ISO 8601 UTC timestamp

    # Temporal Bounds (seconds from recording start)
    window_start_sec: float            # ge=0.0
    window_end_sec: float              # gt=window_start_sec

    # Semantic Classification
    event_type: ESHEEventType          # Engineering classification enum

    # CardioRespNet Core Prediction
    predicted_rr_bpm: Optional[float]  # Scalar rate in [4.0, 60.0] bpm, or None

    # Uncertainty Head
    model_uncertainty_sigma: Optional[float] # Aleatoric std sigma in bpm
    uncertainty_status: str            # LOW, MODERATE, ELEVATED, UNAVAILABLE

    # Signal Quality & Channel States
    signal_quality: SignalQualitySummary
    available_modalities: List[str]    # ['ECG', 'PPG'], ['ECG'], etc.
    modality_status: Dict[str, str]    # {'ECG': 'NORMAL', 'PPG': 'NORMAL'}
    is_out_of_distribution: bool       # True if missing or zero-replaced
    validated_unimodal_model: bool = False  # Strictly False (obligate bimodal)

    # Clinical Governance Narrative & XAI
    explanation: str                   # Validated clinical narrative text
    xai_evidence: Optional[XAIEvidenceSummary]
    requires_review: bool              # Manual verification trigger
    review_reasons: List[str]          # Specific review triggers
    priority_inputs: List[str]         # Prioritized modalities ['ECG', 'PPG']
    source_model: str = "CardioRespNet_v1"

    # Data Provenance & Linkage
    original_signal_reference: Optional[OriginalSignalReference]

    # Retrospective Benchmarking (Research Mode ONLY)
    research_metadata: Optional[ESHEResearchMetadata] = None
```

---

## 3. Strict Evidence Separation

ESHE structurally enforces the Milestone 5 evidence separation rules at the schema validation layer:

### 3.1 `LIVE_INFERENCE` Mode
- **Operating Context:** Prospective live clinical telemonitoring.
- **Allowed Contents:** Real-time waveform SQI, model inference ($\hat{y}, \hat{\sigma}$), attribution summaries, priority inputs, signal references, and clinical governance disclaimers.
- **Structural Quarantine:**
  - `research_metadata` is strictly `None`.
  - Passing `research_metadata` raises an immediate `ValueError` (*Safety Violation: research_metadata is prohibited in LIVE_INFERENCE mode*).
  - The narrative `explanation` is scanned to block research keywords (`"ground-truth"`, `"reference annotation"`, `"annotator 1"`, `"prediction error"`).
  - `reference_pause_flag` is never populated. Reference pauses cannot generate live clinical apnea alarms.

### 3.2 `RESEARCH_EVALUATION` Mode
- **Operating Context:** Offline algorithm benchmarking and retrospective audit.
- **Permitted Contents:** Ground-truth reference respiratory rates, reference annotator identifiers, absolute prediction errors, and retrospective pause intervals.
- **Confined Storage:** All benchmark data must reside exclusively within the nested `research_metadata` container, which includes the mandatory boundary disclaimer:
  > *"RESEARCH ONLY: Reference targets and error metrics are retrospective benchmarks and are not available in live deployment."*

---

## 4. Engineering Event Categorization

ESHE defines six mutually exclusive engineering event categories via `ESHEEventType`:

```
+─────────────────────────────+───────────────────────────────────────────────────────────+
| Event Type                  | Engineering Condition & Trigger Rule                      |
+─────────────────────────────+───────────────────────────────────────────────────────────+
| EXPERIMENTAL_OOD_WARNING    | Input modality was artificially zero-replaced in ablation |
| MODALITY_UNAVAILABLE        | Sensor stream missing, dropped, or flatlined              |
| SIGNAL_QUALITY_WARNING      | Composite SQI < 0.50, UNUSABLE tier, or is_usable is False|
| MODEL_UNCERTAINTY_WARNING   | Predicted uncertainty sigma >= 2.5 bpm (ELEVATED tier)    |
| MANUAL_REVIEW_REQUIRED      | requires_review is True (pause flag, rate outlier, etc.)  |
| RESPIRATORY_RATE_ESTIMATE   | Normal bimodal operation, clean SQI, acceptable variance  |
+─────────────────────────────+───────────────────────────────────────────────────────────+
```

> [!WARNING]
> **Non-Diagnostic Classification:**  
> These categories represent algorithmic state and signal integrity classifications, **not medical diagnoses**. The framework does not infer medical conditions (such as obstructive sleep apnea, tachypnea syndrome, or clinical decompensation) from these flags.

---

## 5. Deterministic Event Construction (`ESHEBuilder`)

The event builder ([src/semantic_communication/eshe_builder.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_builder.py)) translates validated `StructuredClinicalExplanation` objects into ESHE events following a deterministic workflow:

```
StructuredClinicalExplanation (from Milestone 5)
  │
  ├── 1. Classify Event Type (Priority Hierarchy: OOD -> Missing -> SQI -> Uncertainty -> Review -> Estimate)
  ├── 2. Compute Priority Inputs (Evaluates SQI quality and Integrated Gradients concentration factors)
  ├── 3. Map Modality Status (NORMAL, LOW_QUALITY, MISSING, EXPERIMENTALLY_ZERO_REPLACED)
  ├── 4. Generate Signal Reference Linkage (Computes cryptographic SHA-256 checksum of raw waveforms)
  ├── 5. Isolate Research Metadata (Constructs research_metadata if in RESEARCH mode; enforces None in LIVE)
  └── 6. Formulate Deterministic Event ID (e.g. eshe_live_bidmc43_w6_66a940e0)
  │
  ▼
ESHEEvent (Pydantic v2 Validated)
```

### 5.1 Cryptographic Waveform Checksum
To ensure uncompromised data provenance between the edge semantic event and raw hospital sensor archives, `ESHEBuilder.build_signal_reference` computes a SHA-256 digest over the raw 30-second waveform byte array. This enables prospective verification of data provenance without continuously transmitting raw signal arrays.

---

## 6. Serialization and Communication Efficiency

Transmission efficiency is evaluated across four standardized tiers:

```
1. Raw Waveforms: 30s @ 125 Hz bimodal (3,750 samples x 2 channels x 4 bytes float32)
   └─ Size: 30,000 bytes

2. Canonical Pretty JSON (indent=2)
   └─ Self-describing, human-readable reference JSON (Mean: 3,547.3 bytes)

3. Canonical Compact JSON (unindented)
   └─ Standard JSON without whitespace (Mean: 3,362.5 bytes)

4. Field-Minified Compact JSON (`to_compact_json`)
   └─ Deterministic short-key mapping (`eid`, `rr`, `sig`, `sq`, etc.) (Mean: 2,673.9 bytes)

5. Compressed Compact Binary (`to_compact_bytes`)
   └─ Deflate/zlib compressed minified binary (Mean: 1,386.0 bytes)
```

### 6.1 Communication Efficiency Benchmark Results

Across the 11 validation and edge case windows, empirical measurements demonstrated:
- **Bandwidth Reduction vs. Raw Waveforms:** **95.38%** (from 30,000 bytes down to a mean of 1,386.0 bytes).
- **Payload Reduction vs. Canonical JSON:** **58.78%** (from 3,362.5 bytes down to 1,386.0 bytes).
- **Round-Trip Fidelity:** **100%** exact reconstruction across all fields upon deserialization via `ESHESerializer.from_compact_bytes`.

---

## 7. Safety Validation and Guardrails

The schema enforces programmatic guardrails to guarantee patient safety:
1. **Low Uncertainty Cannot Suppress Review:** If `signal_quality.is_usable == False` or `is_out_of_distribution == True`, setting `requires_review = False` triggers an immediate validation failure (`ValueError: Safety Violation: requires_review must be True...`).
2. **Prohibition of Unimodal Claims:** `validated_unimodal_model` is structurally restricted to `False`. Attempting to instantiate an event claiming a validated unimodal model fails validation.
3. **Temporal Sanity:** Windows where `window_end_sec <= window_start_sec` are rejected.
4. **Physiological Range Bounds:** Scalar predictions are constrained to $[4.0, 60.0]$ bpm; values outside this range are rejected.
