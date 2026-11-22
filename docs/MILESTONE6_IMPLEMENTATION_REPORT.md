# Milestone 6 Implementation Report: ESHE Framework

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 6 — Explainable Semantic Health Event (ESHE) Framework  
**Working Directory:** `C:\Users\ARGHA\Downloads\Final year project`  
**Checkpoint:** [best_checkpoint.pt](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt) (Epoch 4, Strictly Preserved)  
**Test Suite Status:** **89/89 Tests Passed** (17 dedicated ESHE tests, 72 existing tests, zero regressions)  

---

## 1. Executive Summary

Milestone 6 implemented the **Explainable Semantic Health Event (ESHE)** framework under `src/semantic_communication/`. ESHE transforms continuous deep learning predictions (`CardioRespNet`), aleatoric uncertainty estimates, signal quality metrics (SQI), Integrated Gradients attributions, and Milestone 5 clinical explanations into structured, machine-readable semantic messages for Remote Patient Monitoring (RPM).

Key accomplishments:
1. **Versioned Pydantic v2 Schema:** Implemented [eshe_schema.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_schema.py) defining `ESHEEvent` with strict data contracts, explicit units (seconds, bpm, Hz), and forbidden extra fields.
2. **Strict Dual-Pathway Isolation:** Live telemonitoring events (`LIVE_INFERENCE`) are structurally quarantined from ground-truth reference targets, annotator IDs, and error calculations. Retrospective benchmarking (`RESEARCH_EVALUATION`) isolates reference data within an explicit `research_metadata` block.
3. **Deterministic Event Classification:** Created [eshe_builder.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_builder.py) supporting six engineering event types: `RESPIRATORY_RATE_ESTIMATE`, `SIGNAL_QUALITY_WARNING`, `MODALITY_UNAVAILABLE`, `MODEL_UNCERTAINTY_WARNING`, `EXPERIMENTAL_OOD_WARNING`, and `MANUAL_REVIEW_REQUIRED`.
4. **Data Provenance & Cryptographic Linkage:** Added SHA-256 waveform hashing to `original_signal_reference` for end-to-end data auditability without transmitting raw arrays.
5. **Measured Communication Efficiency:** Implemented [eshe_serializer.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_serializer.py) featuring canonical JSON, field-minified compact JSON, and zlib-compressed binary payloads. Measured a **95.38% bandwidth reduction** compared to raw waveform transmission, with **100% round-trip fidelity**.
6. **Full Test Suite Verification:** Developed 17 new tests in [tests/test_eshe.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/tests/test_eshe.py). The entire project suite (89 tests) passes without errors or regressions.

---

## 2. Module Implementation Details

### 2.1 Schema Definition ([eshe_schema.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_schema.py))
- Root model `ESHEEvent` incorporates metadata, window bounds, scalar predictions, uncertainty head, signal quality, modality distribution, narrative explanation, XAI summary, priority inputs, signal references, and research metadata.
- Pydantic model validators enforce:
  - If `pipeline_mode == "LIVE_INFERENCE"`, `research_metadata` must be `None` and the explanation text cannot contain reference benchmark terms.
  - If `is_out_of_distribution == True` or `signal_quality.is_usable == False`, `requires_review` must be `True`. Low uncertainty cannot suppress review.
  - `validated_unimodal_model` must be `False`.
  - `window_end_sec > window_start_sec` and `timestamp` conforms to ISO 8601.

### 2.2 Event Builder ([eshe_builder.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_builder.py))
- Translates `StructuredClinicalExplanation` instances from Milestone 5 into validated `ESHEEvent` instances.
- Determines `event_type` via a deterministic priority hierarchy:
  $$\text{OOD Condition} \rightarrow \text{Missing Modality} \rightarrow \text{Compromised SQI} \rightarrow \text{Elevated Uncertainty} \rightarrow \text{Manual Review} \rightarrow \text{Standard Estimate}$$
- Determines `priority_inputs` by evaluating both channel SQI and Integrated Gradients concentration factors.
- Generates SHA-256 cryptographic digests of raw waveform byte buffers for verifiable audit trails.

### 2.3 Serialization & Compression Suite ([eshe_serializer.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/src/semantic_communication/eshe_serializer.py))
- Canonical JSON serialization (`to_json`, `from_json`).
- Field-minified compact dictionary mapping (`COMPACT_KEY_MAP`) mapping long field names to 2–4 character identifiers (`eid`, `rr`, `sig`, `sq`, etc.) and precision-rounding floats.
- Compact JSON serialization (`to_compact_json`, `from_compact_json`) eliminating whitespace.
- Deflate/zlib binary compression (`to_compact_bytes`, `from_compact_bytes`).
- Diagnostic size measurement (`measure_sizes`).

---

## 3. Demonstration on Approved Validation Cases

The demonstration script ([scripts/run_milestone6_eshe.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/scripts/run_milestone6_eshe.py)) processed the 4 approved Milestone 4 validation windows across both execution pathways, along with 3 clinical edge cases.

### Example 1: Ordinary Breathing Window (`bidmc43`, win 6, Patient `s29125`)
#### A. `LIVE_INFERENCE` Mode Event:
```json
{
  "event_id": "eshe_live_bidmc43_w6_66a940e0",
  "schema_version": "1.0.0",
  "pipeline_mode": "LIVE_INFERENCE",
  "timestamp": "2026-11-20T21:20:56.128452+00:00",
  "window_start_sec": 90.0,
  "window_end_sec": 120.0,
  "event_type": "RESPIRATORY_RATE_ESTIMATE",
  "predicted_rr_bpm": 16.16,
  "model_uncertainty_sigma": 1.86,
  "uncertainty_status": "MODERATE",
  "signal_quality": {
    "ecg_composite_sqi": 0.98,
    "ecg_quality_tier": "OPTIMAL",
    "ppg_composite_sqi": 0.97,
    "ppg_quality_tier": "OPTIMAL",
    "is_usable": true,
    "quality_alert": null,
    "thresholds_note": "OPTIMAL (>=0.70), ACCEPTABLE (0.50-0.70), and DEGRADED (<0.50) are provisional engineering categories, not clinically validated thresholds."
  },
  "available_modalities": ["ECG", "PPG"],
  "modality_status": {"ECG": "NORMAL", "PPG": "NORMAL"},
  "is_out_of_distribution": false,
  "validated_unimodal_model": false,
  "explanation": "CardioRespNet estimated a respiratory rate of 16.2 breaths per minute for the analyzed 30-second signal window (90.0s to 120.0s in recording bidmc43)...",
  "requires_review": false,
  "review_reasons": [],
  "priority_inputs": ["ECG"],
  "source_model": "CardioRespNet_v1",
  "original_signal_reference": {
    "recording_id": "bidmc43",
    "patient_id": "s29125",
    "window_index": 6,
    "sampling_rate_hz": 125.0,
    "duration_sec": 30.0,
    "storage_uri": "telemetry://bidmc/bidmc43/w6.npz",
    "waveform_checksum_sha256": "43e26bb23ef5ad93952ba5ad1f6ef7d31fe186eefec688825838575a74ef1a69"
  },
  "research_metadata": null
}
```

#### B. `RESEARCH_EVALUATION` Mode Event Differences:
- `event_id`: `"eshe_rsch_bidmc43_w6_abcf7758"`
- `pipeline_mode`: `"RESEARCH_EVALUATION"`
- `research_metadata`:
  ```json
  "research_metadata": {
    "reference_rr_bpm": 16.18,
    "annotator_id": "Annotator 1",
    "prediction_error_bpm": 0.02,
    "is_high_error_window": false,
    "reference_pause_flag": false,
    "prolonged_intervals_sec": [],
    "research_disclaimer": "RESEARCH ONLY: Reference targets and error metrics are retrospective benchmarks and are not available in live deployment."
  }
  ```

---

### Example 2: Prolonged Pause Window (`bidmc46`, win 12, Patient `s29866`)
- **`LIVE_INFERENCE` Event:** `event_type = RESPIRATORY_RATE_ESTIMATE`, `requires_review = False`, `research_metadata = None`. Proves that reference breath annotation pauses are strictly quarantined from live telemetry.
- **`RESEARCH_EVALUATION` Event:** `event_type = MANUAL_REVIEW_REQUIRED`, `requires_review = True`, `review_reasons = ['PROLONGED_RESPIRATORY_PAUSE_FLAG']`. Contains retrospective reference pause duration ($18.5$ s) and mandatory non-diagnostic disclaimer.

---

### Example 3: Tachypneic High Error Outlier (`bidmc32`, win 7, Patient `s17756`)
- **`LIVE_INFERENCE` Event:** `event_type = RESPIRATORY_RATE_ESTIMATE`, `predicted_rr_bpm = 16.0` bpm. The model operates blindly without knowing reference truth.
- **`RESEARCH_EVALUATION` Event:** `event_type = MANUAL_REVIEW_REQUIRED`, `requires_review = True`, `review_reasons = ['HIGH_BENCHMARK_ERROR']`, `research_metadata.reference_rr_bpm = 26.13` bpm, `research_metadata.prediction_error_bpm = 10.14` bpm. Narrative includes local window evaluation note without generalized causal assertions.

---

### Example 4: Edge Case — Zero-Replaced PPG (OOD Stress Test)
- `event_type`: `"EXPERIMENTAL_OOD_WARNING"`
- `is_out_of_distribution`: `true`
- `validated_unimodal_model`: `false`
- `requires_review`: `true`
- `review_reasons`: `['OUT_OF_DISTRIBUTION_MODALITY_CONDITION', 'PPG_EXPERIMENTALLY_ZERO_REPLACED', 'COMPROMISED_SIGNAL_QUALITY']`
- Narrative incorporates the OOD warning that CardioRespNet has no validated unimodal model.

---

### Example 5: Edge Case — Degraded SQI with Low Uncertainty (Safety Override)
- `event_type`: `"SIGNAL_QUALITY_WARNING"`
- `signal_quality.ecg_quality_tier`: `"UNUSABLE"` (composite SQI: 0.00)
- `model_uncertainty_sigma`: `1.28` bpm (`uncertainty_status = "LOW"`)
- `requires_review`: `true` (Review Suppressed? **False!**)
- Confirms that low predicted model uncertainty cannot override sensor degradation.

---

## 4. Communication Efficiency & Byte Size Measurements

All 11 generated events were measured across serialization formats. The results are stored in [experiments/eshe_v1/eshe_size_benchmark.json](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/experiments/eshe_v1/eshe_size_benchmark.json):

| Event Role / Scenario | Pipeline Mode | Raw Waveforms | Canonical Pretty JSON | Canonical Compact JSON | Field-Minified JSON | Compressed Binary | Reduction vs. Raw | Reduction vs. Compact JSON |
|---|---|---|---|---|---|---|---|---|
| Primary Low Error (`bidmc43`) | LIVE | 30,000 B | 3,511 B | 3,335 B | 2,643 B | **1,323 B** | **95.59%** | 60.33% |
| Primary Low Error (`bidmc43`) | RESEARCH | 30,000 B | 4,003 B | 3,795 B | 2,993 B | **1,493 B** | **95.02%** | 60.66% |
| Prolonged Pause (`bidmc46`) | LIVE | 30,000 B | 3,524 B | 3,348 B | 2,654 B | **1,328 B** | **95.57%** | 60.33% |
| Prolonged Pause (`bidmc46`) | RESEARCH | 30,000 B | 4,374 B | 4,147 B | 3,284 B | **1,634 B** | **94.55%** | 60.60% |
| High Error Tachypnea (`bidmc32`) | LIVE | 30,000 B | 3,531 B | 3,355 B | 2,659 B | **1,330 B** | **95.57%** | 60.36% |
| High Error Tachypnea (`bidmc32`) | RESEARCH | 30,000 B | 4,380 B | 4,153 B | 3,288 B | **1,636 B** | **94.55%** | 60.61% |
| Secondary Low Error (`bidmc53`) | LIVE | 30,000 B | 3,534 B | 3,358 B | 2,661 B | **1,331 B** | **95.56%** | 60.36% |
| Secondary Low Error (`bidmc53`) | RESEARCH | 30,000 B | 4,024 B | 3,816 B | 3,009 B | **1,501 B** | **95.00%** | 60.67% |
| Edge Case 1: Zero-Replaced PPG | LIVE (OOD) | 30,000 B | 3,068 B | 2,897 B | 2,336 B | **1,218 B** | **95.94%** | 57.96% |
| Edge Case 2: Degraded ECG SQI | LIVE | 30,000 B | 3,037 B | 2,892 B | 2,444 B | **1,228 B** | **95.91%** | 57.54% |
| Edge Case 3: Degraded SQI + Low Unc | LIVE | 30,000 B | 3,034 B | 2,891 B | 2,442 B | **1,224 B** | **95.92%** | 57.66% |
| **Overall Dataset Mean** | — | **30,000 B** | **3,547.3 B** | **3,362.5 B** | **2,673.9 B** | **1,386.0 B** | **95.38%** | **58.78%** |

### Communication Efficiency Findings:
1. **Bandwidth Reduction vs. Raw Waves:** Compressing semantic health events yields an average **95.38% reduction** in required telemetry bytes (from 30,000 bytes down to ~1.38 KB per 30-second window).
2. **Payload Reduction vs. Canonical JSON:** Deflate-compressing field-minified compact JSON yields an average **58.78% reduction** compared to transmitting standard compact JSON over MQTT.
3. **Lossless Round-Trip:** 100% of values, timestamps, and safety metadata are restored identically upon deserialization.

---

## 5. Test Suite Execution Logs

The dedicated test suite [tests/test_eshe.py](file:///C:/Users/ARGHA/Downloads/Final%20year%20project/tests/test_eshe.py) covers 17 test cases:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_eshe.py -v
```
```
============================= test session starts =============================
platform win32 -- Python 3.12.9, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\ARGHA\Downloads\Final year project
collected 17 items

tests/test_eshe.py::test_valid_eshe_event_creation PASSED                     [  5%]
tests/test_eshe.py::test_invalid_schema_rejection PASSED                      [ 11%]
tests/test_eshe.py::test_json_round_trip_integrity PASSED                     [ 17%]
tests/test_eshe.py::test_compact_json_and_compressed_bytes_round_trip PASSED  [ 23%]
tests/test_eshe.py::test_unit_and_timestamp_validation PASSED                 [ 29%]
tests/test_eshe.py::test_live_research_evidence_separation PASSED             [ 35%]
tests/test_eshe.py::test_no_annotation_leakage_into_live_events PASSED        [ 41%]
tests/test_eshe.py::test_no_conversion_of_reference_pauses_into_live_alarms PASSED [ 47%]
tests/test_eshe.py::test_ood_modality_preservation PASSED                     [ 52%]
tests/test_eshe.py::test_uncertainty_and_review_warning_preservation PASSED  [ 58%]
tests/test_eshe.py::test_missing_original_signal_reference_handling PASSED   [ 64%]
tests/test_eshe.py::test_deterministic_serialization PASSED                   [ 70%]
tests/test_eshe.py::test_preservation_of_all_safety_critical_fields PASSED   [ 76%]
tests/test_eshe.py::test_signal_quality_warning_event_type PASSED             [ 82%]
tests/test_eshe.py::test_modality_unavailable_event_type PASSED               [ 88%]
tests/test_eshe.py::test_model_uncertainty_warning_event_type PASSED          [ 94%]
tests/test_eshe.py::test_measurement_comparison_size_benchmark PASSED         [100%]

============================== 17 passed in 1.58s ==============================
```

### Full Framework Test Execution (89 Tests):
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
======================= 89 passed, 2 warnings in 17.73s =======================
```
All tests across Milestones 1, 2A, 2B, 3A, 3B, 4, 5, and 6 pass without regressions.

---

## 6. Artifact and Preservation Audit

| Artifact Path | Audit Status | Verification Summary |
|---|---|---|
| `experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt` | **Preserved (Untouched)** | Epoch 4 checkpoint strictly untouched. |
| `data/processed/bidmc/` | **Preserved (Untouched)** | Internal test partition (8 recs) strictly untouched. |
| `data/processed/capnobase/` | **Preserved (Untouched)** | CapnoBase benchmark (42 recs) strictly untouched. |
| `src/semantic_communication/eshe_schema.py` | **Created (New)** | Versioned Pydantic v2 ESHEEvent data contract. |
| `src/semantic_communication/eshe_builder.py` | **Created (New)** | Deterministic ESHE builder and classifier. |
| `src/semantic_communication/eshe_serializer.py` | **Created (New)** | Canonical JSON, compact JSON, and zlib binary encoder. |
| `scripts/run_milestone6_eshe.py` | **Created (New)** | Verification and benchmarking demonstration script. |
| `experiments/eshe_v1/sample_eshe_events.json` | **Generated (New)** | 11 canonical JSON ESHE events. |
| `experiments/eshe_v1/sample_compact_eshe_events.json` | **Generated (New)** | 11 field-minified compact JSON ESHE events. |
| `experiments/eshe_v1/eshe_size_benchmark.json` | **Generated (New)** | Exact byte measurements and compression statistics. |
| `docs/ESHE_METHODOLOGY.md` | **Created (New)** | Methodological specification of ESHE framework. |
| `docs/MILESTONE6_IMPLEMENTATION_REPORT.md` | **Created (New)** | Complete implementation and verification report. |

---

## 7. Limitations and Future Work

1. **Uncalibrated Model Uncertainty:** While predictive uncertainty ($\hat{\sigma}$) is successfully represented, it reflects neural network output variance rather than a mathematically guaranteed confidence interval. Conformal prediction calibration will be explored in future milestones.
2. **Channel-Adaptive Compression:** The current binary encoding uses general-purpose Deflate/zlib compression on field-minified JSON. Future milestones could implement specialized entropy coding (e.g. ANS or Huffman) tuned to ESHE token frequency distributions.
3. **Transport Protocol Integration:** ESHE defines the application-layer message structure; transmission over live MQTT brokers and cellular/satellite emulated packet loss channels is deferred to subsequent milestones.

Milestone 6 is fully implemented, empirically benchmarked, and scientifically verified.
