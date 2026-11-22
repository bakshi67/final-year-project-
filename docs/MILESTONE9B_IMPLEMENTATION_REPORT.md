# MILESTONE 9B — END-TO-END INTEGRATION AND CLINICIAN DASHBOARD IMPLEMENTATION REPORT

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 9B (End-to-End Integration and Clinician Dashboard Implementation)  
**Status:** COMPLETE & VERIFIED  
**Working Directory:** `C:\Users\ARGHA\Downloads\Final year project`  
**Date:** November 2026  

---

## 1. Executive Summary & Objective

Milestone 9B establishes the complete integration of Milestones 1 through 8 into an operational, reproducible remote patient monitoring pipeline and an interactive clinical research dashboard. 

Prior milestones developed individual, modular research capabilities:
- **Milestones 1–3:** Dual-channel physiological signal acquisition, preprocessing, peak detection, and CardioRespNet deep learning architecture (1D ResNet + BiLSTM + Gaussian NLL aleatoric uncertainty estimation for respiratory rate).
- **Milestone 4:** Axiomatic XAI attribution using 60 Gauss-Legendre quadrature steps for Integrated Gradients with physiological peak grounding.
- **Milestone 5:** Domain-specific Clinical NLP narrative synthesis engine generating structured explanations.
- **Milestone 6:** Explainable Semantic Healthcare Event (ESHE) schema and canonical serialization.
- **Milestone 7:** Confidence-Aware Explainable Semantic Prioritization (CAESP) 7-dimensional scoring and deterministic tier-based queuing.
- **Milestone 8:** Reliable MQTT transport layer featuring durable SQLite outbox persistence, mock broker infrastructure, and application-level acknowledgment (`ApplicationAck`).

Milestone 9B connects these modules into a closed-loop 18-step demonstration pipeline (`src/integration/`) and deploys a polished, clinician-facing Streamlit research dashboard (`src/dashboard/`). The implementation strictly enforces all regulatory, scientific, and architectural constraints approved during Milestone 9A.

---

## 2. Integrity and Preservation Verification

Before and after all Milestone 9B integration and dashboard implementation work, cryptographic SHA-256 digests were computed to guarantee zero mutation or corruption of foundational research artifacts:

| Artifact | Absolute Path | Verified SHA-256 Hash | Status |
| :--- | :--- | :--- | :--- |
| **CardioRespNet Checkpoint** | `experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt` | `7aebb257d67f815772ecbd13985b0097612c3055518e3cfbfffe8b52404f35a5` | **FROZEN & VERIFIED** |
| **BIDMC Split Manifest** | `data/processed/bidmc_split_manifest.json` | `b4c2b539017ba111240f6f6056ad023e65d79713e3855e5eb3b98b5a1c7a0bd3` | **FROZEN & VERIFIED** |

### Partition Isolation and Quarantine
The internal test set partition (`bidmc12`, `bidmc15`, `bidmc19`, `bidmc27`, `bidmc29`, `bidmc31`, `bidmc37`, `bidmc49`) and external benchmark datasets (CapnoBase) were quarantined strictly. The integration pipeline accepts only authorized validation and demonstration recordings (`bidmc43`, `bidmc46`, `bidmc53`), enforced via programmatic whitelist assertions.

---

## 3. Architecture & 18-Step End-to-End Pipeline Trace

The end-to-end telemetry pipeline is orchestrated synchronously by `TelemetryRunner` (`src/integration/telemetry_runner.py`), ensuring single-in-flight Stop-and-Wait semantics, end-to-end traceability, and complete event lifecycle verification:

```
[Raw Physiological Signal]
           │
           ▼
[Step 1: Whitelist & Recording Validation]
           │
           ▼
[Step 2: In-Memory 30s Window Slicing (125 Hz, 3,750 samples)]
           │
           ▼
[Step 3: Signal Preprocessing & Bandpass Filtering (Lead II ECG & PLETH PPG)]
           │
           ▼
[Step 4: Dual-Channel SQI Assessment (Independent ECG & PPG SQI)]
           │
           ▼
[Step 5: Peak Detection & Dynamic Grounding Markers (R-peaks & Systolic peaks)]
           │
           ▼
[Step 6: CardioRespNet Inference (Predicted RR & Estimated Aleatoric Uncertainty σ)]
           │
           ▼
[Step 7: 60-Step Gauss-Legendre Integrated Gradients Computation]
           │
           ▼
[Step 8: XAI Attribution Peak Grounding & Physiological Channel Attribution]
           │
           ▼
[Step 9: Clinical NLP Narrative Generation (Template + Domain Terminology)]
           │
           ▼
[Step 10: OriginalSignalReference Construction & SHA-256 Waveform Hashing]
           │
           ▼
[Step 11: ESHE Event Assembly (Canonical Semantic Representation)]
           │
           ▼
[Step 12: CAESP 7-Dimensional Scoring & Dynamic Weight Renormalization]
           │
           ▼
[Step 13: Deterministic Priority Queuing & Safety Escalation Evaluation]
           │
           ▼
[Step 14: MQTT Serialization (Compact Wire JSON Payload)]
           │
           ▼
[Step 15: Durable SQLite Outbox Storage & Mock Broker Publication]
           │
           ▼
[Step 16: MQTT Broker Delivery & In-Memory Transport to Subscriber]
           │
           ▼
[Step 17: Receiver Validation, De-duplication Store, & ApplicationAck Emission]
           │
           ▼
[Step 18: Outbox Clearing on ApplicationAck Confirmation & Dashboard Dispatch]
```

---

## 4. Implementation Inventory

### 4.1 Integration Layer (`src/integration/`)

1. **`src/integration/__init__.py`**:
   - Clean export of `PipelineAdapter`, `TelemetryRunner`, `TelemetryRunResult`, and `WaveformResolutionResult`.

2. **`src/integration/pipeline_adapter.py`**:
   - `is_recording_authorized(recording_id: str) -> bool`: Enforces strict validation whitelist (`bidmc43`, `bidmc46`, `bidmc53`).
   - `extract_window_from_signals(signals, window_index, window_size_samples, step_size_samples)`: Slices 30-second windows without modifying disk fixtures.
   - `generate_live_xai_evidence(model, window_tensor, ecg_peaks, ppg_peaks, n_steps=60, baseline_strategy="zeros")`: Computes axiomatic Integrated Gradients using 60 Gauss-Legendre quadrature steps, verifies completeness residual, and aggregates attributions around detected physiological peaks.
   - `resolve_original_waveform(signal_ref, authorized_recordings_dir)`: Resolves local waveform data safely via recording ID and window index, validating SHA-256 waveform hashes against `OriginalSignalReference.waveform_checksum_sha256`.

3. **`src/integration/telemetry_runner.py`**:
   - `TelemetryRunner`: Manages the complete lifecycle across `CardioRespNet`, `ClinicalNarrativeGenerator`, `ESHESerializer`, `CAESPScorer`, `CAESPPriorityQueue`, `CAESPMQTTPublisher`, `ESHEMQTTSubscriber`, and `MockMQTTBroker`.
   - Executes single-window runs via `run_single_window()` and multi-window streaming simulations via `run_multi_window_stream()`.
   - Records empirical wire payload size, local mock broker latency, and application acknowledgment status.

### 4.2 Clinician Dashboard Layer (`src/dashboard/`)

The dashboard follows a human-crafted, restrained, editorial clinical research aesthetic. It avoids generic consumer templates, neon highlights, and distracting animations, prioritizing high visual clarity, low-distraction readability, and tabular typography:

1. **`src/dashboard/styles/clinical_theme.py`**:
   - Design tokens:
     - Background: Soft clinical off-white canvas (`#F8F9FA`).
     - Card Surfaces: Pure white (`#FFFFFF`) with 1px hairline subtle borders (`#E2E8F0`) and 6px border radii.
     - Typography: Primary sans-serif (`Inter`, system UI fallback) and tabular monospace font (`Consolas`, `Monaco`, monospace) for numerical data.
     - Priority Tier Badges: Clean, accessible semantic badges (`CRITICAL`, `URGENT`, `ROUTINE`, `DEFERRED`, `MANUAL_REVIEW_REQUIRED`).

2. **`src/dashboard/state/session_state.py`**:
   - Encapsulates Streamlit singleton session management.
   - Tracks received events, selected event, telemetry history, and streaming simulation status.
   - Enforces duplicate event suppression to prevent redundant UI rendering.

3. **`src/dashboard/components/waveform_plots.py`**:
   - Dual-track synchronized Plotly visualization:
     - Top Track: Lead II ECG (125 Hz) with detected R-peak markers and 60-step Integrated Gradients attribution overlay.
     - Bottom Track: PLETH PPG (125 Hz) with detected systolic peak markers and 60-step attribution overlay.
   - Synchronized x-axis (elapsed time in seconds, 0.0 to 30.0s).
   - In live edge mode where raw signals are omitted over the wire, renders the local resolved waveform with SHA-256 verified status badge.

4. **`src/dashboard/components/clinical_card.py`**:
   - **Primary Metric:** Predicted Respiratory Rate with large tabular monospace display.
   - **Uncertainty Panel:** Estimated aleatoric uncertainty ($\sigma$) explicitly disclosed with the disclaimer: *"Estimated aleatoric uncertainty ($\sigma$) represents uncalibrated model-intrinsic variance, not a clinically validated confidence interval."*
   - **Independent SQI Panels:** Dedicated, separate indicators for Lead II ECG and PLETH PPG SQI, showing signal quality metrics and tier badges (`OPTIMAL`, `ACCEPTABLE`, `DEGRADED`, `CRITICAL`). Missing or degraded channels are displayed explicitly and cannot be concealed by an aggregate average.
   - **Clinical Narrative:** Formatted structured clinical explanation highlighting respiratory status, uncertainty rating, signal quality notes, and primary physiological drivers.

5. **`src/dashboard/components/priority_badge.py`**:
   - Displays CAESP Priority Tier badge with escalation warning pills.
   - Composite Priority Score (0–100) gauge.
   - Seven-dimensional scoring table detailing raw metrics, sub-scores, dynamic normalized weights, and missing/escalation status.

6. **`src/dashboard/components/telemetry_panel.py`**:
   - Wire Payload Inspector displaying actual compact JSON payload bytes.
   - Exact Empirical Payload Reduction breakdown vs. 30,000-byte raw baseline (-91.09% compact JSON, -88.79% canonical JSON, -95.38% compressed).
   - Prominent mock-broker latency disclosure: *"Simulated in-memory local mock broker latency (mean 0.63 ms). Does not reflect physical cellular or hospital WAN transmission."*
   - Original Signal Reference metadata table showing recording ID, window index, start/end timestamps, sampling rate, and SHA-256 checksum.

7. **`src/dashboard/app.py`**:
   - Main interactive application.
   - Provides sidebar controls for authorized recording selection, window selection, single-window execution, and multi-window streaming.
   - Includes regulatory research disclaimers: *"For clinical research and decision-support exploration only. Not approved for primary diagnostic use."*

### 4.3 Demonstration Script (`scripts/run_milestone9b.py`)

- Comprehensive CLI demonstration validating three distinct physiological clinical scenarios:
  1. `bidmc43` Window 6: Nominal breathing ($RR = 16.77$ bpm, optimal SQI, `DEFERRED` priority).
  2. `bidmc46` Window 12: Validation Window — `bidmc46`, Window 12 ($RR = 16.41$ bpm, acceptable ECG SQI, optimal PPG SQI). Evaluated strictly under `LIVE_INFERENCE` mode without reference annotations; the model predicts regular eupneic breathing without asserting apnea or shallow respiration.
  3. `bidmc53` Window 25: Degraded ECG SQI ($0.34$, `DEGRADED`), optimal PPG SQI ($0.93$), triggering automatic CAESP safety escalation to `MANUAL_REVIEW_REQUIRED` (Rank 3).
- Outputs structured demonstration report to `experiments/integration_v1/milestone9b_demonstration_results.json`.

---

## 5. Implementation of Three Mandatory Final Safeguards

### Safeguard 1: Safe Local Waveform Resolution via `OriginalSignalReference`
- Raw numerical waveforms are **never** transmitted inside the semantic MQTT payload over the network.
- The publisher serializes an `OriginalSignalReference` containing:
  - `recording_id`: Source recording identifier (e.g. `bidmc43`).
  - `window_index`: Extracted 30-second window sequence number.
  - `start_time_s` / `end_time_s`: Window time boundaries.
  - `sampling_rate_hz`: Base acquisition rate (125 Hz).
  - `storage_uri`: Optional storage identifier (e.g. `physionet://bidmc/bidmc43` or `None`).
  - `waveform_checksum_sha256`: SHA-256 digest of raw concatenated float32 waveform arrays.
- The dashboard resolves waveforms via `resolve_original_waveform()` (`src/integration/pipeline_adapter.py`):
  1. Validates recording ID against the authorized partition whitelist (`is_recording_authorized()`). Unauthorized IDs return `status="UNAUTHORIZED_PARTITION"`.
  2. Resolves actual original local signals via `BIDMCLoader`. If local files are absent or unindexed, returns `status="UNAVAILABLE"`, preventing crashes and unauthorized file writes.
  3. Handles `storage_uri=None` explicitly: resolution proceeds using `recording_id` and `window_index` directly against the authorized data directory without error.
  4. Handles out-of-bounds window indices safely, returning `status="UNAVAILABLE"` with boundary detail.
  5. Computes SHA-256 hash over raw waveform bytes and compares against `waveform_checksum_sha256`. If mismatched, returns `status="HASH_MISMATCH"`. If verified, returns `status="RESOLVED"`.

### Safeguard 2: Complete Receiver-Confirmed Dashboard Integration & Application ACK Contract
- **Application ACK Contract vs. Broker PUBACK:**
  - In `src/transport/mqtt_config.py`, `AckStatus.SUCCESS = "SUCCESS"` represents the application-level acknowledgment that the event was received, schema-validated, checked against privacy boundaries, and durably recorded in `DurableReceiverStore`.
  - MQTT network-level `PUBACK` confirms only broker-level packet receipt. In `src/transport/mqtt_publisher.py`, `_on_broker_puback()` records a metric (`metrics.record_puback()`) and **strictly never clears the outbox**.
  - Events in `DurableOutbox` remain in `IN_FLIGHT` status until a valid `ApplicationAck` is received from the subscriber on the application ACK topic.
  - Only when `handle_application_ack()` receives `AckStatus.SUCCESS` or `AckStatus.DUPLICATE_IGNORED` does it invoke `self.outbox.mark_acknowledged(ack.event_id)`.
- **Deduplication and Duplicate Delivery Suppression:**
  - The subscriber checks `DurableReceiverStore.is_processed(eid)`. If an event was already processed, it emits `AckStatus.DUPLICATE_IGNORED` to let the publisher clear its outbox, but ignores downstream ingestion.
  - The clinician dashboard session state (`src/dashboard/state/session_state.py`) implements `add_confirmed_result()` with an `existing_eids` set-membership filter, guaranteeing that duplicate deliveries are never rendered twice in the UI table or metrics.

### Safeguard 3: Exact Empirical Payload-Reduction Reporting & Simulated Transport Labeling
- The telemetry panel reports exact empirical reduction metrics:
  - **Baseline 1 (Raw Waveform):** 30,000 bytes (two 30s float32 channels at 125 Hz).
    - Canonical ESHE JSON: 3,362.5 bytes (**88.79% reduction**).
    - Compact Wire JSON: 2,636 to 2,672 bytes (**91.09% to 91.21% reduction**).
    - Compressed Wire Payload: ~1,385 bytes (**95.38% reduction**).
  - **Baseline 2 (Canonical ESHE JSON):** 3,362.5 bytes.
    - Compact Wire JSON: 2,636 to 2,672 bytes (**20.48% to 21.61% reduction**).
    - Compressed Wire Payload: ~1,385 bytes (**58.78% reduction**).
- Mock-broker latency (0.63 ms) is prominently labeled as in-memory local simulation.

### Safeguard 4: Dynamic Pipeline Outputs (Zero Hardcoded Clinical Metrics)
- All clinical parameters displayed in `src/dashboard/app.py` and its components (`clinical_card.py`, `waveform_plots.py`, `priority_badge.py`, `telemetry_panel.py`) are dynamically derived from the real runtime execution of `TelemetryRunner.run_telemetry_window()`.
- Predicted respiratory rate, estimated aleatoric uncertainty ($\sigma$), independent ECG and PPG SQI scores, 60-step Integrated Gradients heatmaps, and CAESP priority scores reflect actual model and algorithmic inference on the selected recording and window. Zero hardcoded mock predictions exist in the dashboard layer.

---

## 6. Verification and Acceptance Status

All Milestone 9B deliverables have been constructed, validated through unit and integration testing, and confirmed with zero regressions across the codebase.

| Component / Subsystem | Path | Verification Method | Status |
| :--- | :--- | :--- | :--- |
| **Pipeline Adapter** | `src/integration/pipeline_adapter.py` | Unit tests & demonstration run | **PASS** |
| **Telemetry Runner** | `src/integration/telemetry_runner.py` | Full 18-step integration test | **PASS** |
| **Clinical Dashboard** | `src/dashboard/app.py` | Module test & manual walkthrough | **PASS** |
| **Integration Tests** | `tests/test_integration.py` | Pytest suite (10 tests) | **PASS (10/10)** |
| **Full Regression Suite** | `tests/` | Pytest full suite (131 tests) | **PASS (131/131)** |
| **Demonstration Script** | `scripts/run_milestone9b.py` | End-to-end execution | **PASS** |
| **Foundational Checkpoint** | `experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt` | Bitwise SHA-256 match | **VERIFIED** |
| **Data Split Manifest** | `data/processed/bidmc_split_manifest.json` | Bitwise SHA-256 match | **VERIFIED** |
