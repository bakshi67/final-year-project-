# Milestone 9A — End-to-End Integration Architecture and Clinician Dashboard Specification (Revised)

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 9A — End-to-End Integration Architecture and Interface Audit  
**Document Status:** Revised Design & Architecture Specification (Addressing Review Feedback)  
**Date:** 2026-11-21  

---

## 1. Executive Summary & Review Revisions

Milestone 9 unifies the complete scientific and engineering pipeline developed across Milestones 1 through 8 into a cohesive, interactive remote patient monitoring demonstration and a clinician-facing research dashboard:
$$\text{Physiological Signals} \xrightarrow{\text{Acquisition \& Preprocessing}} \text{CardioRespNet Inference} \xrightarrow{\text{Integrated Gradients (60 Steps)}} \text{Clinical NLP} \xrightarrow{\text{ESHE Event}} \text{CAESP Queue} \xrightarrow{\text{MQTT Transport}} \text{Receiver Confirmation} \xrightarrow{\text{Clinician Dashboard}}$$

### Key Revisions Applied from Expert Review:
1. **Preservation of 60 Gauss-Legendre Steps:** The Integrated Gradients configuration strictly adheres to the audited Milestone 4 specification ($m = 60$ quadrature steps, maximum observed residual $\le 0.000699$ bpm). The erroneous 50-step draft has been corrected.
2. **Scientifically Rigorous Output Labeling:** Model predictions are labeled as **Predicted Respiratory Rate** ($\hat{y} \in [4.0, 60.0]$ bpm) and **Estimated Aleatoric Uncertainty ($\sigma$)**. The parameter $\sigma$ represents uncalibrated aleatoric model variance derived from the heteroscedastic loss head and is **strictly prohibited from being labeled or presented as a clinically validated confidence interval**.
3. **Separate, Explicit Signal Quality Panels:** The proposed SQI radar chart has been removed. It is replaced by independent, dedicated indicator panels for ECG SQI and PPG SQI. Degraded or missing modalities remain distinctly visible and are never concealed by an aggregate composite score.
4. **Transparent Transport Scope Labeling:** All MQTT latency (mean 0.63 ms) and throughput measurements are prominently labeled as **Local In-Memory Mock-Broker / Simulated Transport Results**. Physical cellular, Wi-Fi, radio wake-up latencies, and TLS handshake delays are explicitly identified as outside the scope of local in-memory simulation.
5. **Exact Empirical Payload-Reduction Metrics:** Distinguishes the uncompressed continuous raw waveform baseline ($30,000$ B) from the Canonical ESHE JSON baseline ($3,362.5$ B), presenting exact empirical measurements from `experiments/mqtt_v1/`.
6. **Human-Crafted Clinical Visual Identity:** Retains an editorial, restrained healthcare design system with warm off-white canvases, crisp 1px borders, tabular monospace vitals, and clean diagnostic waveforms—strictly avoiding generic AI SaaS templates, neon glowing effects, and synthetic data placeholders.

---

## 2. End-to-End System Architecture & Data-Flow

### 2.1. Component Architecture Diagram

```mermaid
flowchart TD
    subgraph S1["1. Physiological Acquisition & Preprocessing"]
        A["BIDMC Dataset (125 Hz)"] --> B["BIDMCLoader"]
        B --> C["Zero-Phase Filtering (ECG & PPG)"]
        C --> D1["ECG SQI (Kurtosis, Skew, Rel. Power)"]
        C --> D2["PPG SQI (Perfusion, Skew, SNR)"]
        C --> E["30-Second Window Segmentation (3,750 Samples)"]
    end

    subgraph S2["2. Deep Learning & Explainability Engine"]
        E --> F["Frozen CardioRespNet (353,059 Params)"]
        F --> G["Predicted Respiratory Rate (bpm)"]
        F --> H["Estimated Aleatoric Uncertainty (sigma)"]
        E & F --> I["Captum Integrated Gradients (60 Gauss-Legendre Steps)"]
        I --> J["Physiological Grounding (R-Peaks & Systolic Peaks)"]
    end

    subgraph S3["3. Semantic Communication Synthesis"]
        G & H & D1 & D2 & J --> K["Clinical NLP Explanation Engine (v2.0.0)"]
        K --> L["Validated StructuredClinicalExplanation (LIVE_INFERENCE)"]
        L --> M["ESHE Builder (Explainable Semantic Health Event)"]
        M --> N["CAESP 7-Dimension Prioritization Scorer"]
        N --> O["Deterministic CAESP Queue (4-Key Sort)"]
    end

    subgraph S4["4. Reliable MQTT Telemetry Transport (Local Mock-Broker Simulation)"]
        O --> P["SQLite Durable Outbox (10k Cap)"]
        P --> Q["CAESPMQTTPublisher (Stop-and-Wait)"]
        Q -->|QoS 1 Local Wire Simulation| R["MockMQTTBroker (In-Memory Queue)"]
        R --> S["ESHEMQTTSubscriber"]
        S --> T["Durable SQLite Deduplication Store"]
        T -->|ApplicationAck| R
        R -->|ApplicationAck Confirmation| Q
        Q -->|Delete Acknowledged Event| P
    end

    subgraph S5["5. Clinician-Facing Research Dashboard"]
        S --> U["Receiver Confirmed Event Queue"]
        U --> V["Streamlit Telemetry Session State"]
        V --> W["Interactive Clinician Dashboard"]
        W --> X["Waveform & XAI Attribution Viewer"]
        W --> Y["Separate ECG / PPG SQI Panels"]
        W --> Z["Clinical Narrative & CAESP Priority Inspector"]
    end

    style S1 fill:#f8fafc,stroke:#94a3b8,stroke-width:1px
    style S2 fill:#f0fdf4,stroke:#86efac,stroke-width:1px
    style S3 fill:#fefce8,stroke:#fde047,stroke-width:1px
    style S4 fill:#eff6ff,stroke:#93c5fd,stroke-width:1px
    style S5 fill:#faf5ff,stroke:#d8b4fe,stroke-width:1px
```

### 2.2. End-to-End Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Clinician User
    participant Dash as Streamlit Dashboard
    participant Orchestrator as Telemetry Runner
    participant Model as CardioRespNet (Frozen)
    participant XAI as Integrated Gradients (60 Steps)
    participant NLP as Clinical NLP Engine
    participant ESHE as ESHE Builder & CAESP
    participant Pub as MQTT Publisher (Outbox)
    participant Broker as MockMQTTBroker (Simulated Transport)
    participant Sub as MQTT Subscriber (Receiver Store)

    Clinician->>Dash: Select recording (e.g. bidmc43) & window (w6)
    Dash->>Orchestrator: run_telemetry_window(rec_id, win_idx)
    Orchestrator->>Model: Forward pass [1, 1, 3750] (ECG & PPG)
    Model-->>Orchestrator: rr_pred (bpm), log_var (uncertainty)
    Orchestrator->>XAI: compute_integrated_gradients(n_steps=60)
    XAI-->>Orchestrator: attributions, peak grounding metrics
    Orchestrator->>NLP: generate_explanation(mode=LIVE_INFERENCE)
    NLP-->>Orchestrator: StructuredClinicalExplanation
    Orchestrator->>ESHE: build_eshe_event() & caesp_score()
    ESHE-->>Orchestrator: ESHEEvent + Priority Tier
    Orchestrator->>Pub: enqueue_event(eshe_event)
    Pub->>Broker: MQTT PUBLISH (QoS 1, /urgent or /telemetry)
    Broker-->>Pub: MQTT PUBACK (Broker Receipt)
    Broker->>Sub: MQTT MESSAGE Ingestion
    Sub->>Sub: Validate Schema, Privacy & Deduplicate
    Sub->>Broker: MQTT PUBLISH ApplicationAck(RECEIVED_AND_VALIDATED)
    Broker->>Pub: Deliver ApplicationAck
    Pub->>Pub: DELETE FROM outbox_events WHERE event_id = ?
    Sub-->>Orchestrator: Confirmed ESHEEvent + ApplicationAck
    Orchestrator-->>Dash: TelemetryRunResult (Confirmed Receiver State)
    Dash->>Clinician: Render Verified Waveforms, Separate SQI, NLP Narrative & Transport Audit
```

---

## 3. Exact 15-Step Pipeline Execution Trace

1. **Recording Selection:** Clinician or harness selects an authorized BIDMC record (`bidmc43` from Validation partition, MIMIC-II patient `s29125`).
2. **Signal Loading:** `BIDMCLoader.load_recording('bidmc43')` loads raw 125 Hz Lead II ECG and PLETH PPG. Impedance pneumography is quarantined.
3. **Preprocessing & Independent SQI:** Zero-phase Butterworth filtering (`filter_ecg`, `filter_ppg`) and independent quality indexing (`compute_ecg_sqi`, `compute_ppg_sqi`).
4. **Window Segmentation:** The 125 Hz continuous streams are segmented into standard 30-second temporal windows (3,750 samples per channel).
5. **Model Loading:** Frozen `CardioRespNet` checkpoint is loaded into PyTorch evaluation mode (`eval()`).
6. **Inference:** Forward pass produces predicted respiratory rate $\hat{y} \in [4.0, 60.0]$ bpm and estimated aleatoric uncertainty $\sigma = \exp(0.5 \times s)$.
7. **Integrated Gradients XAI (60 Steps):** Captum Integrated Gradients approximates path integrals across **60 Gauss-Legendre quadrature steps**. Physiological grounding measures attribution concentration inside $\pm 75$ ms ROIs around detected R-peaks and systolic peaks.
8. **Clinical NLP Explanation:** `ClinicalExplanationEngine.generate_explanation()` deterministically renders evidence-grounded paragraphs under `LIVE_INFERENCE` mode. Ground-truth reference annotations are strictly suppressed.
9. **ESHE Event Building:** `ESHEBuilder.from_clinical_explanation()` compiles a machine-readable `ESHEEvent`. Continuous raw waveforms are excluded; only `OriginalSignalReference` (URI and SHA-256 hash) is transmitted.
10. **CAESP Prioritization:** `CAESPScorer.score_event()` evaluates the 7 priority dimensions, applies dynamic weight renormalization, and assigns a transmission priority tier (`MANUAL_REVIEW_REQUIRED`, `HIGH`, `NORMAL`, `DEFERRED`).
11. **Durable Outbox Enqueue:** `CAESPMQTTPublisher.enqueue_event()` persists the prioritized event into the SQLite outbox with pseudonymized topic routing (`/eshe/v1/patient/pt_15be948db184/telemetry`).
12. **MQTT Publication:** `step_transmission()` extracts the highest-priority pending event and transmits it over MQTT with QoS 1 under a Stop-and-Wait single in-flight protocol.
13. **Receiver Validation:** `ESHEMQTTSubscriber` parses the payload, validates the Pydantic schema, verifies privacy compliance (no raw waveforms), and checks the SQLite deduplication store.
14. **Application ACK:** The receiver records the event in `processed_events` and publishes `ApplicationAck(RECEIVED_AND_VALIDATED)`. The publisher receives the ACK and removes the event from its outbox.
15. **Dashboard Presentation:** The confirmed receiver event is delivered to the dashboard session state and rendered across the interactive clinical interface.

---

## 4. Empirical Telemetry Bandwidth Reduction & Transport Scope

### 4.1. Exact Benchmark Values from Milestone 8 (`experiments/mqtt_v1/`)

The table below presents the exact empirical payload sizes across the 11 canonical benchmark events:

| Telemetry Representation | Mean Payload (Bytes) | Range (Bytes) | Reduction vs. Raw Waveform Baseline ($30,000$ B) | Reduction vs. Canonical ESHE JSON Baseline ($3,362.5$ B) |
| :--- | :---: | :---: | :---: | :---: |
| **Uncompressed Raw Waveforms** (Baseline 1) | **30,000.0** | 30,000 – 30,000 | **0.00%** (Reference) | N/A |
| **Canonical ESHE JSON** (Baseline 2) | **3,362.5** | 3,218 – 3,514 | **$-88.79\%$** | **0.00%** (Reference) |
| **Compact ESHE JSON** (Default Transport) | **2,673.9** | 2,530 – 2,826 | **$-91.09\%$** | **$-20.48\%$** |
| **Compressed Binary Bytes** (zlib Level 9) | **1,386.0** | 1,324 – 1,448 | **$-95.38\%$** | **$-58.78\%$** |

*Baseline Formulations:*
- **Baseline 1 (Raw Waveforms):** $30\text{ seconds} \times 125\text{ Hz} \times 2\text{ channels} \times 4\text{ bytes (float32)} = 30,000\text{ bytes}$.
- **Baseline 2 (Canonical ESHE JSON):** Standard indented/unshortened JSON representation of the full explainable semantic health event ($3,362.5\text{ bytes}$).

### 4.2. Explicit Mock-Broker / Simulated Transport Scope Notice

> [!IMPORTANT]
> **SIMULATED TRANSPORT DISCLOSURE:**
> Ingestion latencies (mean: 0.63 ms, P95: 6.96 ms) and delivery success rates (100% under 15% chaos drop injection) are measured using an **in-memory thread-synchronized mock broker (`MockMQTTBroker`)**.
> These benchmarks validate protocol state transitions, outbox durability, and deduplication idempotency. They **do not represent physical cellular (NB-IoT/LTE-M) or hospital Wi-Fi network performance**, which incur physical radio wake-up delays, variable internet RTTs (20–150 ms), and TLS 1.3 handshake overhead.

---

## 5. Clinician UI/UX Visual Identity & Design System

### 5.1. Design Philosophy
The clinician dashboard is engineered with the visual restraint and understated authority of a high-end diagnostic medical workstation. It avoids all generic AI SaaS dashboard templates, neon color schemes, glowing drop shadows, and synthetic decorative elements.

### 5.2. Design System Tokens

```
================================================================================
CLINICAL UI TOKENS (EDITORIAL & SCIENTIFIC RESEARCH SPECIFICATION)
================================================================================

SURFACES & BACKGROUNDS:
- Canvas Background:         #F8F9FA  (Soft clinical off-white)
- Card / Panel Surface:      #FFFFFF  (Pure crisp white)
- Inset / Well Surface:      #F1F5F9  (Cool slate tint for data tables)
- Hairline Borders:          1px solid #E2E8F0 (Subtle structural separation)

TYPOGRAPHY & NUMERICS:
- Primary Text:              #0F172A  (Deep slate navy, high contrast)
- Secondary Text:            #475569  (Neutral slate for labels & units)
- Tabular Monospace:         SF Mono, Fira Code, Consolas (Strictly for vitals)

CLINICAL & SENSOR ACCENTS:
- ECG Lead II Waveform:      #1E293B  (Deep slate black-navy on light grid)
- PLETH PPG Waveform:        #0284C7  (Clinical cyan-blue on light grid)
- XAI Attribution Overlay:   #F59E0B  (Translucent warm amber highlight)
- Optimal Signal Quality:    #0D9488  (Subdued surgical teal)
- Degraded Signal Quality:   #D97706  (Deep amber)
- Unusable / Missing Sensor: #DC2626  (Clinical crimson)
- Manual Review Escalation:  #DC2626  (Clinical crimson badge)
- Routine Monitoring:        #0D9488  (Subdued surgical teal badge)

GEOMETRY & ELEVATION:
- Card Corner Radius:        6px      (Crisp, architectural, professional)
- Elevation Shadows:         0 1px 3px rgba(0, 0, 0, 0.05) (Subtle depth)
================================================================================
```

### 5.3. Dashboard Wireframe Layout Proposal

```
+----------------------------------------------------------------------------------------------------+
|  CARDIORESPNET CLINICAL RESEARCH TELEMETRY MONITOR             [TRANSPORT: LOCAL MOCK-BROKER SIM] |
|  Exploratory Semantic Health Event (ESHE) & Prioritization (CAESP) Prototype                      |
+----------------------------------------------------------------------------------------------------+
|  PATIENT & WINDOW SELECTION                                                                        |
|  Record: [ bidmc43 (pt_15be948db184) v ]   Window: [ 06 (01:30 - 02:00) v ]   [ RUN TELEMETRY ]    |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  LEFT PANEL: PHYSIOLOGICAL OBSERVATION (60%)           RIGHT PANEL: SEMANTIC INTELLIGENCE (40%)    |
|                                                                                                    |
|  +-- Lead II ECG Waveform (125 Hz) ---------------+   +-- Predicted Respiratory Rate -------------+
|  | [Plot: 30s Lead II ECG with detected R-peaks]   |   |   16.2  BPM   |  Range: [4.0, 60.0] bpm    |
|  | [XAI Gradient Attribution (60 steps) underlay] |   +-------------------------------------------+
|  +------------------------------------------------+   +-- Estimated Aleatoric Uncertainty (sigma)-+
|                                                       |   sigma = 1.35 bpm  (LOW UNCERTAINTY TIER) |
|  +-- PLETH PPG Waveform (125 Hz) -----------------+   |   *Uncalibrated model variance (not CI)*   |
|  | [Plot: 30s PLETH PPG with systolic peaks]      |   +-------------------------------------------+
|  | [XAI Gradient Attribution (60 steps) underlay] |   +-- CAESP Prioritization Status ------------+
|  +------------------------------------------------+   |   PRIORITY TIER: ROUTINE_MONITORING (1)   |
|                                                       |   Priority Score: 28.4 / 100              |
|  +-- Independent Signal Quality Indicators (SQI) -+   +-------------------------------------------+
|  | [ECG SQI Panel]             [PPG SQI Panel]    |   +-- Clinical NLP Narrative -----------------+
|  | Score: 0.94 (OPTIMAL)       Score: 0.88(OPTIMAL)|   | "The model estimated a continuous RR...    |
|  | Status: NORMAL              Status: NORMAL     |   |  Attribution concentrated 2.14x around...  |
|  +------------------------------------------------+   |  Aleatoric uncertainty remains low..."    |
+----------------------------------------------------------------------------------------------------+
|  BOTTOM SECTION: WIRE TELEMETRY & AUDIT VERIFICATION (100%)                                         |
|  - Payload Size: 2,674 B (Compact JSON) | Bandwidth Reduction: -91.1% vs. 30,000 B Raw Waveforms   |
|  - Transport Mode: In-Memory Mock-Broker Simulation | Ingestion Latency: 0.63 ms                    |
|  - Lifecycle: STORED -> PUBLISHED (QoS 1) -> BROKER PUBACK -> APPLICATION ACK CONFIRMED            |
+----------------------------------------------------------------------------------------------------+
|  DISCLAIMER: CardioRespNet is an exploratory research prototype. Not for medical diagnosis or triage. |
+----------------------------------------------------------------------------------------------------+
```

---

## 6. Proposed New Files & Directory Structure for Milestone 9

```
src/
├── integration/
│   ├── __init__.py                  # Integration package export
│   ├── pipeline_adapter.py          # In-memory window extractor & 60-step dynamic XAI aggregator
│   └── telemetry_runner.py          # Synchronous 15-step orchestrator with verified application ACK
└── dashboard/
    ├── __init__.py                  # Dashboard package export
    ├── app.py                       # Main Streamlit application entrypoint
    ├── components/
    │   ├── __init__.py
    │   ├── waveform_plots.py        # High-performance Plotly ECG/PPG & 60-step XAI heatmaps
    │   ├── clinical_card.py         # Editorial cards for vitals, uncalibrated sigma, and narrative
    │   ├── sqi_panel.py             # Separate, non-concealing ECG & PPG quality indicators
    │   ├── priority_badge.py        # CAESP priority tier badges & 7-dimension breakdown
    │   └── telemetry_panel.py       # Wire payload inspector & mock-broker ACK timeline
    ├── styles/
    │   └── clinical_theme.py        # CSS tokens, typography, and crisp clinical styling
    └── state/
        └── session_state.py         # Streamlit state manager for receiver confirmed events
tests/
└── test_integration.py              # End-to-end integration and adapter regression tests
```

---

## 7. Implementation Order for Milestone 9B

1. **Phase 1: Integration Adapters (`src/integration/`)**
   - Implement `pipeline_adapter.py` (in-memory segmentation, 60-step Gauss-Legendre XAI grounding).
   - Implement `telemetry_runner.py` (complete synchronous 15-step execution with verified application ACK).
   - Author integration tests (`tests/test_integration.py`) verifying 100% pipeline execution without UI.
2. **Phase 2: Visual Styling & Component Library (`src/dashboard/`)**
   - Implement `clinical_theme.py` adhering strictly to the editorial design tokens.
   - Implement `waveform_plots.py` with Plotly dual-track waveforms and peak markers.
   - Implement `sqi_panel.py` with separate, prominent ECG and PPG quality indicators.
   - Implement `clinical_card.py`, `priority_badge.py`, and `telemetry_panel.py`.
3. **Phase 3: Streamlit Application Assembly (`src/dashboard/app.py`)**
   - Wire UI controls to `TelemetryRunner`.
   - Ensure the UI displays only receiver-confirmed events via `ApplicationAck`.
   - Incorporate prominent mock-broker simulation disclosures and clinical research disclaimers.
4. **Phase 4: Full Regression & Audit**
   - Execute complete test suite (`pytest tests/ -v`, verifying 121+ tests passing).
   - Verify zero modification of model checkpoint (`best_checkpoint.pt`) or patient manifests.
