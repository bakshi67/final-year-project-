# MILESTONE 9B — CLINICIAN RESEARCH DASHBOARD USER GUIDE

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 9B (End-to-End Integration and Clinician Dashboard Implementation)  
**Target Audience:** Clinical Researchers, Biostatisticians, and System Evaluators  
**Date:** November 2026  

---

## 1. Introduction and Clinical Purpose

The **CardioResp Semantic RPM Research Dashboard** provides an interactive, human-centered decision-support interface for evaluating semantic communication in remote physiological monitoring. 

Instead of streaming bandwidth-intensive, uninterpreted raw physiological waveforms across constrained telecommunication channels, the edge system executes deep learning inference (`CardioRespNet`), axiomatic explainability (60-step Integrated Gradients), clinical NLP narrative generation, and confidence-aware prioritization (CAESP), transmitting only compact semantic events over MQTT.

The dashboard reconstructs the clinical narrative, displays model predictions alongside uncalibrated aleatoric uncertainty ($\sigma$), visualizes attribution heatmaps, presents independent signal quality indicators, and allows on-demand resolution of local physiological waveforms for audit and review.

> [!IMPORTANT]
> **REGULATORY AND SAFETY RESEARCH DISCLAIMER**  
> This software is an exploratory research and decision-support prototype. It is **not** approved as a medical device (SaMD) by the FDA, EMA, or other regulatory authorities and is **not** certified for primary diagnostic use, acute patient triage, or life-critical monitoring. Predicted parameters and uncertainty estimates must be evaluated by qualified clinicians alongside primary diagnostic instruments.

---

## 2. Quickstart Instructions

### 2.1 Prerequisites
- Windows 10/11 (or compatible Linux/macOS environment)
- Python 3.12+ with virtual environment initialized at `.venv`

### 2.2 Launching the Clinician Dashboard
Open PowerShell or your preferred terminal in the project root directory (`C:\Users\ARGHA\Downloads\Final year project`):

```powershell
# Activate the virtual environment
.venv\Scripts\Activate.ps1

# Launch the interactive Streamlit dashboard
streamlit run src/dashboard/app.py
```

Streamlit will automatically open the dashboard in your default browser at `http://localhost:8501`.

### 2.3 Running the Standalone CLI Demonstration
To execute the end-to-end integration pipeline non-interactively and verify the 18-step telemetry lifecycle across all three clinical scenarios:

```powershell
.venv\Scripts\python.exe scripts/run_milestone9b.py
```

The script will output progress logs to the console and serialize a structured validation report to:
`experiments/integration_v1/milestone9b_demonstration_results.json`

---

## 3. Dashboard Interface Tour

The dashboard is structured into an intuitive clinical decision-support layout built upon soft off-white canvas styling (`#F8F9FA`), clean white card surfaces, subtle hairline borders (`#E2E8F0`), and clear tabular monospace numerals.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CARDIORESP CLINICAL DASHBOARD                      │
├─────────────────┬───────────────────────────────────────────────────────────┤
│ SIDEBAR         │ TOP SECTION: PRIMARY METRIC & CLINICAL EXPLANATION        │
│                 │ ┌─────────────────────────┐ ┌───────────────────────────┐ │
│ • Authorized    │ │ Predicted Resp Rate     │ │ Clinical Narrative Card   │ │
│   Recording     │ │  16.77 bpm              │ │ Status: Eupneic breathing │ │
│ • Window Index  │ │ σ = 1.48 bpm (Low)      │ │ ECG SQI: Optimal (0.98)   │ │
│ • Run Single    │ │ ECG SQI    PPG SQI      │ │ PPG SQI: Optimal (0.97)   │ │
│ • Multi-Stream  │ │ [OPTIMAL]  [OPTIMAL]    │ │ Attrib: ECG (54%), PPG... │ │
│                 │ └─────────────────────────┘ └───────────────────────────┘ │
│                 ├───────────────────────────────────────────────────────────┤
│                 │ MIDDLE SECTION: CAESP PRIORITIZATION & 7D SCORING         │
│                 │ ┌───────────────────────────────────────────────────────┐ │
│                 │ │ Priority Tier: [DEFERRED]   Composite Score: 7.66/100 │ │
│                 │ │ 7-Dimension Breakdown (d_sev, d_unc, d_sqi, etc.)     │ │
│                 │ └───────────────────────────────────────────────────────┘ │
│                 ├───────────────────────────────────────────────────────────┤
│                 │ BOTTOM SECTION: SYNCHRONIZED WAVEFORMS & WIRE TELEMETRY   │
│                 │ ┌───────────────────────────────────────────────────────┐ │
│                 │ │ Lead II ECG + R-peaks + 60-Step Attribution Heatmap   │ │
│                 │ │ PLETH PPG   + Peaks   + 60-Step Attribution Heatmap   │ │
│                 │ ├───────────────────────────────────────────────────────┤ │
│                 │ │ Wire Telemetry Inspector: -91.2% Bandwidth Savings    │ │
│                 │ │ Local Waveform Reference: SHA-256 Verified            │ │
│                 │ └───────────────────────────────────────────────────────┘ │
└─────────────────┴───────────────────────────────────────────────────────────┘
```

### 3.1 Sidebar Controls

1. **Authorized Recording Selector:**  
   Choose between pre-approved validation recordings:
   - `bidmc43`: Nominal regular respiration benchmark.
   - `bidmc46`: Validation window — Window 12 (180s–210s).
   - `bidmc53`: Degraded sensor quality scenario (escalation benchmark).
   *(Note: Quarantined test partition recordings like `bidmc12` are rejected automatically to preserve benchmarking integrity.)*

2. **Window Selection:**  
   Specify the 30-second window index (e.g. `w6` [90s–120s], `w12` [180s–210s], `w25` [375s–405s]).

3. **Execution Controls:**  
   - **Run Single Window:** Executes the full 18-step pipeline for the selected window and immediately renders the received, receiver-acknowledged event.
   - **Stream Multi-Window Sequence:** Simulates continuous real-time telemetry over consecutive 30-second physiological epochs.

---

## 4. Visual Components & Interpretation Guide

### 4.1 Primary Metric & Uncertainty Card
- **Predicted Respiratory Rate:** Displays the model's central estimate in breaths per minute (bpm).
- **Aleatoric Uncertainty ($\sigma$):** Reflects data-dependent observation noise estimated by CardioRespNet's Gaussian negative log-likelihood head.
  - Tier `LOW`: $\sigma < 2.0$ bpm (stable prediction).
  - Tier `MODERATE`: $2.0 \le \sigma \le 3.5$ bpm.
  - Tier `HIGH`: $\sigma > 3.5$ bpm (substantial observation noise or physiological irregularity).
- **Disclaimer:** The interface explicitly notes: *"Estimated aleatoric uncertainty ($\sigma$) represents uncalibrated model-intrinsic variance, not a clinically validated confidence interval."*

### 4.2 Independent Signal Quality Panels (ECG & PPG SQI)
The dashboard provides **two independent, un-averaged SQI indicators**:
- **Lead II ECG SQI:** Evaluates R-peak sharpness, QRS morphology, and baseline drift.
- **PLETH PPG SQI:** Evaluates pulsatile amplitude, perfusion index, and clipping.
- **Tiers:** `OPTIMAL` ($\ge 0.8$), `ACCEPTABLE` ($0.5–0.8$), `DEGRADED` ($0.3–0.5$), `CRITICAL` ($< 0.3$).
- *Why Separate Panels?* In multimodal monitoring, an optimal PPG signal must never mask a corrupted ECG signal. If ECG SQI drops to `DEGRADED` (e.g., `bidmc53` w25: ECG SQI = 0.34, PPG SQI = 0.93), the ECG panel clearly indicates `DEGRADED` and immediately triggers safety escalation to `MANUAL_REVIEW_REQUIRED`.

### 4.3 Synchronized Waveform & XAI Attribution Heatmaps
- **Top Track:** Filtered Lead II ECG (0.5–40 Hz) with detected R-peaks marked by red circular markers and the 60-step Integrated Gradients attribution overlay.
- **Bottom Track:** Filtered PLETH PPG (0.5–8.0 Hz) with systolic peak markers and attribution overlay.
- **XAI Heatmap Interpretation:**  
  Warmer colors (yellow/orange/red) indicate regions of the physiological waveform that contributed most heavily toward the predicted respiratory rate. In healthy regular breathing, attributions concentrate around respiratory sinus arrhythmia (RSA) shifts in ECG R-R intervals and baseline modulation in the PPG plethysmogram.

### 4.4 CAESP Prioritization & Seven-Dimensional Scoring
The CAESP panel displays the deterministic priority tier and the composite priority score (0–100):
- **Tiers:**
  - `CRITICAL` (Rank 4): Severe physiological deterioration requiring immediate intervention.
  - `MANUAL_REVIEW_REQUIRED` (Rank 3): Sensor degradation, high uncertainty, or safety review flags.
  - `URGENT` (Rank 2): Moderate clinical concern.
  - `ROUTINE` (Rank 1): Stable parameters within normal limits.
  - `DEFERRED` (Rank 0): Highly stable parameters with minimal change.
- **Seven-Dimensional Scoring Table:**
  1. $d_{\text{sev}}$: Physiological severity (deviation from normal eupneic respiratory rate).
  2. $d_{\text{unc}}$: Predicted uncertainty ($\sigma$).
  3. $d_{\text{sqi}}$: Combined signal quality impairment.
  4. $d_{\text{trend}}$: Short-term rate-of-change trend.
  5. $d_{\text{novel}}$: Out-of-distribution (OOD) novelty.
  6. $d_{\text{div}}$: Multimodal explanation divergence.
  7. $d_{\text{age}}$: Queue age and latency penalty.
- *Dynamic Weight Renormalization:* If any dimension is missing or unavailable, its weight is automatically redistributed across available dimensions.

### 4.5 Wire Telemetry Inspector & Safeguards Panel
- **Payload Compression Breakdown:**
  - **Raw Waveform Baseline:** 30,000 bytes (two 30s float32 channels at 125 Hz).
  - **Canonical ESHE JSON:** ~3,362 bytes (-88.8% reduction).
  - **Compact Wire JSON:** ~2,650 bytes (**-91.2% bandwidth reduction**).
  - **Gzip-Compressed Wire JSON:** ~1,385 bytes (-95.4% reduction).
- **Transport Latency Disclosure:** The dashboard explicitly identifies the local mock-broker latency (mean 0.63 ms) as an **in-memory local simulation**, noting that physical WAN transmission over LTE/5G introduces variable network delay.
- **Safe Waveform Resolution:**
  - Displays `OriginalSignalReference` metadata (recording ID, window index, sampling rate).
  - Displays the cryptographic SHA-256 waveform hash badge: `SHA-256 MATCHED & VERIFIED`.

---

## 5. Troubleshooting and FAQ

**Q: Why does the dashboard show "Raw waveform not stored locally"?**  
A: Raw waveforms are never transmitted across the semantic MQTT link. If the dashboard is executed on a remote workstation where the local BIDMC data files are not present in `data/raw/bidmc/`, the semantic event is preserved and rendered completely, while the waveform viewer indicates that raw signals are not indexed locally.

**Q: Can I load recordings outside the authorized whitelist?**  
A: No. The integration adapter enforces a strict security whitelist (`bidmc43`, `bidmc46`, `bidmc53`). Unauthorized recordings and the quarantined test set partition are blocked by runtime assertion to prevent data leakage and preserve benchmark isolation.

**Q: How do I clear the local demo session state?**  
A: Click the "Clear Session / Reset Queue" button in the dashboard sidebar, or refresh your browser tab (`Ctrl+F5`).
