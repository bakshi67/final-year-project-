# Diagnostic Report: Constant BIDMC Respiratory and CAESP Metrics

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Date:** November 21, 2026  
**Auditor / Diagnostic Investigator:** Deep Learning & Clinical NLP Research Engineering Team  
**Scope:** Root-Cause Analysis of Identical Dashboard Values across BIDMC Recording Selections (`16.8 BPM`, `1.48 BPM`, `7.7/100`, `DEFERRED`, `Queue Rank 0`).

---

## 1. Executive Summary

This diagnostic investigated why the clinical research dashboard displayed invariant metrics:
- **Predicted Respiratory Rate:** `16.8 BPM`
- **Estimated Aleatoric Uncertainty ($\sigma$):** `1.48 BPM`
- **CAESP Composite Score:** `7.7 / 100`
- **Priority Tier:** `DEFERRED`
- **Queue Rank:** `0`

### Confirmed Diagnostic Conclusions:
1. **Model inference is genuinely recording-specific and window-specific:** When executed, `CardioRespNet` ingests the distinct 3,750-sample physical waveforms of each recording and produces recording-dependent numerical predictions (`16.7604 BPM` for `bidmc02`, `16.7683 BPM` for `bidmc43`, `16.4274 BPM` for `bidmc52`). No values are hardcoded or statically mocked.
2. **CAESP scoring is genuinely recording-specific and window-specific:** The CAESP engine calculates distinct unrounded priority scores for each recording based on independent per-channel SQI and uncertainty (`11.47 / 100` for `bidmc02`, `7.57 / 100` for `bidmc43`, `12.47 / 100` for `bidmc52`).
3. **Primary Root Cause (UI Reactive Execution Lifecycle):** In `src/dashboard/app.py`, selecting an item in the `st.selectbox` dropdown (`selected_rec`) reruns Streamlit script execution, but does **not** trigger `if st.button("Run Telemetry"):`. The pipeline execution is nested exclusively inside the button block. Consequently, when a user changes the recording selector without clicking the "Run Telemetry" button, the dashboard **does not re-execute inference** and continues displaying the stale cached result stored in `st.session_state.current_result` (which held `bidmc43` Window 4, where $\text{RR} = 16.77 \approx 16.8\text{ BPM}$, $\sigma = 1.48\text{ BPM}$, $\text{CAESP} = 7.74 \approx 7.7 / 100$).
4. **Secondary Contributing Factor (Model Training Convergence & Formulaic Clamping):** Even when executed on different nominal recordings, the frozen `CardioRespNet` checkpoint predicts close to the BIDMC population mean ($\sim 16.4 - 16.8\text{ BPM}$), which under $1$-decimal display formatting renders as `16.8 BPM`. Furthermore, in `CAESPScorer`, the respiratory severity formula $d_{\text{sev}} = \min(1.0, \max(0.10, |y - 16.0| / 14.0))$ clamps all values between $14.6\text{ BPM}$ and $17.4\text{ BPM}$ to the exact lower bound of $0.1000$.

---

## 2. End-to-End Data Flow Trace

The complete end-to-end telemetry pipeline was traced from user interaction to pixel display:

```
[User Interaction: st.selectbox / st.number_input]
       │
       ├───> Selectbox Change triggers Streamlit page rerun
       │        └── CRITICAL DEFECT: st.button("Run Telemetry") evaluates to FALSE!
       │        └── runner.run_telemetry_window() is NOT called on selectbox change!
       │        └── st.session_state.current_result remains STALE (previous window retained)
       │
[Manual Trigger: User clicks "Run Telemetry" button]
       │
       ▼ (Line 115, src/dashboard/app.py)
1. Whitelist Verification: is_recording_authorized(rec_id)
       │  Location: src/integration/pipeline_adapter.py (lines 57-71)
       │  Outcome: Confirms recording is in Train (37) or Validation (8).
       ▼
2. Raw Waveform Ingestion: BIDMCLoader.load_recording(rec_id)
       │  Location: src/acquisition/bidmc_loader.py (lines 62-120)
       │  Outcome: Loads physical WFDB signals (Lead II ECG & PLETH PPG at 125 Hz).
       ▼
3. Zero-Phase Butterworth Filtering: filter_ecg, filter_ppg
       │  Location: src/signal_processing/filtering.py (lines 35-95)
       │  Outcome: Zero-phase bandpass filtering (0.5–40 Hz ECG, 0.5–8.0 Hz PPG).
       ▼
4. 30s Window Extraction: extract_window_from_signals
       │  Location: src/integration/pipeline_adapter.py (lines 73-100)
       │  Outcome: Exactly 3,750 samples per channel extracted at offset = window_index * 1875.
       ▼
5. Independent SQI Computation: compute_ecg_sqi, compute_ppg_sqi
       │  Location: src/signal_processing/sqi.py
       │  Outcome: Evaluates kurtosis, QRS Welch power, PPG skewness, zero-crossing rhythmicity.
       ▼
6. Model Inference: CardioRespNet.forward(ecg_tensor, ppg_tensor)
       │  Location: src/models/multimodal_rr_net.py (lines 199-247)
       │  Outcome:
       │    - raw_rr = rr_head(pooled)
       │    - rr_pred = 4.0 + 56.0 * torch.sigmoid(raw_rr)  -> Window-specific float
       │    - log_var = uncertainty_head(pooled)            -> Window-specific float
       ▼
7. Aleatoric Uncertainty Calculation:
       │  Location: src/integration/telemetry_runner.py (lines 252-255)
       │  Outcome: sigma = exp(0.5 * np.clip(log_var, -4.0, 4.0))
       ▼
8. 60-Step Integrated Gradients: generate_live_xai_evidence
       │  Location: src/integration/pipeline_adapter.py (lines 160-220)
       │  Outcome: Dynamic Gauss-Legendre quadrature sensitivity maps.
       ▼
9. Clinical NLP Generation: ClinicalExplanationEngine.generate_live_explanation
       │  Location: src/clinical_nlp/explanation_generator.py (lines 130-210)
       │  Outcome: Structured text explanation referencing window bounds and recording ID.
       ▼
10. ESHE Event Creation: ESHEBuilder.from_clinical_explanation
       │  Location: src/semantic_communication/eshe_builder.py
       │  Outcome: Strict Pydantic ESHEEvent with zero raw waveforms and zero reference targets.
       ▼
11. CAESP Prioritization: CAESPScorer.score_event(event, baseline_rr=None)
       │  Location: src/semantic_communication/caesp_scorer.py (lines 102-312)
       │  Outcome: Evaluates 7 dimensions, performs dynamic renormalization, assigns priority tier.
       ▼
12. Reliable MQTT Transport & Lifecycle:
       │  Location: src/transport/mqtt_publisher.py, mqtt_subscriber.py
       │  Outcome: Outbox enqueue -> Publish -> PUBACK -> App ACK (RECEIVED_AND_VALIDATED) -> Outbox cleared.
       ▼
13. Session State Update: add_confirmed_result(res)
       │  Location: src/dashboard/state/session_state.py (lines 51-61)
       │  Outcome: Sets st.session_state.current_result = result.
       ▼
14. Dashboard Rendering:
       Location: src/dashboard/components/clinical_card.py, priority_badge.py
       Outcome: Formats numbers onto UI cards:
         - Predicted RR: f"{res.predicted_rr_bpm:.1f} BPM"
         - Uncertainty: f"{res.estimated_aleatoric_uncertainty_sigma:.2f} bpm"
         - CAESP Score: f"{c_res.composite_score:.1f} / 100"
```

---

## 3. Required Multi-Recording Comparison

Three authorized BIDMC development recordings were evaluated using the identical window policy (**Window Index 0**, representing the first 30 seconds: 0.0s to 30.0s).

### Comparison Matrix:

| # | Diagnostic Dimension / Metric | Case 1: `bidmc02` (Validation) | Case 2: `bidmc43` (Validation) | Case 3: `bidmc52` (Train) |
|:---:|:---|:---:|:---:|:---:|
| **1** | **Recording ID and Window ID** | `bidmc02`, Window `0` | `bidmc43`, Window `0` | `bidmc52`, Window `0` |
| **2** | **Actual Model-Predicted RR** | **`16.7604 BPM`** | **`16.7683 BPM`** | **`16.4274 BPM`** |
| | *UI Rendered RR (`.1f`)* | *`16.8 BPM`* | *`16.8 BPM`* | *`16.4 BPM`* |
| **3** | **Actual Aleatoric Uncertainty ($\sigma$)** | **`1.4807 BPM`** | **`1.4797 BPM`** | **`1.5211 BPM`** |
| | *UI Rendered $\sigma$ (`.2f`)* | *`1.48 bpm`* | *`1.48 bpm`* | *`1.52 bpm`* |
| **4** | **RR Deviation Input ($d_{\text{sev}}$)** | `0.1000` (clamped) | `0.1000` (clamped) | `0.1000` (clamped) |
| **5** | **OOD Input ($d_{\text{ood}}$)** | `0.0000` | `0.0000` | `0.0000` |
| **6** | **ECG SQI** | `0.6971` (`ACCEPTABLE`) | `0.9820` (`OPTIMAL`) | `0.9260` (`OPTIMAL`) |
| **7** | **PPG SQI** | `0.9351` (`OPTIMAL`) | `0.9746` (`OPTIMAL`) | `0.6489` (`ACCEPTABLE`) |
| **8** | **Uncertainty Input ($d_{\text{unc}}$)** | `0.2400` | `0.2400` | `0.2600` |
| **9** | **Baseline Deviation ($d_{\text{base}}$)** | `None` (`UNAVAILABLE`) | `None` (`UNAVAILABLE`) | `None` (`UNAVAILABLE`) |
| **10** | **ECG–PPG Quality Divergence ($d_{\text{mqd}}$)** | `0.2381` | `0.0074` | `0.2771` |
| **11** | **Evidence Completeness ($d_{\text{comp}}$)** | `0.0000` | `0.0000` | `0.0000` |
| **12** | **Normalized 7D Contributions** | | | |
| | • `SEVERITY` ($d_{\text{sev}}$) | `0.1000` | `0.1000` | `0.1000` |
| | • `OOD_STATUS` ($d_{\text{ood}}$) | `0.0000` | `0.0000` | `0.0000` |
| | • `SIGNAL_QUALITY_URGENCY` ($d_{\text{sqi}}$) | `0.1839` | `0.0217` | `0.2125` |
| | • `UNCERTAINTY` ($d_{\text{unc}}$) | `0.2400` | `0.2400` | `0.2600` |
| | • `BASELINE` ($d_{\text{base}}$) | `None` | `None` | `None` |
| | • `MULTIMODAL_QUALITY_DIVERGENCE` ($d_{\text{mqd}}$) | `0.2381` | `0.0074` | `0.2771` |
| | • `EVIDENCE_COMPLETENESS` ($d_{\text{comp}}$) | `0.0000` | `0.0000` | `0.0000` |
| **13** | **Effective Weights (Renormalized)** | | | |
| | • `SEVERITY` ($w_{\text{eff}}$) | `0.326087` ($0.30 / 0.92$) | `0.326087` ($0.30 / 0.92$) | `0.326087` ($0.30 / 0.92$) |
| | • `OOD_STATUS` ($w_{\text{eff}}$) | `0.217391` ($0.20 / 0.92$) | `0.217391` ($0.20 / 0.92$) | `0.217391` ($0.20 / 0.92$) |
| | • `SIGNAL_QUALITY_URGENCY` ($w_{\text{eff}}$) | `0.163043` ($0.15 / 0.92$) | `0.163043` ($0.15 / 0.92$) | `0.163043` ($0.15 / 0.92$) |
| | • `UNCERTAINTY` ($w_{\text{eff}}$) | `0.163043` ($0.15 / 0.92$) | `0.163043` ($0.15 / 0.92$) | `0.163043` ($0.15 / 0.92$) |
| | • `MULTIMODAL_QUALITY_DIVERGENCE` ($w_{\text{eff}}$) | `0.054348` ($0.05 / 0.92$) | `0.054348` ($0.05 / 0.92$) | `0.054348` ($0.05 / 0.92$) |
| | • `EVIDENCE_COMPLETENESS` ($w_{\text{eff}}$) | `0.076087` ($0.07 / 0.92$) | `0.076087` ($0.07 / 0.92$) | `0.076087` ($0.07 / 0.92$) |
| **14** | **Unrounded CAESP Score** | **`11.466151`** | **`7.567684`** | **`12.470982`** |
| **15** | **Displayed Score & Priority Tier** | **`11.47 / 100`** (`DEFERRED`, Rank 0) | **`7.57 / 100`** (`DEFERRED`, Rank 0) | **`12.47 / 100`** (`DEFERRED`, Rank 0) |

*(Note: For `bidmc43` Window 4, unrounded score is `7.7400`, displaying `7.7 / 100`, `DEFERRED`, matching the exact dashboard numbers reported).*

---

## 4. Source Functions and File Locations

Every displayed value maps to specific audited source code locations:

1. **Predicted Respiratory Rate (`16.8 BPM`):**
   - Inference calculation: `src/models/multimodal_rr_net.py` (line 231)  
     `rr_pred = 4.0 + 56.0 * torch.sigmoid(raw_rr)`
   - Window extraction: `src/integration/telemetry_runner.py` (line 252)  
     `pred_rr = float(model_out["rr_pred"].item())`
   - UI formatting & rendering: `src/dashboard/components/clinical_card.py` (line 17)  
     `f'<div class="clinical-vital-val">{result.predicted_rr_bpm:.1f}</div>'`
2. **Aleatoric Uncertainty (`1.48 bpm`):**
   - Log-variance prediction: `src/models/multimodal_rr_net.py` (line 234)  
     `log_var = self.uncertainty_head(pooled)`
   - Exponentiation & clamping: `src/integration/telemetry_runner.py` (lines 253–255)  
     `sigma = float(np.exp(0.5 * np.clip(log_var, -4.0, 4.0)))`
   - UI formatting & rendering: `src/dashboard/components/clinical_card.py` (line 29)  
     `f'<strong>Aleatoric Uncertainty (&sigma;):</strong> {result.estimated_aleatoric_uncertainty_sigma:.2f} bpm'`
3. **CAESP Priority Score (`7.7 / 100`):**
   - Mathematical scoring: `src/semantic_communication/caesp_scorer.py` (lines 271–272)  
     `raw_composite = sum(effective_weights[dim] * dimension_scores[dim] for dim in available_dims)`  
     `composite_score = round(min(100.0, max(0.0, raw_composite * 100.0)), 2)`
   - UI formatting & rendering: `src/dashboard/components/priority_badge.py` (line 39)  
     `f'<div class="caesp-score-val">{score_val:.1f} <span class="caesp-score-denom">/ 100</span></div>'`
4. **Priority Tier (`DEFERRED`) and Queue Rank (`0`):**
   - Threshold evaluation: `src/semantic_communication/caesp_scorer.py` (lines 294–296)  
     `priority_tier = CAESPTier.DEFERRED`, `tier_rank = TIER_RANKS[CAESPTier.DEFERRED]` ($0$)
   - UI formatting & rendering: `src/dashboard/components/priority_badge.py` (lines 23–29)  
     `f'<span class="badge-neutral">DEFERRED</span> <span class="clinical-metric-sub">(Tier Rank: 0)</span>'`
5. **Dashboard State and Stale Cache Retention:**
   - Initialization: `src/dashboard/state/session_state.py` (lines 24–33)
   - Incomplete reactive trigger: `src/dashboard/app.py` (lines 115–124)
   - Active result retrieval: `src/dashboard/app.py` (line 158)  
     `current_res = st.session_state.current_result`

---

## 5. Diagnostic Findings

### Q1: Does changing the recording trigger fresh model inference?
**NO.** In `src/dashboard/app.py`, `selected_rec` is captured by `st.selectbox`. Changing the dropdown triggers a Streamlit rerun, but `runner.run_telemetry_window` is located exclusively inside the `if st.button("Run Telemetry"):` conditional block. When a user interacts with the selectbox, `st.button` evaluates to `False`. Thus, **no new inference is triggered**, and the UI re-renders the previous window stored in `st.session_state.current_result`.

### Q2: Is the selected window actually passed to the model?
**YES.** When "Run Telemetry" is clicked, `runner.run_telemetry_window(rec_id=selected_rec, window_index=int(selected_win))` extracts the exact 3,750-sample window from the selected recording's filtered ECG and PPG arrays and converts them into PyTorch tensors for `CardioRespNet`.

### Q3: Are predicted RR and uncertainty taken from the current inference output?
**YES.** `TelemetryRunner` extracts `pred_rr = float(model_out["rr_pred"].item())` and `sigma = float(np.exp(0.5 * clamped_log_var))` directly from the forward pass dictionary returned by `CardioRespNet`.

### Q4: Does the CAESP engine receive recording-specific and window-specific inputs?
**YES.** The `CAESPScorer` receives the newly constructed `ESHEEvent` containing the exact window's `predicted_rr_bpm`, `model_uncertainty_sigma`, `ecg_composite_sqi`, and `ppg_composite_sqi`.

### Q5: Are any values hardcoded, defaulted, cached, rounded excessively, or reused?
- **Hardcoding / Default Fixtures:** None. No static fixtures or mock values are hardcoded in the pipeline.
- **Excessive Rounding:** Model-predicted RR is rounded to 1 decimal place (`.1f`), converting `16.7604` (`bidmc02`) and `16.7683` (`bidmc43`) to the identical visual string `16.8 BPM`.
- **Clamping / Invariant Dimension Score:** The mathematical severity rule in CAESP clamps $|y - 16.0| / 14.0$ to a minimum floor of $0.10$. Any predicted RR between $14.6\text{ BPM}$ and $17.4\text{ BPM}$ yields identical $d_{\text{sev}} = 0.1000$.
- **Session State Reuse:** `st.session_state.current_result` retains the previous telemetry result across selectbox reruns until a button is clicked.

### Q6: Is the dashboard displaying a static demonstration fixture?
**NO.** The dashboard is wired to the live `TelemetryRunner`. However, because `st.selectbox` does not trigger pipeline execution without clicking "Run Telemetry", the dashboard remains frozen on the last executed result. In the user's session, `bidmc43` Window 4 (or 6) was run previously, leaving `current_result` populated with `bidmc43` data while the dropdown showed `bidmc52`.

### Q7: Is the same CAESP score caused by identical normalized dimensions or incorrect normalization?
**Partially.**
- When different recordings are executed, CAESP scores **do vary** (`7.57` vs. `11.47` vs. `12.47`).
- However, for all nominal breathing windows, $d_{\text{sev}}$ is clamped to $0.1000$, $d_{\text{ood}}$ is $0.0000$, and $d_{\text{comp}}$ is $0.0000$. Because nominal resting vitals have near-zero baseline variance, the resulting composite scores all fall within the narrow interval of $[7.5, 12.5] / 100$, well below the $35.0$ threshold for `NORMAL_PRIORITY`. Consequently, they all legitimately resolve to `DEFERRED` (Rank 0).

---

## 6. Root Causes and Proposed Minimal Correction

### Root Cause Summary:
1. **Interactive Trigger Disconnect (Primary UI Root Cause):** `src/dashboard/app.py` does not track changes in `selected_rec` or `selected_win`. Changing the selectbox reruns Streamlit without executing inference, leaving the previous recording's values on screen while displaying the newly selected recording name in the dropdown.
2. **Model Training Point Convergence (Secondary Model Root Cause):** In Milestone 3, CardioRespNet converged to the BIDMC population mean ($\sim 16.5 - 16.8\text{ BPM}$), resulting in very tight regression predictions across nominal windows.

---

### Files Requiring Correction (For Future Implementation upon Approval):
Only one frontend orchestration file requires correction:
- `src/dashboard/app.py`

*(No changes to model checkpoints, dataset manifests, CAESP weights, or backend integration modules are required or permitted).*

---

### Minimal Proposed Correction (Awaiting Review & Approval):
In `src/dashboard/app.py`, update session state tracking so that when the user changes `selected_rec` or `selected_win`, the dashboard either:
1. **Option A (Automatic Execution on Dropdown Change):** Detects that `selected_rec != st.session_state.get("last_executed_rec")` or `selected_win != st.session_state.get("last_executed_win")`, automatically invokes `runner.run_telemetry_window(selected_rec, selected_win)`, updates `st.session_state.current_result`, and updates the tracking keys.
2. **Option B (Explicit Selection Change Notification):** If automatic re-execution of 60-step Integrated Gradients (which takes ~1.5s) on every dropdown change is undesired, detects the change and displays an explicit badge/notice stating: `[Selection Changed: Click "Run Telemetry" to evaluate bidmcXX Window Y]`, clearing or disambiguating the stale display.

**Recommendation:** Option A is standard for Streamlit telemetry interfaces and ensures that selecting a new recording or window immediately executes and displays that recording's authentic data.

---

*Diagnostic completed. No source files were modified during this investigation. Awaiting user review and authorization.*
