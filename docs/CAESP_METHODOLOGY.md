# CAESP: Confidence-Aware Explainable Semantic Prioritization Methodology

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 7 — CAESP Framework  
**Module:** `src/semantic_communication/`  
**Methodology Version:** 1.0.0-final  
**Status:** Methodological Specification (Pre-Implementation Review)  

---

## 1. Research Objective & Governance Framework

In remote patient monitoring (RPM) over bandwidth-constrained wireless channels, naive First-In, First-Out (FIFO) transmission causes critical health-event telemetry to wait behind routine nominal data. Conversely, sorting messages purely by model confidence introduces catastrophic clinical hazards:
1. **Suppression of Ambiguous Severe Events:** Neural networks predicting alarming physiological states with high aleatoric uncertainty would be deprioritized and delayed.
2. **False Urgency from Degraded Signals:** Artifact-ridden waveforms can produce spuriously confident predictions from uncalibrated networks.

**Confidence-Aware Explainable Semantic Prioritization (CAESP)** is a multi-dimensional, evidence-grounded transmission prioritization mechanism operating directly on validated **Explainable Semantic Health Event (ESHE)** messages.

> [!WARNING]
> **Research Parameter and Non-Clinical Notice:**  
> CAESP priority tiers (`MANUAL_REVIEW_REQUIRED`, `HIGH_PRIORITY`, `NORMAL_PRIORITY`, `DEFERRED`) are **telemetry communication-engineering categories**, not clinical triage codes or medical diagnoses. All mathematical formulations, score thresholds, and weights are research parameters designed to evaluate semantic transmission efficiency; they do not represent clinically validated medical criteria.

---

## 2. Seven-Dimension Evidence Scoring

CAESP evaluates each incoming `ESHEEvent` across **seven explicit evidence dimensions**, each normalized to $[0.0, 1.0]$.

### 2.1 Weight Distribution
The approved initial experimental weights are defined as follows:

| Dimension Index | Scoring Dimension | Dimension Symbol | Weight ($w_i$) | Percentage |
|:---:|---|:---:|:---:|:---:|
| 1 | Experimental Respiratory-Rate Deviation | $d_\text{sev}$ | **0.30** | 30% |
| 2 | Out-of-Distribution (OOD) Status | $d_\text{ood}$ | **0.20** | 20% |
| 3 | Signal Quality Urgency | $d_\text{sqi}$ | **0.15** | 15% |
| 4 | Model Uncertainty Adjustment | $d_\text{unc}$ | **0.15** | 15% |
| 5 | Baseline Deviation | $d_\text{base}$ | **0.08** | 8% |
| 6 | Multimodal Quality Divergence | $d_\text{mqd}$ | **0.05** | 5% |
| 7 | Evidence Completeness | $d_\text{comp}$ | **0.07** | 7% |
| **Total** | — | — | **1.00** | **100%** |

$$\sum_{i=1}^{7} w_i = 0.30 + 0.20 + 0.15 + 0.15 + 0.08 + 0.05 + 0.07 = 1.00$$

---

## 3. Mathematical Formulations of Dimensions

### 3.1 Dimension 1: Experimental Respiratory-Rate Deviation ($d_\text{sev} \in [0.0, 1.0]$)
Measures numerical deviation of predicted respiratory rate $y = \text{predicted\_rr\_bpm} \in [4.0, 60.0]$ bpm from nominal adult resting midpoint ($16.0$ bpm):

$$d_\text{sev} = \min\left(1.0, \max\left(0.10, \frac{|y - 16.0|}{14.0}\right)\right) \quad \text{when } y \text{ is available}$$

- Nominal adult rate ($y = 16.0$ bpm) maps to baseline $d_\text{sev} = 0.10$.
- Moderate deviations ($y = 20.0$ or $12.0$ bpm) map to $d_\text{sev} \approx 0.29$.
- Boundary rates ($y = 24.0$ or $8.0$ bpm) map to $d_\text{sev} \approx 0.57$.
- Marked deviations ($y \ge 30.0$ bpm or $y \le 2.0$ bpm) map to $d_\text{sev} = 1.00$.

#### Strict Separation of Physiological Severity from Review Requirements:
- **No Cross-Contamination:** $d_\text{sev}$ depends **strictly and exclusively** on the respiratory-rate formula.
- Sensor-quality failures, OOD inputs, missing modalities, and pause flags **never** artificially inflate $d_\text{sev}$. A sensor warning is not physiological deterioration.
- Safety escalation (`MANUAL_REVIEW_REQUIRED`) operates as an independent governance mechanism.

#### Handling Missing Predicted Respiratory Rate:
- When $\text{predicted\_rr\_bpm}$ is unavailable (None or uncomputable):
  1. $d_\text{sev}$ is marked `UNAVAILABLE`.
  2. `"SEVERITY"` is appended to `unavailable_dimensions`.
  3. Weight $w_\text{sev} = 0.30$ is excluded via dynamic weight renormalization.
  4. An unavailable prediction **triggers `MANUAL_REVIEW_REQUIRED`** immediately.
  5. Never substitute an arbitrary numerical score (e.g. 0.50).
  6. The original ESHE event and its uncertainty information are strictly preserved.

> [!NOTE]
> **Methodological Limitations:**  
> A fixed reference anchor ($16.0$ bpm) is an engineering convention. It does not reflect individualized physiology, athletic resting bradycardia, pediatric vitals, or chronic respiratory conditions (e.g., COPD baseline tachypnea).

---

### 3.2 Dimension 2: Out-of-Distribution Status ($d_\text{ood} \in [0.0, 1.0]$)
Captures whether CardioRespNet inputs violate obligate bimodal requirements:

$$d_\text{ood} = \begin{cases}
1.00 & \text{if } \text{is\_out\_of\_distribution} == \text{True} \\
0.00 & \text{otherwise}
\end{cases}$$

- Triggered when either ECG or PPG is missing, dropped, or experimentally zero-replaced.
- **Mandatory Safety Rule:** Any event with $d_\text{ood} = 1.00$ **always triggers** `MANUAL_REVIEW_REQUIRED`.
- **Missing Modality Governance:** Missing ECG or PPG input immediately triggers `MANUAL_REVIEW_REQUIRED`. CardioRespNet was trained using both modalities simultaneously; missing-modality inference is an out-of-distribution condition and is **not a validated unimodal operating mode**. Under no circumstances should a missing-modality event be described or treated as a validated unimodal prediction.

---

### 3.3 Dimension 3: Signal Quality Urgency ($d_\text{sqi} \in [0.0, 1.0]$)
Quantifies technical communication urgency for sensor warnings, kept strictly separate from physiological pathology.  
Let $\text{SQI}_\text{ECG}$ and $\text{SQI}_\text{PPG} \in [0.0, 1.0]$ be composite signal quality scores:

$$Q_\text{sqi} = \begin{cases}
0.5 \cdot \text{SQI}_\text{ECG} + 0.5 \cdot \text{SQI}_\text{PPG} & \text{if both present} \\
\text{SQI}_\text{ECG} & \text{if only ECG present} \\
\text{SQI}_\text{PPG} & \text{if only PPG present} \\
0.0 & \text{if neither present (both missing)}
\end{cases}$$

$$d_\text{sqi} = 1.0 - Q_\text{sqi}$$

#### Explicit SQI Categories:
Provisional engineering categories defined in Milestone 5:
- **`OPTIMAL`**: $\text{SQI} \ge 0.70$
- **`ACCEPTABLE`**: $0.50 \le \text{SQI} < 0.70$
- **`DEGRADED`**: $\text{SQI} < 0.50$ (or flatlines/NaNs, `is_usable == False`)

#### Per-Channel Signal-Quality Escalation Behavior:
1. **Independent Per-Channel Evaluation:** ECG and PPG SQI are evaluated independently.
2. **Degraded Channel Escalation:** Any available channel with SQI below $0.50$, NaN, flatline, or `is_usable == False` **triggers `MANUAL_REVIEW_REQUIRED`**.
3. **No Masking via Averaging:** Averaging SQI values (e.g. clean ECG $0.98$ + degraded PPG $0.20 \implies Q_\text{sqi} = 0.59$) must **never conceal** a degraded channel from triggering review. The aggregate formula $Q_\text{sqi}$ is preserved purely for numerical score calculation, while safety escalation operates independently per channel.
4. `ACCEPTABLE` signals remain eligible for normal scoring, subject to other safety flags.
5. `OPTIMAL` signals do **not** automatically establish clinical reliability (clean waveform $\ne$ physiological health).
6. **Non-Clinical Disclosure:** These thresholds are provisional engineering boundaries, not clinically validated diagnostic thresholds.

---

### 3.4 Dimension 4: Model Uncertainty Adjustment ($d_\text{unc} \in [0.0, 1.0]$)
Provisional engineering heuristic mapping uncalibrated aleatoric standard deviation $\hat{\sigma} = \text{model\_uncertainty\_sigma}$ in bpm:

#### Handling Missing, NaN, or Infinite Uncertainty:
- If predicted uncertainty $\hat{\sigma}$ is None, NaN, or infinite ($\infty$):
  1. `UNCERTAINTY` is marked `UNAVAILABLE`.
  2. Weight $w_\text{unc} = 0.15$ is **excluded** from the dynamic weight denominator.
  3. `"UNCERTAINTY"` is explicitly recorded in `unavailable_dimensions`.
  4. Never substitute an arbitrary numerical uncertainty value (e.g. 0.50).
  5. Apply existing safety-review requirements independently of the numerical score.

#### Formula for Valid Finite Uncertainty:
When $\hat{\sigma}$ is valid, finite, and non-NaN:
$$U_\text{raw} = \min\left(1.0, \max\left(0.0, \frac{\hat{\sigma} - 1.0}{2.0}\right)\right)$$

$$\text{Safety Adjustment: } d_\text{unc} = \begin{cases}
\max(U_\text{raw}, 0.70) & \text{if } d_\text{sev} \ge 0.50 \text{ (potentially deviating/serious rate)} \\
U_\text{raw} & \text{otherwise}
\end{cases}$$

> [!IMPORTANT]
> **No Low-Confidence Suppression:**  
> When an event exhibits an anomalous respiratory rate ($d_\text{sev} \ge 0.50$), high model uncertainty *escalates* priority ($d_\text{unc} \ge 0.70$). Ambiguous abnormal telemetry requires immediate clinician inspection and is never suppressed. $\hat{\sigma}$ is an uncalibrated network output variance, not a calibrated clinical confidence interval.

---

### 3.5 Dimension 5: Baseline Trend Deviation ($d_\text{base} \in [0.0, 1.0]$)
Measures trend divergence from a patient's historical baseline mean $\mu_\text{base}$ in bpm:

$$d_\text{base} = \min\left(1.0, \frac{|\text{predicted\_rr\_bpm} - \mu_\text{base}|}{8.0}\right)$$

- **Strict Missing-Data Rule:** Evaluated **only when a valid patient baseline is available**.
- When no baseline exists (e.g. initial telemetry window), this dimension is marked `UNAVAILABLE`, `"BASELINE"` is added to `unavailable_dimensions`, and its weight ($w_\text{base} = 0.08$) is excluded via dynamic weight renormalization.
- It is never assigned an arbitrary favorable default.

---

### 3.6 Dimension 6: Multimodal Quality Divergence ($d_\text{mqd} \in [0.0, 1.0]$)
Measures signal-quality imbalance between sensing channels (not physiological agreement):

$$d_\text{mqd} = \begin{cases}
|\text{SQI}_\text{ECG} - \text{SQI}_\text{PPG}| & \text{if both channels available} \\
1.00 & \text{if one or both channels missing / OOD}
\end{cases}$$

- $d_\text{mqd} \to 0.0$ when both sensors have balanced signal quality.
- $d_\text{mqd} \to 1.0$ when asymmetric sensing occurs (e.g. clean ECG but detached PPG).
- Does not claim cross-modal physiological concordance.

---

### 3.7 Dimension 7: Evidence Completeness ($d_\text{comp} \in [0.0, 1.0]$)
Measures structural completeness of the semantic evidence packet:

$$C_\text{ev} = 0.35 \cdot \mathbb{I}_\text{explanation} + 0.25 \cdot \mathbb{I}_\text{xai} + 0.20 \cdot \mathbb{I}_\text{sqi} + 0.20 \cdot \mathbb{I}_\text{signal\_ref}$$

$$d_\text{comp} = 1.0 - C_\text{ev}$$

- Missing or truncated narrative, attribution, or signal references increase $d_\text{comp}$, ensuring that incomplete evidence packets remain identifiable and receive audit priority.

---

## 4. Dynamic Weight Renormalization

When a subset of dimensions $\mathcal{A} \subset \{1, \dots, 7\}$ is available, and dimensions $\mathcal{U} = \{1, \dots, 7\} \setminus \mathcal{A}$ are genuinely unavailable (e.g., `SEVERITY` when prediction is unavailable, `UNCERTAINTY` when $\hat{\sigma}$ is NaN/missing, or `BASELINE` when no historical baseline exists):

$$P_\text{CAESP} = 100.0 \times \frac{\sum_{i \in \mathcal{A}} w_i \cdot d_i}{\sum_{i \in \mathcal{A}} w_i}$$

### Rules for Missing Evidence:
1. **Zero Favorable Defaulting:** Favorable values (e.g. $0.0$) are never silently substituted for missing dimensions.
2. **Explicit Provenance:** All unavailable dimensions $\mathcal{U}$ are recorded in the score result payload (`unavailable_dimensions: List[str]`).
3. **Independent Escalation:** Mandatory safety escalations operate completely independently of numerical score renormalization.

---

## 5. Priority Tiers and Complete Safety Escalation Conditions

CAESP assigns each event to one of four communication-engineering priority tiers:

| Priority Tier | Score Threshold | Mandatory Trigger Condition |
|---|---|---|
| **`MANUAL_REVIEW_REQUIRED`** | Any score | Triggered by any safety escalation condition below |
| **`HIGH_PRIORITY`** | $P_\text{CAESP} \ge 65.0$ | Marked rate deviation, acute baseline shift, high sensor urgency |
| **`NORMAL_PRIORITY`** | $35.0 \le P_\text{CAESP} < 65.0$ | Moderate deviation, acceptable telemetry |
| **`DEFERRED`** | $P_\text{CAESP} < 35.0$ | Nominal rate, optimal SQI, low uncertainty, no review triggers |

### Complete Safety Escalation Conditions (Triggering `MANUAL_REVIEW_REQUIRED`):
An event is **mandatorily escalated to `MANUAL_REVIEW_REQUIRED`** if ANY of the following conditions evaluate to True:
1. **Existing Review Flag:** `ESHEEvent.requires_review == True` (e.g., from Milestone 5 review reasons).
2. **Out-of-Distribution Input:** `is_out_of_distribution == True`.
3. **Missing Modality:** Either ECG or PPG channel is missing, dropped, or flatlined. (Missing modality is not a validated unimodal mode).
4. **Per-Channel Degraded SQI:** Either available channel has $\text{SQI} < 0.50$, NaN, flatline, or `is_usable == False`. (Averaging SQI values never conceals a degraded channel).
5. **Missing Rate Prediction:** `predicted_rr_bpm is None` or uncomputable.
6. **No Suppression via Low Uncertainty:** Low predicted uncertainty ($\hat{\sigma} < 1.7$ bpm) **cannot** override any of the above escalation conditions.
7. **Live vs. Research Boundary Isolation:** In `LIVE_INFERENCE` mode, `research_metadata` is strictly `None`. Retrospective reference labels, annotator targets, and prediction errors **never** enter or influence CAESP live prioritization.

---

## 6. Deterministic Queue Ordering Rules

To prevent critical telemetry from being delayed behind routine nominal updates, queue ordering strictly follows a deterministic 4-key sort:

$$\text{Sort Order: Tier Rank (descending)} \rightarrow \text{Composite Score } P_\text{CAESP} \text{ (descending)} \rightarrow \text{Timestamp } t \text{ (ascending/FIFO)} \rightarrow \text{Event ID (lexicographical)}$$

1. **Tier Rank (Primary Key, Descending):**
   - Rank 3: `MANUAL_REVIEW_REQUIRED` (Highest)
   - Rank 2: `HIGH_PRIORITY`
   - Rank 1: `NORMAL_PRIORITY`
   - Rank 0: `DEFERRED`
   *Rule: An event with `requires_review = True` can NEVER be placed below ordinary nominal events.*
2. **Composite Score $P_\text{CAESP}$ (Secondary Key, Descending):**
   Within the same tier, events with higher composite priority scores are transmitted first.
3. **Timestamp $t$ (Tertiary Key, Ascending / FIFO):**
   When scores are equal, older events are transmitted first, preserving temporal fidelity.
4. **Event ID (Quaternary Key, Lexicographical):**
   Guarantees deterministic tie-breaking across edge nodes.
5. **No-Drop Guarantee:**
   Every incoming event is preserved in the queue. Events are **never** silently dropped, merged, or deleted.

---

## 7. Experimental Assumptions & Comparative Protocol

CAESP will be evaluated against three baseline policies:
- **FIFO:** Sequential transmission ordered strictly by timestamp.
- **Confidence-Only:** Ordered by inverse model uncertainty ($\hat{\sigma}^{-1}$).
- **Severity-Only:** Ordered strictly by numerical rate deviation ($d_\text{sev}$).
- **Proposed CAESP:** Multi-dimensional scoring with safety overrides.

### Comparative Evaluation Metrics:
- High-priority event delivery order under simulated queue bottlenecks.
- Time-to-priority (latency) under varying queue lengths.
- Manual-review retention rate (percentage of review-required events placed at head of queue).
- Event preservation rate (asserting 100% preservation across all policies).
- Sensitivity experiments across weight variations ($\pm 20\%$) and severity anchor thresholds ($y_0 \in [14, 18]$ bpm).
- Clear labeling distinguishing simulated queue stress tests from measured model validation data.

---

## 8. Summary of Final Equations & Weights

$$\text{Final Approved Weights: } [w_\text{sev}: 0.30, \; w_\text{ood}: 0.20, \; w_\text{sqi}: 0.15, \; w_\text{unc}: 0.15, \; w_\text{base}: 0.08, \; w_\text{mqd}: 0.05, \; w_\text{comp}: 0.07]$$

$$P_\text{CAESP} = 100.0 \times \frac{\sum_{i \in \mathcal{A}} w_i \cdot d_i}{\sum_{i \in \mathcal{A}} w_i}$$

$$\text{Tier Escalation: If } (\text{requires\_review} \lor \text{is\_ood} \lor \text{modality\_missing} \lor \text{ecg\_degraded} \lor \text{ppg\_degraded} \lor \neg \text{is\_usable} \lor y \text{ is None}) \implies \text{Tier} = \text{MANUAL\_REVIEW\_REQUIRED}$$
