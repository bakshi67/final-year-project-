# Milestone 7: CAESP Implementation Report
## Confidence-Aware Explainable Semantic Prioritization for Semantic Health Events

- **Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP
- **System Module:** `src/semantic_communication/caesp_scorer.py`, `src/semantic_communication/caesp_queue.py`
- **Experiment Artifacts:** `experiments/caesp_v1/`
- **Methodology Reference:** [`docs/CAESP_METHODOLOGY.md`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/docs/CAESP_METHODOLOGY.md)
- **Status:** Fully Implemented, Experimentally Verified, 106/106 Passing Tests

---

## 1. Executive Summary

Milestone 7 introduces **Confidence-Aware Explainable Semantic Prioritization (CAESP)**, a multi-dimensional semantic prioritization engine that computes transmission urgency for Explainable Semantic Health Events (`ESHEEvent`). In resource-constrained Edge-to-Cloud telemetry (such as cellular IoT, LoRaWAN, or satellite links in remote patient monitoring), uniform FIFO transmission queues can severely delay critical clinical warnings behind routine nominal heart-rate and respiratory-rate updates. Conversely, simplistic 1D sorting mechanisms (such as sorting by model uncertainty or physiological deviation alone) exhibit dangerous pathological failure modes:
- **Confidence-Only Prioritization** systematically suppresses and delays events with high model uncertainty, precisely when clinician oversight is urgently required (e.g., severe physiological deterioration with erratic breathing).
- **Severity-Only Prioritization** sorts strictly by respiratory rate deviation, placing near-nominal signals at the bottom of the queue and completely failing to alert clinicians when sensor degradation, electrode displacement, flatlining, or out-of-distribution (OOD) modality inputs occur.

CAESP solves these fundamental challenges through a **seven-dimensional evidence scoring engine** paired with **independent safety escalation** and a **deterministic four-key priority queue**.

Across empirical benchmark comparisons evaluating the 11 canonical ESHE benchmark events from Milestone 6 (`experiments/eshe_v1/sample_eshe_events.json`), CAESP achieves:
- **49.09% Reduction in Transmission Latency** for safety-critical review events compared to standard FIFO queuing (mean delivery slot: 4.000 vs. 7.857).
- **100% Review Capture Rate** within the top available priority slots, compared to 0.0% capture for FIFO under a tight 3-slot bottleneck.
- **100% Zero-Loss Preservation Guarantee**: Every event entering the queue is retained and delivered; zero events are dropped, truncated, or mutated.
- **Spearman Rank Stability $\rho = 1.00$** across $\pm 20\%$ multi-dimensional weight perturbations.

---

## 2. Mathematical Architecture

### 2.1 Seven Scoring Dimensions ($d_i \in [0.0, 1.0]$)

All seven dimensions are normalized to $[0.0, 1.0]$, where higher values indicate higher transmission urgency:

1. **Experimental Respiratory-Rate Deviation ($d_\text{sev} \in [0.10, 1.00]$):**
   $$d_\text{sev} = \min\left(1.0, \max\left(0.10, \frac{|y - 16.0|}{14.0}\right)\right)$$
   where $y$ is the predicted respiratory rate in breaths per minute (bpm). A resting adult midpoint of 16.0 bpm serves as the nominal anchor. Rates outside $[2.0, 30.0]$ bpm saturate at $1.0$.

2. **Out-of-Distribution Modality Status ($d_\text{ood} \in \{0.0, 1.0\}$):**
   $$d_\text{ood} = \begin{cases} 1.00 & \text{if } \text{is\_out\_of\_distribution} = \text{True} \\ 0.00 & \text{otherwise} \end{cases}$$

3. **Signal Quality Urgency ($d_\text{sqi} \in [0.0, 1.0]$):**
   $$q_\text{sqi} = \frac{1}{2}\left(\text{SQI}_\text{ECG} + \text{SQI}_\text{PPG}\right), \quad d_\text{sqi} = 1.0 - q_\text{sqi}$$
   *(Note: Independent per-channel checks ensure that if either channel has $\text{SQI} < 0.50$, safety escalation triggers immediately).*

4. **Model Uncertainty Adjustment ($d_\text{unc} \in [0.0, 1.0]$):**
   $$u_\text{raw} = \min\left(1.0, \max\left(0.0, \frac{\hat{\sigma} - 1.0}{2.0}\right)\right)$$
   $$d_\text{unc} = \begin{cases} \max(u_\text{raw}, 0.70) & \text{if } d_\text{sev} \ge 0.50 \\ u_\text{raw} & \text{otherwise} \end{cases}$$
   Enforces a mathematical floor of $0.70$ when physiological deviation is marked ($d_\text{sev} \ge 0.50$), preventing confident predictions of extreme anomalies from being de-prioritized.

5. **Baseline Trend Deviation ($d_\text{base} \in [0.0, 1.0]$):**
   $$d_\text{base} = \min\left(1.0, \frac{|y - y_\text{base}|}{8.0}\right)$$
   Measures acute divergence from a patient-specific historical baseline $y_\text{base}$.

6. **Multimodal Quality Divergence ($d_\text{mqd} \in [0.0, 1.0]$):**
   $$d_\text{mqd} = |\text{SQI}_\text{ECG} - \text{SQI}_\text{PPG}|$$
   Measures sensor asymmetry and quality imbalance between synchronized cardiac and photoplethysmographic sensors.

7. **Evidence Completeness ($d_\text{comp} \in [0.0, 1.0]$):**
   $$C_\text{ev} = 0.35 \cdot \mathbb{I}_\text{explanation} + 0.25 \cdot \mathbb{I}_\text{xai} + 0.20 \cdot \mathbb{I}_\text{sqi} + 0.20 \cdot \mathbb{I}_\text{signal\_ref}$$
   $$d_\text{comp} = 1.0 - C_\text{ev}$$
   Missing or incomplete structural evidence packets receive higher review urgency.

### 2.2 Approved Scoring Weights

The configured weights are research parameters summing to exactly 1.00:
- $w_\text{sev} = 0.30$ (Respiratory rate deviation)
- $w_\text{ood} = 0.20$ (Out-of-distribution status)
- $w_\text{sqi} = 0.15$ (Signal quality urgency)
- $w_\text{unc} = 0.15$ (Model uncertainty adjustment)
- $w_\text{base} = 0.08$ (Baseline trend deviation)
- $w_\text{mqd} = 0.05$ (Multimodal quality divergence)
- $w_\text{comp} = 0.07$ (Evidence completeness)

### 2.3 Dynamic Weight Renormalization

When any dimension is genuinely unavailable (e.g., missing predicted rate, NaN uncertainty, or unrecorded historical baseline), favorable defaults (such as $0.0$) are **never** substituted. Instead, unavailable dimensions $\mathcal{U}$ are excluded, and weights for available dimensions $\mathcal{A}$ are dynamically renormalized:

$$P_\text{CAESP} = 100.0 \times \frac{\sum_{i \in \mathcal{A}} w_i \cdot d_i}{\sum_{i \in \mathcal{A}} w_i}$$

---

## 3. Independent Safety Escalation & Priority Tiers

### 3.1 Four Communication-Engineering Priority Tiers

| Priority Tier | Rank | Composite Score $P_\text{CAESP}$ | Condition |
|---|:---:|:---:|---|
| **`MANUAL_REVIEW_REQUIRED`** | **3 (Highest)** | Any score | Any safety escalation trigger evaluates to True |
| **`HIGH_PRIORITY`** | **2** | $P_\text{CAESP} \ge 65.0$ | Marked rate shift, acute baseline deviation, high sensor urgency |
| **`NORMAL_PRIORITY`** | **1** | $35.0 \le P_\text{CAESP} < 65.0$ | Moderate deviation, acceptable telemetry |
| **`DEFERRED`** | **0** | $P_\text{CAESP} < 35.0$ | Nominal rate, optimal SQI, low uncertainty |

### 3.2 Mandatory Safety Overrides
An event is mandatorily escalated to `MANUAL_REVIEW_REQUIRED` (Rank 3) if:
1. `ESHEEvent.requires_review == True` (from Milestone 5 clinical explanations).
2. Out-of-distribution input (`is_out_of_distribution == True`).
3. Missing or zero-replaced modality (CardioRespNet requires both ECG and PPG).
4. Per-channel signal degradation ($\text{SQI} < 0.50$ on ECG or PPG; averaging never conceals degradation).
5. Missing rate prediction (`predicted_rr_bpm is None` or non-finite).
6. Zero available scoring dimensions.
7. **Strict Non-Suppression:** Low model uncertainty ($\hat{\sigma} < 1.7$ bpm) can **never** override any safety escalation condition.

---

## 4. Deterministic Four-Key Queue Hierarchy

To ensure 100% deterministic, reproducible packet scheduling across distributed edge nodes, `CAESPEventQueue` implements a strict four-key ordering:

$$\text{Tier Rank (descending)} \longrightarrow P_\text{CAESP} \text{ (descending)} \longrightarrow \text{Timestamp } t \text{ (ascending FIFO)} \longrightarrow \text{Event ID (lexicographical)}$$

1. **Tier Rank (Primary):** `MANUAL_REVIEW_REQUIRED` (Rank 3) always precedes `HIGH_PRIORITY` (Rank 2), `NORMAL_PRIORITY` (Rank 1), and `DEFERRED` (Rank 0).
2. **Composite Score (Secondary):** Within the same tier, events with higher multi-dimensional urgency are scheduled first.
3. **Timestamp (Tertiary):** Equal-score events preserve FIFO temporal arrival order.
4. **Event ID (Quaternary):** Unambiguous lexicographical edge tie-breaking.
5. **Zero-Loss Guarantee:** Events are popped only upon transmission; no dropping, coalescing, or overwriting occurs.

---

## 5. Empirical Benchmark Results

### 5.1 Latency and Transmission Rank Comparison

Evaluated on the 11 canonical ESHE benchmark events (`experiments/caesp_v1/caesp_comparison_results.json`):

| Queue Policy | Mean Delivery Rank (Review Events) | Latency Reduction vs. FIFO | Behavior on Critical Events |
|---|:---:|:---:|---|
| **Proposed CAESP** | **4.000** | **-49.09%** | **All 7 review events delivered in ranks 1–7** |
| **Severity-Only** | 4.857 | -38.18% | Delays sensor failures & OOD inputs with near-nominal rates |
| **Confidence-Only** | 5.000 | -36.36% | Delays uncertain predictions with prolonged pause flags |
| **FIFO (Standard)** | 7.857 | Reference (0.0%) | Leaves critical review events stranded behind nominal updates |

### 5.2 Bottleneck Channel Capacity Sweep

Simulating a bandwidth-constrained telemetry channel where only $K$ messages can be transmitted per reporting cycle:

| Channel Capacity ($K$) | Total Review Events | CAESP Captured | CAESP Capture % | FIFO Captured | FIFO Capture % | Conf Captured | Conf Capture % | Sev Captured | Sev Capture % |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Top 1 ($K=1$)** | 7 | 1 | **14.29%** | 0 | 0.00% | 1 | 14.29% | 1 | 14.29% |
| **Top 2 ($K=2$)** | 7 | 2 | **28.57%** | 0 | 0.00% | 2 | 28.57% | 2 | 28.57% |
| **Top 3 ($K=3$)** | 7 | 3 | **42.86%** | 0 | 0.00% | 3 | 42.86% | 3 | 42.86% |
| **Top 5 ($K=5$)** | 7 | 5 | **71.43%** | 1 | 14.29% | 5 | 71.43% | 4 | 57.14% |
| **Top 8 ($K=8$)** | 7 | 7 | **100.00%** | 4 | 57.14% | 5 | 71.43% | 6 | 85.71% |

**Key Takeaways:**
1. Under severe bottleneck ($K=1, 2, 3$), FIFO transmits zero review-required events because the initial windows in the recording were nominal, delaying life-critical alerts.
2. At $K=8$, CAESP achieves **100.0% capture** of all safety-critical review events, whereas Confidence-Only strands 2 critical review events (28.6% loss) due to elevated uncertainty, and Severity-Only strands 1 critical sensor failure (14.3% loss).

---

## 6. Sensitivity Analysis & Robustness Verification

### 6.1 Multi-Dimensional Weight Perturbation Sweep ($\pm 20\%$)

Recorded in `experiments/caesp_v1/caesp_sensitivity_analysis.json`:

| Perturbed Dimension | Original Weight | Perturbed (Renormalized) | Spearman Correlation ($\rho$) | Priority Tier Stability |
|---|:---:|:---:|:---:|:---:|
| $w_\text{sev} - 20\%$ | 0.30 | 0.2553 | **1.0000** | **100.0% (11/11)** |
| $w_\text{sev} + 20\%$ | 0.30 | 0.3396 | **1.0000** | **100.0% (11/11)** |
| $w_\text{ood} - 20\%$ | 0.20 | 0.1667 | **1.0000** | **100.0% (11/11)** |
| $w_\text{ood} + 20\%$ | 0.20 | 0.2308 | **1.0000** | **100.0% (11/11)** |
| $w_\text{sqi} - 20\%$ | 0.15 | 0.1237 | **1.0000** | **100.0% (11/11)** |
| $w_\text{sqi} + 20\%$ | 0.15 | 0.1744 | **1.0000** | **100.0% (11/11)** |
| $w_\text{unc} - 20\%$ | 0.15 | 0.1237 | **1.0000** | **100.0% (11/11)** |
| $w_\text{unc} + 20\%$ | 0.15 | 0.1744 | **1.0000** | **100.0% (11/11)** |
| $w_\text{base} - 20\%$ | 0.08 | 0.0650 | **1.0000** | **100.0% (11/11)** |
| $w_\text{base} + 20\%$ | 0.08 | 0.0945 | **1.0000** | **100.0% (11/11)** |
| $w_\text{mqd} - 20\%$ | 0.05 | 0.0404 | **1.0000** | **100.0% (11/11)** |
| $w_\text{mqd} + 20\%$ | 0.05 | 0.0594 | **1.0000** | **100.0% (11/11)** |
| $w_\text{comp} - 20\%$ | 0.07 | 0.0568 | **1.0000** | **100.0% (11/11)** |
| $w_\text{comp} + 20\%$ | 0.07 | 0.0828 | **1.0000** | **100.0% (11/11)** |

Across all 14 weight perturbation conditions, **every event maintained identical tier classification** ($100\%$ tier stability) and the exact queue ranking remained perfectly invariant ($\rho = 1.0000$).

### 6.2 Anchor Parameter Sweep ($y_0 \in [14, 18]$ bpm)

- $y_0 = 14.0$ bpm: $\rho = 1.0000$
- $y_0 = 15.0$ bpm: $\rho = 1.0000$
- $y_0 = 16.0$ bpm: $\rho = 1.0000$ (Baseline anchor)
- $y_0 = 17.0$ bpm: $\rho = 1.0000$
- $y_0 = 18.0$ bpm: $\rho = 0.9273$

The queue ordering exhibits high stability across physiological variations in adult resting baseline.

---

## 7. Clinical Governance and Boundary Isolation

1. **Engineering Heuristics Disclosure:** All scoring formulas, weights, divisors, and thresholds are communication-engineering heuristics designed for message scheduling. They do **not** represent clinically validated risk scores, automated triage algorithms, or diagnostic criteria.
2. **Strict Live vs. Research Boundary:** In `LIVE_INFERENCE` mode, `research_metadata` is strictly `None`. Retrospective reference labels, annotator targets, and ground truth prediction errors never influence live prioritization.
3. **Model & Checkpoint Preservation:** CardioRespNet weights (`experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt`), dataset partitions, and earlier milestone artifacts remain 100% frozen and unmodified.

---

## 8. Artifact Inventory

- `src/semantic_communication/caesp_scorer.py`: Core scoring engine and safety escalations.
- `src/semantic_communication/caesp_queue.py`: 4-key deterministic queue and comparative baseline queues.
- `src/semantic_communication/__init__.py`: Public API exports.
- `tests/test_caesp.py`: 17 dedicated unit tests.
- `scripts/run_milestone7_caesp.py`: Reproducible experimental evaluation script.
- `experiments/caesp_v1/caesp_comparison_results.json`: Full benchmark data.
- `experiments/caesp_v1/caesp_sensitivity_analysis.json`: Weight and parameter sensitivity data.
- `experiments/caesp_v1/experiment_summary.json`: High-level experiment summary.
- `docs/CAESP_IMPLEMENTATION_REPORT.md`: This comprehensive implementation document.
- `docs/MILESTONE7_SCIENTIFIC_AUDIT.md`: Complete milestone verification and safety audit.
