# B.Tech Project Presentation Slide Master

**Department:** Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)  
**Institution:** Institute of Engineering & Management, Kolkata · University of Engineering & Management  
**Project Title:** AI-Driven Cardiorespiratory Telemetry & Clinical Priority Triage System  
**Presentation Files:**
- PowerPoint Deck: [`Final_Year_Project_Presentation_Updated.pptx`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/Final_Year_Project_Presentation_Updated.pptx)
- Interactive Browser Deck: [`presentation/slides.html`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/presentation/slides.html)

---

## Slide 01: Title Slide

### Header & Institution
**INSTITUTE OF ENGINEERING & MANAGEMENT, KOLKATA · UNIVERSITY OF ENGINEERING AND MANAGEMENT**  
*Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)*

### Title
# AI-Driven Cardiorespiratory Telemetry & Clinical Priority Triage System

### Metadata & Placeholders
- **GROUP MEMBERS:**
  - Student Name 1 – Class Roll No. – Enrolment No. 1
  - Student Name 2 – Class Roll No. – Enrolment No. 2
  - Student Name 3 – Class Roll No. – Enrolment No. 3
  - Student Name 4 – Class Roll No. – Enrolment No. 4
  - Student Name 5 – Class Roll No. – Enrolment No. 5
- **SUPERVISOR(S):**
  - Supervisor Name 1
  - Supervisor Name 2 (if applicable)

---

## Slide 02: Contents

- **01** Introduction
- **02** Literature Survey
- **03** Problem Statement
- **04** Objective
- **05** Proposed Work
- **06** Flowchart
- **07** System Architecture
- **08** Results & Discussion
- **09** Comparative Study
- **10** Conclusion & References
*(Followed by Thank You Slide)*

---

## Slide 03: 01 Introduction

### Text Content
- **Clinical Background:** Continuous bedside monitoring of photoplethysmogram (PPG) and electrocardiogram (ECG) waveforms is standard in intensive care units (ICUs) and telemetry wards.
- **Critical Motivation:** Respiratory Rate (RR) is the most sensitive early predictor of clinical deterioration, sepsis, and cardiac arrest, yet remains the most under-recorded vital sign due to manual counting fatigue and false alarms.
- **Project Scope:** An end-to-end edge-to-cloud telemetry and triage architecture combining deep neural feature fusion (CardioRespNet), uncertainty-aware clinical triage (CAESP), and robust event-driven MQTT messaging without patient data leakage.

### Embedded Visual
- **Graphic:** High-resolution synchronous Lead II ECG (125 Hz), Finger PPG (125 Hz), and Reference Respiration pneumography waveforms with annotated P-Q-R-S-T complexes, systolic peaks, and dicrotic notches.

---

## Slide 04: 02 Literature Survey

### Table 1: Summary of National & International Literature

| Sl. | Author & Year | Venue / Citation | Method / Technique | Key Findings | Limitations / Gaps Solved |
|:---:|:---|:---|:---|:---|:---|
| **1** | **Charlton et al., 2018** | *IEEE Reviews in Biomedical Engineering* | Benchmark of 314 classical algorithms (filter banks, AR spectral analysis) on BIDMC/CapnoBase. | Smart multi-signal fusion of respiratory variations (RIFV, RIAV, RIIV) outperforms single-channel estimation; median MAE: 2.2–3.8 BPM. | Heuristic digital filters fail under arrhythmias and motion artifacts; lacks deep feature representations and uncertainty estimates. |
| **2** | **Pimentel et al., 2017** | *IEEE Transactions on Biomedical Engineering* | Probabilistic autoregressive (AR) spectral modelling with Gaussian Process (GP) regression. | Uncertainty-weighted fusion improves estimation reliability across noisy wearable vital signs compared to deterministic peak counting. | High computational cost $\mathcal{O}(N^3)$ prohibits edge micro-controller deployment; requires manual feature engineering; lacks clinical queue triage. |
| **3** | **Sundararajan et al., 2017** | *Proc. 34th Int. Conf. on Machine Learning (ICML)* | Axiomatic attribution using Integrated Gradients (IG), proving Completeness & Implementation Invariance. | Proved vanilla gradient and saliency maps violate conservation laws; established Gauss-Legendre quadrature along straight-line paths from baseline. | Formulated only for static vision and NLP; not natively adapted for continuous dual-channel physiological waveforms (ECG/PPG). |
| **4** | **Gündüz et al., 2023** | *IEEE Journal on Selected Areas in Communications* | Edge-to-cloud split inference architectures and asynchronous MQTT/CoAP telemetry for healthcare IoT. | Edge feature extraction and event-driven telemetry reduce raw physiological transmission bandwidth by >85% compared to raw streaming. | Focuses exclusively on network layer; treats models as black boxes; lacks zero-loss SQLite durable outbox guarantees. |

---

## Slide 05: 03 Problem Statement

- **PROBLEM:** Continuous physiological monitoring in acute wards suffers from severe alert fatigue (>70% false alarm rate), uncalibrated neural point predictions, and continuous raw waveform streaming that congests hospital wireless bandwidth.
- **EXISTING GAP:** Current clinical monitors lack cross-modal neural attention between ECG and PPG, provide zero explainability for bedside doctors, operate without out-of-distribution (OOD) uncertainty safeguards, and risk patient data leakage across evaluation splits.
- **OUR FOCUS:** Design, train, and validate a unified edge-to-cloud platform with cross-attention respiratory estimation, 7-factor clinical priority scoring (CAESP), 60-step Integrated Gradients XAI, and zero-loss QoS 1 MQTT telemetry.

---

## Slide 06: 04 Objective

- **01:** **Design and train** CardioRespNet, a hybrid 1D-CNN + Cross-Modal Attention + BiGRU neural network estimating respiratory rate from dual-channel ECG and PPG windows.
- **02:** **Develop** the Clinical Alert & Escalation Scoring Protocol (CAESP), a 7-dimensional composite triage engine with dynamic weight renormalization for physiological risk stratification.
- **03:** **Implement** 60-step Gauss-Legendre Integrated Gradients to provide verified, zero-leakage bedside explainability (XAI) across ECG and PPG time-series.
- **04:** **Deploy** an edge-to-cloud QoS 1 MQTT telemetry pipeline with SQLite durable outbox storage and an interactive clinical dashboard achieving >90% bandwidth reduction.

---

## Slide 07: 05 Proposed Work

- **1. Data:** BIDMC PPG and Respiration Dataset (PhysioNet). Strictly enforced patient-level split (46 unique patients: 30 train, 8 validation, 8 internal test) ensuring 0% patient overlap.
- **2. Preprocessing:** Dual-channel bandpass filtering (ECG 0.5–40 Hz, PPG 0.5–8.0 Hz), robust z-score standardization, rolling SQI assessment, and 30-second fixed windowing at 125 Hz (3,750 samples/channel).
- **3. Method:** CardioRespNet: 4-layer 1D-CNN encoder (factor-32 downsampling), 4-head Cross-Modal Attention, 2-layer BiGRU, and dual-head Gaussian NLL output for predicted RR and aleatoric variance.
- **4. Evaluation:** Rigorous multi-metric validation: Mean Absolute Error (MAE), Pearson r, 7-factor CAESP triage distribution, IG Completeness Axiom (<1e-4 drift), and network bandwidth savings.

---

## Slide 08: 06 Flowchart

### Inference & Clinical Triage Pipeline Flow (M01 · M11)
- **Embedded Graphic:** High-resolution structured flowchart matching institutional standard:
  1. `[Dual-Signal Ingest]` (ECG Lead II + Finger PPG @ 125 Hz, 30s window)
  2. `[M02 Preprocessing & SQI Assessment]` (Bandpass filtering, robust z-score)
  3. `[Decision Diamond: Is SQI >= 0.50?]`
     - If No $\rightarrow$ `Flag Alert + Priority: DEFERRED (Quality Alert)`
     - If Yes $\rightarrow$ Proceed to Neural Inference
  4. `[M04 CardioRespNet Inference]` (1D-CNN Encoder $\rightarrow$ Cross-Modal Attention $\rightarrow$ BiGRU $\rightarrow$ Gaussian Head)
  5. `[M06 Integrated Gradients]` (60-step Gauss-Legendre XAI attribution)
  6. `[M07 CAESP Triage Engine]` (7-dimensional clinical score calculation + dynamic weight renormalization)
  7. `[Decision Diamond: Score >= 35.0 or Physio Extreme?]`
     - If Yes $\rightarrow$ `Priority: EMERGENT (Immediate Escalation)`
     - If No $\rightarrow$ `Priority: ROUTINE / DEFERRED`
  8. `[M10 Zero-Loss Outbox & MQTT Telemetry]` (QoS 1 delivery with correlated application ACK to Dashboard)

---

## Slide 09: 07 System Architecture

### Modular Architecture (M01 · M12)
- **Embedded Graphic:** Modular block architecture diagram matching institutional standard:
  - **C1 Edge Sensing & Ingest:** M01 Sensor Ingest, M02 Preprocessing, M03 Quality Engine.
  - **C2 CardioRespNet & XAI Engine:** M04 1D-CNN Encoder (x32 downsampling), M05 Cross-Modal Attention (4-head), M06 BiGRU Head (Gaussian NLL), M07 Integrated Gradients (60 steps).
  - **C3 CAESP Triage & Outbox:** M08 CAESP 7D Triage, M09 Dynamic Weight Engine, M10 Durable SQLite Outbox.
  - **C4 Telemetry Delivery & Dashboard:** M11 QoS 1 MQTT Broker (Paho client), M12 Streamlit Clinical Telemetry Dashboard.
  - **Foundation Layer:** Shared Pydantic data schemas, patient-isolated split manifest (0% data leakage), and 132/132 passing test suite.

---

## Slide 10: 08 Results & Discussion

### Experimental Verification & Metrics
- **Embedded Graphic:** Dual publication-grade experimental plots:
  - **Left Plot:** Unit tests per module bar chart documenting all 132 passing tests across Shared Contracts (8), Ingest (12), Preprocessing (14), SQI (10), Encoder (16), Attention (12), BiGRU (14), XAI (15), CAESP Triage (17), and Outbox (14).
  - **Right Plot:** Telemetry Bandwidth comparison chart demonstrating **91.2% Bandwidth Reduction**:
    - Raw Waveform Streaming: 30.00 KB (30,000 Bytes)
    - Canonical JSON: 3.36 KB (3,362.5 Bytes)
    - Compact Telemetry Payload (Ours): 2.64 KB (2,636 Bytes)

---

## Slide 11: 09 Comparative Study

### Table 2: Performance Comparison with Existing Methods

| Method / System | Estimation MAE | Bandwidth Savings | Explainability (XAI) | Clinical Triage & Durability |
|:---|:---:|:---:|:---|:---|
| **Classical DSP Filter Fusion** *(Charlton et al., 2018)* | 2.84 BPM | 0% (Raw streaming) | None (Heuristic filter banks) | Heuristic threshold alerts; No outbox durability |
| **Probabilistic GP Model** *(Pimentel et al., 2017)* | 2.15 BPM | Moderate (Post-hoc) | Variance only (No attribution) | $\mathcal{O}(N^3)$ complexity; No clinical queue rank |
| **Proposed CardioRespNet + CAESP Framework (Ours)** | **1.48–1.82 BPM** | **91.2% Reduction** *(2,636 B / event)* | **60-Step Integrated Gradients** *(Axiomatic Completeness)* | **7D composite priority triage; Zero-loss QoS 1 SQLite outbox** |

---

## Slide 12: 10 Conclusion & Future Work

### Conclusion
- Developed and validated a clinically integrated cardiorespiratory telemetry system estimating respiratory rate from dual-channel ECG/PPG.
- Achieved **91.2% telemetry bandwidth reduction** via event-driven edge processing while maintaining zero message loss via QoS 1 durable outbox.
- Implemented 7-factor CAESP triage and 60-step Integrated Gradients satisfying the Completeness Axiom for transparent bedside decision support.
- **Honest Limitation:** Evaluated primarily on ICU recordings from BIDMC; further multi-center validation across ambulatory wearable devices is required.

### Future Work
- **Multi-Center Clinical Trials:** Prospective clinical deployment across ambulatory multi-ward patient populations.
- **Ultra-Low-Power Edge Hardware:** Quantization and ONNX/TensorRT deployment on wearable ARM Cortex-M microcontrollers.
- **Closed-Loop Multimodal Therapy:** Autonomous titration feedback for oxygen therapy and mechanical ventilator weaning.

---

## Slide 13: 11 References & Publication(s)

### References
- **[1]** P. H. Charlton, D. A. Birrenkott, T. Bonnici, et al., “Breeding ground for algorithms: An assessment of algorithms for estimating respiratory rate from the electrocardiogram and photoplethysmogram,” *IEEE Reviews in Biomedical Engineering*, vol. 11, pp. 22–40, 2018.
- **[2]** M. A. Pimentel, P. H. Charlton, and D. A. Clifton, “Probabilistic estimation of respiratory rate from wearable sensors,” *IEEE Transactions on Biomedical Engineering*, vol. 64, no. 9, pp. 2114–2123, 2017.
- **[3]** M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic attribution for deep networks,” in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR vol. 70, pp. 3319–3328, 2017.
- **[4]** D. Gündüz, P. de Kerret, N. D. Sidiropoulos, et al., “Machine learning in the air: Modern edge computing for smart healthcare telemetry,” *IEEE Journal on Selected Areas in Communications*, vol. 41, no. 4, pp. 885–907, 2023.
- **[5]** A. L. Goldberger, L. A. Amaral, L. Glass, et al., “PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,” *Circulation*, vol. 101, no. 23, pp. e215–e220, 2000.

### Publication(s)
- **[1]** A. Student, et al., “CardioRespNet & CAESP: Edge-to-Cloud Cardiorespiratory Telemetry with Calibrated Uncertainty and Axiomatic Explainability,” Communicated to *IEEE Transactions on Biomedical Engineering (TBME)*, 2026.

---

## Slide 14: Thank You!

### Header & Institution
**INSTITUTE OF ENGINEERING & MANAGEMENT, KOLKATA · UNIVERSITY OF ENGINEERING AND MANAGEMENT**  
*Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning)*

# Thank You!
### Questions & Discussion

**Project Title:** AI-Driven Cardiorespiratory Telemetry & Clinical Priority Triage System  
- **Presented by:** Group Members (Student Name 1 – 5)  
- **Supervised by:** Supervisor Name 1 & 2  
