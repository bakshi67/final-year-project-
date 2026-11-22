# Leakage-Safe Multimodal Experiment & Validation Protocol

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring  
**Design Phase:** Milestone 2B — Multimodal Dual-Dataset Protocol  
**Date:** 2026-11-20

---

## 1. Research Strategy & Dataset Roles

To ensure clinical reproducibility and prevent data leakage, the framework employs a strict dual-dataset partition:

| Dimension | Dataset A: BIDMC (PhysioNet) | Dataset B: CapnoBase (Borealis) |
| :--- | :--- | :--- |
| **Role** | Model Development, Architecture Search, Pretraining, and Internal Validation | **Frozen External Benchmark ONLY** (Strictly Held-Out) |
| **Number of Records** | 53 records (ICU stays) | 42 records (Pediatric & Adult surgical cases) |
| **Duration per Record** | 8 minutes (480.008 s, 60,001 samples) | 8 minutes (480.000 s, 144,001 samples) |
| **Native Waveform Fs** | 125.0 Hz | 300.0 Hz |
| **Reference Respiration**| **Impedance Pneumography (RESP)** | **Capnography / Airway $CO_2$ ($co2\_y$)** |
| **Annotation Source** | 2 Independent Human Annotators | Multidisciplinary Expert Consensus Panel |
| **Reference Blood Oxygen**| **$\text{SpO}_2$ (1 Hz Numeric)** | Not present / N/A |
| **Permitted Usage** | Train / Val / Internal Test | **Zero Training, Zero Hyperparameter Tuning, Zero Architecture Search** |

---

## 2. Leakage Prevention Protocol

### Rule 1: No Cross-Dataset Contamination
Under no circumstance will CapnoBase records, windows, or features be present in the training or hyperparameter search loop.

### Rule 2: Patient-Level / Recording-Level Stratified Splitting on BIDMC
In the BIDMC dataset, each recording corresponds to a distinct ICU stay extracted from MIMIC-II. To avoid temporal data leakage (where consecutive overlapping windows from the same recording appear in both training and test sets), **all splits are performed at the recording/patient level**:
- **BIDMC Train Set:** 37 recordings (~70%)
- **BIDMC Validation Set:** 8 recordings (~15%)
- **BIDMC Internal Test Set:** 8 recordings (~15%)
*Stratification Criteria:* Distribution of median heart rate, presence of sensor dropouts (e.g. `bidmc19` allocated to test to evaluate robust error rejection), and ventilation characteristics.

### Rule 3: Frozen Weights for External Benchmark
Once model architectures, weights, temperature scaling parameters, and feature scaling statistics are finalized on BIDMC, all parameters are **frozen**. The frozen checkpoint is then evaluated once on CapnoBase without fine-tuning.

---

## 3. Discrepancy Between Reference Modalities

A core scientific contribution of this framework is recognizing that **impedance respiration** and **capnography** measure distinct physiological phenomena:
1. **Impedance Pneumography (BIDMC):** Measures thoracic dimensional expansion and trans-thoracic electrical impedance. It is sensitive to cardiac artifact oscillations, motion, and chest wall expansion, but does not measure gas exchange directly.
2. **Capnography (CapnoBase):** Measures actual exhaled partial pressure of carbon dioxide ($P_{et}CO_2$) at the airway. It represents true alveolar ventilation and gas exchange, but requires an intubation tube or nasal cannula.

*Methodological Rule:* Reference breath events from impedance and capnography will **never be pooled or treated as interchangeable labels**. Results on BIDMC and CapnoBase are analyzed and reported as separate experimental findings.

---

## 4. Estimation Targets & Task Formulation

### Task 1: Continuous Respiratory Rate (RR) Estimation
- **Input:** Synchronized 32-second sliding windows of PPG (and ECG) sampled at target resolution.
- **Target:** Mean Respiratory Rate in breaths per minute (bpm).
- **Ground Truth:** Derived from inter-breath intervals ($IBI$) of expert-annotated breaths:
  $$\text{RR}_{\text{ref}} = \frac{60}{\text{median}(IBI)} \quad [\text{breaths/min}]$$

### Task 2: Breath-Event Detection (Temporal Segmentation)
- **Target:** Temporal detection of individual inspiratory/expiratory onsets.
- **Tolerance Window:** Event match within $\pm 0.75\text{ s}$ of reference annotation.

### Task 3: Signal Quality & Dropout Rejection
- **Target:** Correct rejection of corrupted epochs ($\text{SQI} < 0.50$ or sensor dropout) rather than outputting erroneous physiological numbers.

---

## 5. Quantitative Evaluation Metrics

### For Continuous RR Estimation:
1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |\widehat{\text{RR}}_i - \text{RR}_{i,\text{ref}}|$$
2. **Root Mean Square Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (\widehat{\text{RR}}_i - \text{RR}_{i,\text{ref}})^2}$$
3. **Bland-Altman Agreement:**
   $$\text{Mean Bias } d = \frac{1}{N} \sum (y_i - \hat{y}_i), \quad \text{Limits of Agreement (LoA)} = d \pm 1.96 \cdot \text{SD}$$
4. **Pearson Correlation ($r$) and 2-SD Error Percentage.**

### For Breath-Event Analysis:
1. **Sensitivity / Recall ($Se$):** $\frac{TP}{TP + FN}$
2. **Positive Predictive Value / Precision ($PPV$):** $\frac{TP}{TP + FP}$
3. **F1-Score:** $2 \cdot \frac{Se \cdot PPV}{Se + PPV}$

---

## 6. Dataset Limitations & Mitigation

1. **Small Sample Sizes (53 BIDMC, 42 CapnoBase):**
   - *Limitation:* Deep networks run the risk of overfitting when trained on small patient counts.
   - *Mitigation:* Heavy use of 1D spatial weight sharing (CNN backbones), dropout ($p=0.3$), L2 weight decay, and self-supervised/unsupervised feature extractors.
2. **Different Native Sampling Frequencies (125 Hz vs 300 Hz):**
   - *Limitation:* Direct application of weights trained on 125 Hz to 300 Hz data causes temporal scaling distortion.
   - *Mitigation:* A standardized resampling stage will resample CapnoBase waveform inputs from 300 Hz to 125 Hz using polyphase zero-phase filtering (`scipy.signal.resample_poly`) during evaluation, matching the receptive field of the frozen model.
3. **Missing $\text{SpO}_2$ in CapnoBase:**
   - *Limitation:* CapnoBase contains ECG, PPG, and $CO_2$, but no pulse oximetry $\text{SpO}_2$ numeric.
   - *Mitigation:* The multi-modal architecture's attention mechanism supports modality dropout (ablation); during CapnoBase external evaluation, the $\text{SpO}_2$ branch is masked/zeroed out with missing-indicator flags to test cross-modal adaptability.
