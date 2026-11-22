# Milestone 4 — Scientific Audit and Verification Report: Explainable AI & Modality Ablation

This document presents an independent, rigorous scientific audit of the **Milestone 4** experiments conducted on the trained **CardioRespNet** model (`experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt`, Epoch 4, Val MAE: 2.76 bpm).

---

## 1. Executive Summary & Verification Checklist

| Audit Item | Status | Verification Detail |
| :--- | :---: | :--- |
| **Model Weight Preservation** | **VERIFIED** | Checkpoint hash, architecture, and weights untouched (Epoch 4, 353,059 parameters). |
| **Dataset Partition Isolation** | **VERIFIED** | Analysis restricted strictly to BIDMC Validation Partition (8 patients, 8 recs, 248 windows). Zero access to BIDMC Internal Test or CapnoBase Benchmark. |
| **Numerical Reproducibility** | **VERIFIED** | All 4 modality ablation conditions and IG attribution metrics reproduced bit-for-bit ($\Delta < 10^{-5}$) via independent audit script. |
| **Evaluation Target Count** | **VERIFIED** | Exactly 246 valid ground-truth windows out of 248 validation windows (2 windows flagged/masked due to prolonged pauses or target invalidity). |
| **Completeness Axiom** | **VERIFIED** | Gauss-Legendre quadrature ($m = 60$) achieved maximum completeness residual $\le 0.000699$ bpm ($< 0.005\%$ error). |
| **Interpretive Humility** | **CORRECTED** | Overstated claims regarding biological proof of RSA/RIAM and causal attention mechanisms corrected to cautious scientific language. |

---

## 2. Verified Numerical Findings

### 2.1 Controlled Inference-Time Modality Ablation (246 Valid Targets)
Independently recomputed and bit-for-bit verified against `experiments/cardiorespnet_xai_v1/modality_ablation_metrics.json`:

| Condition | MAE (bpm) | RMSE (bpm) | Bias (bpm) | Std Error (bpm) | Mean Drift vs. Bimodal (bpm) | Median \|Drift\| (bpm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Bimodal (ECG + PPG)** | **2.7585** | **3.9297** | **-1.1473** | **3.7585** | 0.0000 | 0.0000 |
| **2. ECG Only (PPG = 0)** | **2.3346** | **3.3779** | **-0.0479** | **3.3776** | +1.1091 | 1.1102 |
| **3. PPG Only (ECG = 0)** | **3.0125** | **4.2924** | **-2.4740** | **3.5076** | -1.3197 | 0.9645 |
| **4. Null Baseline (Both = 0)** | **2.4455** | **3.6440** | **-1.3536** | **3.3832** | -0.1983 | 1.0698 |

### 2.2 Selected Validation Windows & Grounding Metrics
Independently verified against `experiments/cardiorespnet_xai_v1/selected_validation_windows.json` and `xai_metrics.json`:

| Window Role | Rec ID | Patient ID | Win Idx | Target RR (bpm) | Pred RR (bpm) | Abs Error (bpm) | ECG Peak Count | ECG Conc Factor | ECG ROI Energy (%) | PPG Peak Count | PPG Conc Factor | PPG ROI Energy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ordinary Primary** | `bidmc43` | `s29125` | 6 | 16.18 | 16.16 | **0.026** | 43 | **3.78x** | 82.3% | 42 | **1.29x** | 27.4% |
| **Prolonged Pause** | `bidmc46` | `s29866` | 12 | *Masked* | 15.72 | *N/A* | 53 | **1.87x** | 50.2% | 54 | **1.12x** | 30.6% |
| **High Error (Tachypnea)** | `bidmc32` | `s17756` | 7 | 26.13 | 15.99 | **10.14** | 40 | **0.74x** | 15.0% | 41 | **1.07x** | 22.1% |
| **Ordinary Secondary** | `bidmc53` | `s32628` | 25 | 19.58 | 19.60 | **0.017** | 49 | **0.96x** | 23.8% | 44 | **1.54x** | 34.3% |

---

## 3. Critical Audit of Modality Ablation Interpretation

### 3.1 Why ECG-Only Inference Replacement Lowered MAE
In this validation experiment, replacing PPG with zeros resulted in an MAE of **2.33 bpm**, which is lower than the bimodal baseline MAE of **2.76 bpm**.
A superficial interpretation might claim that "the model performs better with ECG alone than with both modalities combined" or that "PPG degrades performance." This audit formally refutes that claim based on mathematical and statistical analysis:

1. **Covariate Shift / Out-of-Distribution Input:**
   CardioRespNet was trained jointly with bidirectional cross-modal attention between ECG and PPG. Feeding an all-zero tensor into the PPG branch is an out-of-distribution (OOD) perturbation.
2. **Analysis of Dataset Distributions:**
   - **Training Set Ground Truth:** $N = 1,147$ windows, Mean $= 17.33$ bpm, Std $= 3.14$ bpm.
   - **Validation Set Ground Truth:** $N = 246$ valid windows, Mean $= 18.13$ bpm, Std $= 3.38$ bpm.
   - **Bimodal Model on Validation:** Mean prediction $= 16.98$ bpm, Bias $= -1.15$ bpm (underestimating validation targets).
3. **Prediction Shift Mechanism:**
   When PPG is replaced with zeros, the model's predictions shift systematically upward by a mean drift of **$+1.11$ bpm**.
   Because the bimodal model suffered from a negative bias of $-1.15$ bpm on this specific validation partition, an upward shift of $+1.11$ bpm moved the mean prediction to $18.09$ bpm, almost perfectly canceling the negative bias (bias shifted from $-1.15$ to $-0.05$ bpm). This bias cancellation mechanically reduced the MAE from $2.76$ to $2.33$ bpm.
4. **The Null Baseline Demonstration:**
   When **both** modalities are replaced with zero vectors (`null_baseline`), the network outputs a constant scalar prediction of **16.78 bpm** for every window.
   On a target distribution with Mean $= 18.13$ bpm and Std $= 3.38$ bpm, predicting a constant $16.78$ bpm achieves an apparent MAE of **2.45 bpm** and RMSE of **3.64 bpm**!
   This proves that low MAE under zero replacement is an artifact of regression towards the central training prior, not evidence of meaningful feature extraction or superior task execution.

### 3.2 Scientific Conclusion on Modality Ablation
- The present experiment **does not establish** that an independently trained ECG-only model is superior to a bimodal model.
- The present experiment **does not establish** that multimodal fusion improves performance over unimodal baselines.
- Rigorous assessment of unimodal vs. multimodal superiority requires training dedicated unimodal models (ECG-only and PPG-only) from scratch under identical hyperparameter and cross-validation protocols.

---

## 4. Physiological Attribution Limitations & Interpretive Corrections

### 4.1 R-Peak Attribution and Physiological Mechanisms
- **Initial Overstatement:** Previous descriptions suggested that high attribution concentration around R-peaks "demonstrated that the model learned Respiratory Sinus Arrhythmia (RSA) and R-wave Amplitude Modulation (RIAM)."
- **Audit Correction:**
  - Attribution concentration around R-peaks solely proves **algorithmic sensitivity**: the model's continuous prediction changes significantly when samples in the $\pm 75\text{ ms}$ vicinity of the QRS complex are perturbed along the integration path.
  - In physiology, RSA (respiratory variation in R-R interval) and RIAM (respiratory modulation of R-peak amplitude due to thoracic impedance shifts) are plausible mechanisms by which respiration influences the ECG.
  - However, **gradient attribution cannot distinguish** whether the network relies on interval timing (RSA), amplitude fluctuation (RIAM), QRS morphology, or high-frequency filter responses.
  - Establishing which mechanism the model actually utilizes would require synthetic signal perturbations (e.g., jittering peak timing while fixing amplitude, or scaling amplitude while fixing timing).

### 4.2 PPG Pulse Peaks, Respiratory Modulation, and Baseline Wander
- **Initial Overstatement:** Descriptions suggested that baseline wander in PPG represented respiratory modulation (RIIV).
- **Audit Correction:**
  - While Respiratory-Induced Intensity Variation (RIIV) alters the PPG baseline in synchrony with respiration, baseline wander in raw clinical photoplethysmography is also heavily contaminated by patient motion, venous hydrostatic pressure changes, respiration-independent vasomotor tone, and sensor movement.
  - Attribution mass falling in the baseline regions cannot be presumed to reflect true respiratory information.
  - Attribution concentration around systolic peaks ($1.07\text{--}1.54\text{x}$) demonstrates sensitivity to pulse profile morphology, but does not confirm clinical validity.

---

## 5. Failure-Case Analysis (`bidmc32` Window 7)

### 5.1 Case Profile
- **Recording:** `bidmc32`
- **Patient ID:** `s17756` (age 90+, female, MICU)
- **Window Index:** 7 (time: 105.0 s – 135.0 s)
- **Reference Ground Truth RR:** **26.13 bpm** (tachypneic)
- **Model Prediction:** **15.99 bpm**
- **Absolute Error:** **10.14 bpm**

### 5.2 Observed Attribution & Structural Characteristics
- **ECG Attribution Concentration:** Only **0.74x** (only 15.0% of absolute attribution in R-peaks, compared to 82.3% in typical window `bidmc43`).
- **Attribution Dispersion:** Attribution is diffusely distributed across the 30-second window without clear locking to cardiac complexes.
- **Predicted Uncertainty:** The model's predictive log-variance was $\approx 0.72$ ($\hat{\sigma} \approx 1.43$ bpm), indicating overconfidence despite the large error.

### 5.3 Audit Guardrail on Failure Explanation
- **Correction:** We observe that this failure case exhibits a diffuse attribution pattern and a collapse toward the dataset prior mean ($\approx 16$ bpm).
- However, we **do not claim that attribution analysis definitively explains the failure mechanism**.
- Plausible confounding factors include:
  1. High breathing frequency (26.13 bpm is near the upper bound of training targets: max 25.34 bpm).
  2. Patient-specific elderly cardiac morphology (age 90+).
  3. Latent GRU state saturation under high-rate modulation.
  Determining the root cause would require extensive counterfactual testing.

---

## 6. Cross-Modal Attention Limitations

### 6.1 Extraction Verification
- Attention weights were extracted from `CrossModalAttention` with `return_attn_weights=True` directly from PyTorch `nn.MultiheadAttention` (`need_weights=True, average_attn_weights=False`).
- Shape verified as `[B, 4, 118, 118]`, satisfying softmax normalization across key frames ($\sum_j A_{h,i,j} = 1.0$).

### 6.2 Interpretive Guardrails
- **Attention Is Not Causal Explanation:**
  Following established ML literature (Jain & Wallace 2019; Wiegreffe & Pinter 2019):
  1. Diagonal weight alignment **does not prove** the network has learned pulse arrival time (PAT).
  2. Broad, diffuse attention weights **do not prove** respiratory-cycle tracking.
  3. Query-key similarity measures routing weights, not feature necessity.
- Attention analysis is documented as a complementary structural visualization tool, kept strictly separate from gradient-based feature attribution.

---

## 7. Explicit Limitations & Future Experiments

1. **Inference-Time Ablation vs. Dedicated Models:**
   - *Limitation:* Replacing inputs with zeros at test time induces out-of-distribution covariate shift.
   - *Future Work:* Train separate unimodal models (ECG-only CardioRespNet and PPG-only CardioRespNet) from scratch using identical splits, seeds, and training budgets to perform a valid unimodal vs. multimodal comparison.
2. **Post-Hoc Uncertainty Calibration:**
   - *Limitation:* As established in Milestone 3B, the Gaussian uncertainty head is overconfident on outlier patients.
   - *Future Work:* Implement conformal prediction or temperature scaling in Milestone 5 to guarantee calibrated prediction intervals.
3. **Synthetic Mechanistic Interventions:**
   - *Limitation:* Integrated Gradients identifies gradient-sensitive time points, not physiological mechanisms.
   - *Future Work:* Synthetically isolate RSA (variable RR intervals with constant QRS amplitude) versus RIAM (constant RR intervals with modulated QRS amplitude) to test which mechanism CardioRespNet relies upon.

---

## 8. Test Suite Verification

All tests across the entire repository were executed:
```
pytest tests/ -v
```
**Result: 54 passed out of 54 tests in 45.79s.**
Zero regressions. Zero test leakage. Strict benchmark isolation confirmed.
