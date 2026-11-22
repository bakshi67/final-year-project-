# Explainable AI (XAI) Attribution & Modality Ablation Methodology

This document details the mathematical framework, experimental design, physiological grounding, empirical findings, and limitations for **Milestone 4** of the Final-Year Research Project: *"Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP"*.

---

## 1. Integrated Gradients Formulation & Completeness Axiom

### 1.1 Mathematical Formulation
To inspect the predictions of the trained **CardioRespNet** model, we implement the **Integrated Gradients (IG)** method (Sundararajan et al., *Axiomatic Attribution for Deep Networks*, ICML 2017).

For an input vector $x = (x_{\text{ecg}}, x_{\text{ppg}}) \in \mathbb{R}^{2 \times 3750}$ (representing 30 seconds of synchronized physiological waveforms sampled at 125 Hz) and a chosen reference baseline $x_0 = (x_{0,\text{ecg}}, x_{0,\text{ppg}})$, the attribution for feature index $i$ towards the scalar continuous respiratory rate prediction $F(x) \in [4.0, 60.0]$ bpm is defined by the path integral:

$$IG_i(x) = (x_i - x_{0,i}) \times \int_0^1 \frac{\partial F(x_0 + \alpha (x - x_0))}{\partial x_i} d\alpha$$

In numerical computation, this continuous integral is approximated using Gauss-Legendre quadrature across $m = 60$ interpolation steps:

$$IG_i^{\text{approx}}(x) = (x_i - x_{0,i}) \times \sum_{k=1}^m w_k \frac{\partial F(x_0 + \alpha_k (x - x_0))}{\partial x_i}$$

where $\alpha_k$ and $w_k$ are the Gauss-Legendre quadrature nodes and weights on the interval $[0, 1]$.

### 1.2 Unimodal Path Attribution with Alternate Modality Fixed
To analyze the sensitivity of the model to one input channel without altering the values of the other channel:
- **ECG Attribution (PPG held constant):** Baseline is set to $x_0 = (x_{0,\text{ecg}}, x_{\text{ppg}})$. Along the interpolation path $\alpha \in [0, 1]$, $x_\alpha = x_0 + \alpha(x - x_0) = (x_{0,\text{ecg}} + \alpha(x_{\text{ecg}} - x_{0,\text{ecg}}), x_{\text{ppg}})$. Because the PPG input is held constant at its observed value, $\frac{\partial x_{\alpha,\text{ppg}}}{\partial \alpha} = 0$, ensuring that path gradients isolate the model's sensitivity to ECG perturbations in the context of the observed PPG signal.
- **PPG Attribution (ECG held constant):** Baseline is set to $x_0 = (x_{\text{ecg}}, x_{0,\text{ppg}})$. Along the path, ECG is held constant at its observed value.
- **Joint Attribution:** Both modalities vary simultaneously from their baseline: $x_0 = (x_{0,\text{ecg}}, x_{0,\text{ppg}})$.

### 1.3 Axiomatic Completeness Verification
Integrated Gradients satisfies the **Completeness Axiom**, which states that the sum of attributions along the input dimensions equals the difference in function value between the input and the baseline:

$$\sum_{i=1}^{3750} IG_{i,\text{ecg}}(x) + \sum_{j=1}^{3750} IG_{j,\text{ppg}}(x) = F(x) - F(x_0)$$

The completeness residual is evaluated as:

$$\text{residual} = \sum_{i} IG_i(x) - (F(x) - F(x_0))$$

Across all tested validation windows under $m = 60$ Gauss-Legendre steps, the maximum observed residual was:

$$|\text{residual}| \le 0.000699 \text{ bpm} \quad (< 0.005\% \text{ relative error})$$

**Important Distinction:** A near-zero completeness residual verifies that the numerical path integration approximated the mathematical integral accurately. It does **not** validate clinical correctness, biological truth, or model fidelity.

---

## 2. Baseline Selection & Sensitivity Analysis

Selecting a reference baseline $x_0$ is critical in interpreting attributions on continuous physiological waveforms.

We evaluate two distinct baselines in the z-score normalized waveform space:

1. **Zero Baseline ($x_0 = \mathbf{0}$):**
   - In z-score normalized space ($\mu = 0, \sigma = 1$), a zero vector represents a constant flat line at the mean voltage level with zero temporal variation.
   - Represents the complete absence of dynamic physiological cardiac oscillations.
2. **Smoothed Reference Baseline:**
   - Generated via Gaussian filtering ($\sigma = 62.5$ samples = 0.50 s at 125 Hz).
   - Attenuates high-frequency cardiac pulses (QRS complexes, systolic peaks) while preserving ultra-low frequency trend and baseline drift.
   - Allows comparing model sensitivity to pulsatile dynamics versus slow baseline variation.

### Baseline Sensitivity Results
- When transitioning from Zero baseline to Smoothed baseline, the baseline prediction $F(x_0)$ shifts, and the attribution energy distribution changes measurably (difference $> 10^{-4}$ in max attribution).
- In ECG, attributions remain focused around the QRS complexes under both baselines, showing consistent gradient sensitivity to these high-amplitude events.
- In PPG, the Smoothed baseline absorbs much of the slow DC baseline wander, shifting attributions toward systolic pulse rise and amplitude variations.

---

## 3. Physiological Signal Grounding & Concentration Analysis

To examine how the model's gradient sensitivity aligns with temporal features of the cardiovascular waveforms, we correlate time-resolved attributions with detected signal landmarks.

### 3.1 ECG R-Peak Concentration Analysis
- **Landmark Detection:** R-peaks detected using `scipy.signal.find_peaks` with physiological constraints (minimum distance 0.40 s, corresponding to 150 bpm upper bound; prominence scaled to signal standard deviation).
- **Region of Interest (ROI):** Defined as $\pm 75\text{ ms}$ ($\pm 9$ samples at 125 Hz) around each detected R-peak.
- **Concentration Factor ($C$):**

  $$C = \frac{\sum_{t \in \text{ROI}} |IG(t)| / \sum_{t} |IG(t)|}{\text{Duration}_{\text{ROI}} / 30.0\text{ s}}$$

  A concentration factor $C > 1.0$ indicates that attribution mass is concentrated in the temporal vicinity of detected peaks relative to a uniform distribution.

### 3.2 PPG Systolic Pulse Peak Concentration Analysis
- **Landmark Detection:** Systolic peaks detected using `scipy.signal.find_peaks` with 0.40 s separation.
- **ROI:** Defined as $\pm 75\text{ ms}$ centered on each systolic peak.

### 3.3 Empirical Grounding Summary Table

| Window Role | Rec ID | Patient ID | RR Target (bpm) | RR Pred (bpm) | ECG Peak Count | ECG Conc Factor | ECG Peak Energy (%) | PPG Peak Count | PPG Conc Factor | PPG Peak Energy (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ordinary Breathing (Primary)** | `bidmc43` | `s29125` | 16.18 | 16.16 | 43 | **3.78x** | **82.3%** | 42 | **1.29x** | **27.4%** |
| **Prolonged Pause Window** | `bidmc46` | `s29866` | *Masked (Pause)* | 15.72 | 53 | **1.87x** | **50.2%** | 54 | **1.12x** | **30.6%** |
| **High Error (Tachypnea)** | `bidmc32` | `s17756` | 26.13 | 15.99 | 40 | **0.74x** | **15.0%** | 41 | **1.07x** | **22.1%** |
| **Ordinary Breathing (Secondary)** | `bidmc53` | `s32628` | 19.58 | 19.60 | 49 | **0.96x** | **23.8%** | 44 | **1.54x** | **34.3%** |

### 3.4 Scientific Interpretation & Physiological Limitations
1. **Attribution Sensitivity Around R-Peaks:**
   In window `bidmc43` (win 6), the model concentrates **82.3%** of its ECG attribution within the $\pm 75\text{ ms}$ windows around R-peaks (which occupy 21.8% of the duration), yielding a **3.78x** concentration factor.
   - *Scientific Interpretation:* This indicates that the network's output is highly sensitive to perturbations in the temporal regions containing QRS complexes.
   - *Physiological Mechanisms:* In physiology, respiratory modulation of ECG is known to manifest via Respiratory Sinus Arrhythmia (RSA, beat-to-beat interval variation) and Respiratory-Induced Amplitude Modulation (RIAM, chest cavity impedance changes affecting QRS vector amplitude).
   - *Crucial Caveat:* Attribution concentration around R-peaks **does not prove** that the model has learned RSA or RIAM. Attribution alone reflects gradient magnitude and input difference; it cannot isolate the underlying biological mechanism without controlled synthetic signal perturbation or ablation.
2. **Observed Failure Case (Tachypneic Outlier `bidmc32` win 7):**
   In this window, the true reference RR is 26.13 bpm, while the model predicted 15.99 bpm (error: 10.14 bpm).
   - In this window, the ECG concentration factor is lower (**0.74x**, with only 15.0% energy in R-peaks).
   - *Crucial Caveat:* While it is an empirical observation that this high-error window exhibits a more diffuse attribution pattern, this finding **must not be claimed as a definitive explanation of the failure mechanism**. The failure could arise from out-of-distribution breathing frequency, atypical morphology, noise in the numeric prior, or GRU latent dynamics.
3. **PPG Pulse Peaks, Respiratory Modulation, and Baseline Wander:**
   - In PPG, concentration factors around systolic peaks range between **1.07x and 1.54x**, with substantial attribution distributed across the pulse upstroke and diastolic troughs.
   - *Crucial Caveat:* While respiratory modulation of PPG occurs through pulse amplitude variation (RIPAM), pulse width variation (RIPWM), and baseline variation (RIIV), baseline wander in raw PPG is also heavily influenced by patient motion, venous hydrostatic shifts, and sensor slippage. We **do not claim** that baseline wander in these windows necessarily represents true respiratory information.

---

## 4. Controlled Inference-Time Modality Ablation

To evaluate the model's behavior when one input stream is unavailable at inference time, we conducted an ablation experiment across all 248 windows of the BIDMC validation partition.

### 4.1 Evaluated Conditions
1. **Bimodal:** Original ECG + Original PPG.
2. **ECG-Only Input:** ECG retained; PPG replaced with zero vector in normalized space.
3. **PPG-Only Input:** PPG retained; ECG replaced with zero vector in normalized space.
4. **Null Baseline:** Both ECG and PPG replaced with zero vectors.

### 4.2 Empirical Results (246 Valid Ground-Truth Windows)

| Condition | MAE (bpm) | RMSE (bpm) | Bias (bpm) | Std Error (bpm) | Mean Drift vs. Bimodal (bpm) | Median \|Drift\| (bpm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bimodal (ECG + PPG)** | **2.76** | **3.93** | **-1.15** | **3.76** | 0.00 | 0.00 |
| **ECG Only (PPG = 0)** | 2.33 | 3.38 | -0.05 | 3.38 | +1.11 | 1.11 |
| **PPG Only (ECG = 0)** | 3.01 | 4.29 | -2.47 | 3.51 | -1.32 | 0.96 |
| **Null Baseline (Both = 0)** | 2.45 | 3.64 | -1.35 | 3.38 | -0.20 | 1.07 |

### 4.3 Rigorous Scientific Interpretation & Methodological Limitations
1. **ECG-Only Lower MAE Does Not Establish Unimodal Superiority:**
   In this experiment, replacing PPG with zeros resulted in an MAE of 2.33 bpm compared to 2.76 bpm for the bimodal model.
   - This result **does not establish** that an independently trained ECG-only model is superior to a bimodal model.
   - The bimodal network was trained jointly with cross-modal attention. Zeroing out PPG at inference time induces a non-physiological covariate shift (out-of-distribution input).
2. **Null Baseline Performance Reflects Training Set Prior:**
   Under the Null Baseline (both inputs set to zero), the network outputs a constant scalar prediction of **16.78 bpm**.
   - The training set ground-truth mean is **17.33 bpm** (std 3.14 bpm).
   - The validation set ground-truth mean is **18.13 bpm** (std 3.38 bpm).
   - Predicting a constant value near the dataset mean ($\approx 16.78$ bpm) on a target distribution centered at 18.13 bpm mathematically produces an MAE of $\approx 2.45$ bpm.
   - In the ECG-only ablation, zeroing PPG shifted the model's predictions upward by $+1.11$ bpm, which happened to reduce the negative bias on this specific validation partition (bias moved from $-1.15$ to $-0.05$ bpm), thus lowering the MAE.
3. **Multimodal Fusion Is Not Proven Superior By This Experiment:**
   The present experiment demonstrates the model's inference-time response to missing inputs, but **does not establish that multimodal fusion improves performance** over unimodal baselines.
   - To make valid scientific claims regarding unimodal vs. multimodal superiority, **independently trained unimodal models** (trained strictly on ECG-only and PPG-only backbones) must be evaluated and compared under identical cross-validation conditions. This is planned as a future benchmark.

---

## 5. Cross-Modal Attention Analysis

### 5.1 Architecture & Extraction
The cross-modal attention block (`CrossModalAttention`) uses:
- 4 attention heads.
- Latent sequence length $L = 118$ frames (decimated by $32\times$ from 3,750 samples, $\approx 0.256$ s per frame).
- Bidirectional attention matrices extracted directly from PyTorch MultiheadAttention weights:
  - $\text{ECG} \to \text{PPG}$: shape `[B, 4, 118, 118]`
  - $\text{PPG} \to \text{ECG}$: shape `[B, 4, 118, 118]`
- All weights satisfy softmax normalization ($\sum_{j=1}^{118} A_{h,i,j} = 1.0$).

### 5.2 Observed Patterns & Methodological Limitations
- In the generated heatmaps, certain heads exhibit diagonal weight concentrations, while others show more distributed, diffuse weights across key frames.
- **Attention Is Not Causal Explanation:**
  In alignment with foundational machine learning literature (Jain & Wallace, *Attention is not Explanation*, NAACL 2019; Wiegreffe & Pinter, *Attention is not not Explanation*, EMNLP 2019):
  - Diagonal attention weight concentration **does not prove** that the model has learned pulse arrival time (PAT).
  - High attention dispersion or entropy **does not prove** respiratory-cycle tracking.
  - Attention weights reflect intermediate query-key dot-product routing, not feature necessity or counterfactual causality.
- Attention analysis is treated strictly as an exploratory model-inspection tool, separate from Integrated Gradients.

---

## 6. Artifact Inventory

All generated artifacts are preserved in `experiments/cardiorespnet_xai_v1/`:

1. [ecg_integrated_gradients.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/ecg_integrated_gradients.png) — Time-resolved ECG waveforms and IG attributions comparing Zero vs. Smoothed baselines across validation windows.
2. [ppg_integrated_gradients.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/ppg_integrated_gradients.png) — Time-resolved PPG waveforms and IG attributions comparing Zero vs. Smoothed baselines.
3. [ig_completeness_analysis.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/ig_completeness_analysis.png) — Axiomatic completeness verification showing $\sum \text{attr} \approx \Delta F$ with near-zero residuals.
4. [ecg_rpeak_attribution_analysis.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/ecg_rpeak_attribution_analysis.png) — 10-second zoomed ECG overlay highlighting detected R-peaks and $\pm 75\text{ ms}$ attribution ROI energy concentration.
5. [ppg_pulse_attribution_analysis.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/ppg_pulse_attribution_analysis.png) — 10-second zoomed PPG overlay highlighting detected systolic pulse peaks and ROI energy concentration.
6. [modality_ablation_comparison.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/modality_ablation_comparison.png) — Grouped comparison of MAE, RMSE, Bias, and Prediction Drift across the 4 ablation conditions on 248 validation windows.
7. [cross_modal_attention_maps.png](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/cross_modal_attention_maps.png) — Heatmaps of all 4 attention heads across 118 latent frames.
8. [xai_metrics.json](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/xai_metrics.json) — Full numerical metrics for attributions, completeness residuals, peak groundings, and attention metrics.
9. [modality_ablation_metrics.json](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/modality_ablation_metrics.json) — Full numerical validation results for bimodal, ECG-only, PPG-only, and null baseline conditions.
10. [selected_validation_windows.json](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/selected_validation_windows.json) — Metadata, recording IDs, patient IDs, window indices, targets, and predictions for selected validation cases.
11. [xai_methodology.md](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_xai_v1/xai_methodology.md) — Self-contained experimental methodology document in the experiment folder.
