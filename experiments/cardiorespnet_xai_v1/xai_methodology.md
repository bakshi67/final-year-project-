# CardioRespNet Explainable AI (XAI) & Modality Ablation Methodology

This document summarizes the mathematical formulation, experimental design, physiological grounding, empirical findings, and limitations for **Milestone 4** of the Explainable Semantic Communication Framework.

---

## 1. Integrated Gradients Formulation & Completeness Axiom

### 1.1 Mathematical Definition
Integrated Gradients (Sundararajan et al., 2017) attributes the continuous respiratory rate prediction $F(x) \in [4.0, 60.0]$ bpm of CardioRespNet back to individual time-domain samples of the physiological input waveforms $x = (x_{\text{ecg}}, x_{\text{ppg}}) \in \mathbb{R}^{2 \times 3750}$ (30 seconds at 125 Hz).

For input feature $i$ and baseline $x_0$:
$$IG_i(x) = (x_i - x_{0,i}) \times \int_0^1 \frac{\partial F(x_0 + \alpha (x - x_0))}{\partial x_i} d\alpha$$

Approximated numerically via Gauss-Legendre quadrature with $m = 60$ interpolation steps.

### 1.2 Unimodal Attribution with Alternate Modality Fixed
- **ECG Attribution (PPG held constant):** Baseline is set to $(x_{0,\text{ecg}}, x_{\text{ppg}})$. Holding PPG constant ensures $\frac{\partial x_{\alpha,\text{ppg}}}{\partial \alpha} = 0$, isolating sensitivity to ECG perturbations in the presence of the observed PPG signal.
- **PPG Attribution (ECG held constant):** Baseline is set to $(x_{\text{ecg}}, x_{0,\text{ppg}})$.
- **Joint Attribution:** Baseline is set to $(x_{0,\text{ecg}}, x_{0,\text{ppg}})$.

### 1.3 Axiomatic Completeness Verification
The completeness axiom states that:
$$\sum_{i=1}^{3750} IG_i(x) = F(x) - F(x_0)$$

The completeness residual is evaluated as:
$$\text{residual} = \sum_{i} IG_i(x) - (F(x) - F(x_0))$$

Across all evaluated validation windows, the maximum observed residual was $\le 0.000699$ bpm ($< 0.005\%$ relative error), confirming numerical integration accuracy.
*Note:* A near-zero completeness residual validates numerical path convergence, not biological accuracy or clinical validity.

### 1.4 Baseline Selection & Sensitivity
Two baselines are evaluated in z-score normalized input space:
1. **Zero Baseline ($x_0 = \mathbf{0}$):** Constant flat-line signal at the window's mean voltage level, representing the complete absence of cardiac dynamic cycles.
2. **Smoothed Reference Baseline:** A Gaussian-filtered waveform ($\sigma = 62.5$ samples = 0.50 s at 125 Hz), which attenuates high-frequency cardiac pulses while retaining slow baseline variation.

---

## 2. Physiological Signal Grounding & Concentration Analysis

To investigate how model sensitivity aligns with cardiovascular waveform morphology, attributions were correlated with detected signal landmarks:
- **ECG R-Peaks:** Detected using `scipy.signal.find_peaks` with physiological separation of 0.40 s ($\le 150$ bpm). Region of Interest (ROI) defined as $\pm 75\text{ ms}$ ($\pm 9$ samples) centered on each peak.
- **PPG Systolic Peaks:** Detected via pulse prominence with 0.40 s separation; ROI defined as $\pm 75\text{ ms}$.
- **Attribution Concentration Factor ($C$):** Ratio of attribution energy in the ROI to the temporal duration fraction of the ROI:
  $$C = \frac{\sum_{t \in \text{ROI}} |IG(t)| / \sum_{t} |IG(t)|}{\text{Duration}_{\text{ROI}} / 30.0\text{ s}}$$
  A factor $C > 1.0$ indicates preferential attribution concentration around detected peaks.

### Empirical Grounding Results

| Window Role | Rec ID | Patient ID | RR Target (bpm) | RR Pred (bpm) | ECG Peak Count | ECG Conc Factor | ECG Peak Energy (%) | PPG Peak Count | PPG Conc Factor | PPG Peak Energy (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ordinary Primary** | `bidmc43` | `s29125` | 16.18 | 16.16 | 43 | **3.78x** | **82.3%** | 42 | **1.29x** | **27.4%** |
| **Prolonged Pause** | `bidmc46` | `s29866` | *Masked (Pause)* | 15.72 | 53 | **1.87x** | **50.2%** | 54 | **1.12x** | **30.6%** |
| **High Error (Tachypnea)** | `bidmc32` | `s17756` | 26.13 | 15.99 | 40 | **0.74x** | **15.0%** | 41 | **1.07x** | **22.1%** |
| **Ordinary Secondary** | `bidmc53` | `s32628` | 19.58 | 19.60 | 49 | **0.96x** | **23.8%** | 44 | **1.54x** | **34.3%** |

### Scientific Limitations & Cautious Interpretation:
- **Attribution Sensitivity Around R-Peaks:** In window `bidmc43` (win 6), the model concentrates 82.3% of ECG attribution within the $\pm 75\text{ ms}$ R-peak ROI (concentration factor 3.78x). While Respiratory Sinus Arrhythmia (RSA) and Respiratory-Induced Amplitude Modulation (RIAM) are biologically plausible mechanisms that impart respiratory information onto the ECG, attribution concentration around R-peaks **does not prove that the model has learned RSA or RIAM**. Attribution solely identifies gradient sensitivity to those temporal regions; it cannot isolate the physiological mechanism without controlled signal manipulation.
- **Observed Failure Case (`bidmc32` win 7):** In this tachypneic window (target 26.13 bpm, predicted 15.99 bpm), the ECG concentration factor is lower (0.74x, with 15.0% energy in R-peaks). We document this pattern as an observed failure case; we **do not claim** that the attribution pattern definitively explains the failure mechanism.
- **PPG Pulse Peaks and Baseline Wander:** Concentration factors around systolic pulse peaks range from 1.07x to 1.54x. While respiratory modulation of PPG occurs via pulse amplitude, width, and baseline variation, baseline wander in clinical PPG is also heavily affected by patient movement and venous pooling. We **do not claim** that baseline wander necessarily represents respiratory information.

---

## 3. Controlled Inference-Time Modality Ablation

Evaluated across all 248 windows (246 valid ground-truth targets) of the BIDMC validation partition:
- **Bimodal (ECG + PPG):** MAE = **2.76 bpm**, RMSE = **3.93 bpm**, Bias = **-1.15 bpm**, Std Err = **3.76 bpm**
- **ECG-Only Input (PPG = 0):** MAE = **2.33 bpm**, RMSE = **3.38 bpm**, Bias = **-0.05 bpm**, Mean Shift = **+1.11 bpm**
- **PPG-Only Input (ECG = 0):** MAE = **3.01 bpm**, RMSE = **4.29 bpm**, Bias = **-2.47 bpm**, Mean Shift = **-1.32 bpm**
- **Null Baseline (Both = 0):** MAE = **2.45 bpm**, RMSE = **3.64 bpm**, Bias = **-1.35 bpm**, Constant Prediction = **16.78 bpm**

### Critical Methodological Insights & Limitations:
1. **ECG-Only Lower MAE Does Not Establish Unimodal Superiority:** In this experiment, replacing PPG with zeros produced an MAE of 2.33 bpm vs. 2.76 bpm for bimodal. This **does not establish** that an independently trained ECG-only model is superior. Zeroing an input modality at inference time introduces an out-of-distribution (OOD) covariate shift that the jointly trained model never saw during training.
2. **Null Baseline Performance Reflects Training Prior:** Under the Null Baseline, the network outputs a constant scalar of 16.78 bpm. The training ground-truth mean is 17.33 bpm (std 3.14 bpm), and the validation ground-truth mean is 18.13 bpm (std 3.38 bpm). A constant prediction near the training mean achieves an apparent MAE of 2.45 bpm on this validation set simply through regression towards the prior. In the ECG-only ablation, zeroing PPG shifted predictions upward by +1.11 bpm, counteracting the bimodal model's negative bias on this specific partition (-1.15 to -0.05 bpm) and lowering MAE.
3. **Multimodal Fusion Is Not Proven Superior By This Experiment:** This experiment evaluates inference-time input reliance, but **does not establish that multimodal fusion improves performance** over unimodal models. Valid comparison requires training dedicated unimodal models (planned for future work).

---

## 4. Cross-Modal Attention Analysis

Inspection of the 4 attention heads across the 118 latent frames (decimated by $32\times$, $\approx 0.256$ s per frame):
- Bidirectional attention weights ($\text{ECG} \to \text{PPG}$ and $\text{PPG} \to \text{ECG}$) satisfy softmax normalization ($\sum_j A_{h,i,j} = 1.0$).
- Certain heads exhibit localized diagonal concentration, while others show distributed weights across key frames.
- **Attention Is Not Causal Explanation:**
  - Diagonal attention **does not prove** pulse arrival time learning.
  - Diffuse attention or high entropy **does not prove** respiratory cycle learning.
  - Attention weights reflect intermediate query-key dot-product routing, not feature necessity or counterfactual causality.
- Attention analysis serves as an exploratory structural inspection technique, kept strictly distinct from Integrated Gradients.
