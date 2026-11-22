# Training Methodology & Multi-Task Objective: CardioRespNet

## 1. Overview & Research Principles

Milestone 3B implements the supervised training and validation pipeline for `CardioRespNet`.
The experiment is executed strictly according to the approved research principles:
1. **Input Exclusivity:** Only non-invasive cardiovascular waveforms (**ECG Lead II** and **PPG Plethysmogram**, sampled synchronously at $125 \text{ Hz}$) enter the model.
2. **Contextual Numeric Separation:** $\text{SpO}_2$ (1 Hz numeric in BIDMC, absent in CapnoBase) is excluded from model inputs.
3. **Reference Isolation:** Respiratory waveforms (Impedance Pneumography in BIDMC, Capnography in CapnoBase) are strictly references. They are never fed into the waveform encoders.
4. **Partition Integrity:** Training uses only the **BIDMC Train partition** (30 patients, 37 recordings). Checkpoint selection and early stopping use only the **BIDMC Validation partition** (8 patients, 8 recordings).
5. **Frozen Benchmark Isolation:** The **BIDMC Internal Test partition** (8 patients, 8 recordings) and the **CapnoBase External Benchmark** (42 recordings) remain completely unexposed, untouched, and frozen.

---

## 2. Multi-Task Objective Formulation

The network is optimized using a dual-objective loss function combining continuous respiratory rate regression with uncertainty estimation and auxiliary temporal phase profile learning:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{rr}} \mathcal{L}_{\text{NLL}}(\hat{y}, y, \hat{s}) + \lambda_{\text{phase}} \mathcal{L}_{\text{MSE}}(\hat{\mathbf{p}}, \mathbf{p})$$

### 2.1 Continuous RR Regression: Gaussian Negative Log-Likelihood (NLL)
Rather than simple Mean Squared Error, the network outputs both the estimated respiratory rate $\hat{y} \in [4.0, 60.0]\text{ bpm}$ and the predictive log-variance $\hat{s} = \log(\hat{\sigma}^2)$.

To guarantee numerical stability during gradient updates, $\hat{s}$ is bounded via clamping:
$$\hat{s}_{\text{clamped}} = \text{clamp}(\hat{s}, s_{\min} = -4.0, s_{\max} = 4.0)$$
corresponding to standard deviation $\hat{\sigma} \in [e^{-2}, e^2] \approx [0.135, 7.389]\text{ bpm}$.

The elementwise Gaussian NLL loss is:
$$\ell_{\text{NLL}, i} = \frac{1}{2} \exp(-\hat{s}_{\text{clamped}, i}) (y_i - \hat{y}_i)^2 + \frac{1}{2} \hat{s}_{\text{clamped}, i}$$

### 2.2 Target Masking for Invalid Windows
Windows without valid ground-truth respiratory annotations (e.g., $< 2$ breath markers, or pure prolonged pauses without steady-state breathing) have their ground truth marked as `NaN` and are assigned mask $m_i = 0$.

The masked RR loss is normalized strictly over valid windows:
$$\mathcal{L}_{\text{NLL}} = \frac{\sum_{i=1}^B m_i \cdot \ell_{\text{NLL}, i}}{\sum_{i=1}^B m_i + \epsilon}$$
If a batch contains zero valid RR windows, $\mathcal{L}_{\text{NLL}} = 0$, ensuring zero spurious gradient corruption.

### 2.3 Auxiliary Respiratory Phase Profile Loss
The temporal phase head predicts a 1D surrogate modulation profile $\hat{\mathbf{p}} \in \mathbb{R}^{B \times 118}$ aligned with the model's latent temporal tokens ($32\times$ decimation at $125 \text{ Hz}$).

The target $\mathbf{p} \in \mathbb{R}^{B \times 118}$ is constructed by downsampling the 125 Hz reference impedance pneumography waveform to 118 frames via Fourier interpolation and standardizing to zero-mean, unit-variance ($z = (x - \mu) / \sigma$).

The masked MSE loss across valid phase targets is:
$$\mathcal{L}_{\text{MSE}} = \frac{\sum_{i=1}^B m_{\text{phase}, i} \cdot \frac{1}{118} \sum_{t=1}^{118} (\hat{p}_{i, t} - p_{i, t})^2}{\sum_{i=1}^B m_{\text{phase}, i} + \epsilon}$$

### 2.4 Loss Weights
- $\lambda_{\text{rr}} = 1.0$ (Primary objective)
- $\lambda_{\text{phase}} = 0.25$ (Auxiliary structural regularization)

---

## 3. Dataset, DataLoader & Partition Dimensions

The dataset pipeline is implemented in [src/models/dataset.py](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/src/models/dataset.py):

| Partition | Number of Recordings | Unique Patients | Total 30s Windows | Valid RR Targets | Invalid Targets | Valid Phase Targets | Role in Milestone 3B |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Train** | **37** | **30** | **1,147** | **1,147 (100%)** | 0 (0.0%) | **1,147 (100%)** | Model Parameter Optimization |
| **Validation** | **8** | **8** | **248** | **246 (99.2%)** | 2 (0.8%) | **248 (100%)** | Model Selection & Early Stopping |
| **Internal Test** | 8 | 8 | 248 | 248 (100%) | 0 (0.0%) | 248 (100%) | **FROZEN / UNTOUCHED** |
| **CapnoBase** | 42 | *Benchmark* | 1,302 | — | — | — | **FROZEN / UNTOUCHED** |

### Data Augmentation (Training Partition Only):
- Subtle amplitude scaling: Uniform $[0.95, 1.05\times]$.
- Subtle Gaussian noise: $\mathcal{N}(0, 0.01^2)$ added to normalized waveforms.
- Validation data is **never** augmented.

---

## 4. Optimization Hyperparameters

- **Architecture:** `CardioRespNet` (353,059 parameters, 1.35 MB checkpoint size)
- **Optimizer:** AdamW
  - Initial Learning Rate: $\eta = 1.0 \times 10^{-3}$
  - Weight Decay: $1.0 \times 10^{-4}$
- **Learning Rate Scheduler:** Cosine Annealing LR ($\eta_{\min} = 1.0 \times 10^{-5}$, $T_{\max} = 25$ epochs)
- **Batch Size:** 16 (empirically benchmarked at $< 200 \text{ MB}$ active VRAM on RTX 3050 Laptop GPU)
- **Gradient Clipping:** Max gradient norm capped at $1.0$ (`torch.nn.utils.clip_grad_norm_`)
- **Early Stopping:** Patience of 7 epochs monitored on Validation MAE
- **Random Seed:** 42 across Python, NumPy, PyTorch CPU, and PyTorch CUDA
