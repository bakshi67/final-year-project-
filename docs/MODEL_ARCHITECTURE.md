# Model Architecture Specification: CardioRespNet

## 1. Architectural Overview & Research Rationale

`CardioRespNet` is a deep multimodal neural network designed for **Explainable Semantic Remote Patient Monitoring (RPM)**. Its primary clinical task is to estimate continuous respiratory rate (RR, in breaths per minute) and respiratory modulation directly from non-invasive cardiovascular waveforms (**ECG** and **PPG**), without ever receiving respiratory reference waveforms (impedance pneumography or capnography) as inputs.

```
                    ┌────────────────────────┐
                    │      ECG Waveform      │ (B, 1, 3750) @ 125 Hz
                    └───────────┬────────────┘
                                │
                    ┌───────────▼────────────┐
                    │     ECG 1D-CNN         │ (5x Conv1DBlock, Stride=2)
                    │  Feature Extractor     │ 32x Decimation
                    └───────────┬────────────┘
                                │ (B, 64, 118)
                                │
   ┌────────────────────────────┼────────────────────────────┐
   │                            │                            │
   │               ┌────────────▼───────────┐                │
   │               │   Cross-Modal MHA      │                │
   │               │ (ECG <-> PPG Exchange) │                │
   │               └────────────┬───────────┘                │
   │                            │ (B, 118, 128)              │
   │                            │                            │
   │                ┌───────────▼───────────┐                │
   │                │   Bidirectional GRU   │                │
   │                │   Temporal Encoder    │                │
   │                └───────────┬───────────┘                │
   │                            │ (B, 118, 128)              │
   │            ┌───────────────┼───────────────┐            │
   │            │ (Mean Pool)   │ (Mean Pool)   │ (Dense)    │
   │            ▼               ▼               ▼            │
   │    ┌───────────────┐┌─────────────┐┌──────────────┐     │
   │    │ Continuous RR ││  Aleatoric  ││ Resp Phase   │     │
   │    │ Regression    ││ Uncertainty ││ Profile Head │     │
   │    │ (B, 1) in bpm ││ (B, 1) log s││ (B, 118)     │     │
   │    └───────────────┘└─────────────┘└──────────────┘     │
   │                                                         │
                    ┌───────────▲────────────┐
                    │     PPG 1D-CNN         │ (5x Conv1DBlock, Stride=2)
                    │  Feature Extractor     │ 32x Decimation
                    └───────────┬────────────┘
                                │ (B, 64, 118)
                    ┌───────────┴────────────┐
                    │      PPG Waveform      │ (B, 1, 3750) @ 125 Hz
                    └────────────────────────┘
```

---

## 2. Modality-Specific Feature Extractors (`WaveformBranch1D`)

Both ECG and PPG branches use 5 sequential `Conv1DBlock` stages with **Residual Skip Connections**:
- Each `Conv1DBlock` consists of:
  - Conv1D ($k \in [3, 9]$, stride = 2, padding = $k // 2$) $\to$ BatchNorm1d $\to$ GELU $\to$ Conv1D ($k=3$, stride=1, padding=1) $\to$ BatchNorm1d $\to$ Dropout($p=0.15$).
  - Shortcut connection: $1\times 1$ Conv1d projection with stride=2 + BatchNorm1d (matching dimension changes).
- **ECG Kernel Hierarchy:** (7, 5, 5, 3, 3) across channels $[16, 32, 48, 64, 64]$.
- **PPG Kernel Hierarchy:** (9, 7, 5, 3, 3) across channels $[16, 32, 48, 64, 64]$ (wider initial receptive field for arterial pulse reflections).
- **Exact Decimation & Temporal Dimensions:**
  - Input: $T_0 = 3,750$ samples (30 seconds at 125 Hz).
  - Stage 1: $\lceil 3750 / 2 \rceil = 1,875$ frames.
  - Stage 2: $\lceil 1875 / 2 \rceil = 938$ frames.
  - Stage 3: $\lceil 938 / 2 \rceil = 469$ frames.
  - Stage 4: $\lceil 469 / 2 \rceil = 235$ frames.
  - Stage 5: $\lceil 235 / 2 \rceil = \mathbf{118 \text{ temporal frames}}$.
  - Total decimation factor: $2^5 = 32\times$.
  - Output tensor per modality: `(B, 64, 118)`.

---

## 3. Bidirectional Cross-Modal Attention (`CrossModalAttention`)

- **Input:** Transposed feature tokens `(B, 118, 64)`.
- **Heads:** 4 attention heads ($d_{\text{head}} = 16$).
- **Mechanism:**
  - ECG queries PPG keys/values: $\text{Attn}_{\text{ecg}\to\text{ppg}} = \text{MHA}(Q=\text{ECG}, K=\text{PPG}, V=\text{PPG})$.
  - PPG queries ECG keys/values: $\text{Attn}_{\text{ppg}\to\text{ecg}} = \text{MHA}(Q=\text{PPG}, K=\text{ECG}, V=\text{ECG})$.
  - LayerNorm with residual connection:
    $$\text{ECG}_{\text{fused}} = \text{LayerNorm}(\text{ECG} + \text{Attn}_{\text{ecg}\to\text{ppg}})$$
    $$\text{PPG}_{\text{fused}} = \text{LayerNorm}(\text{PPG} + \text{Attn}_{\text{ppg}\to\text{ecg}})$$
  - Concatenation along channel dimension:
    $Z_{\text{fused}} = [\text{ECG}_{\text{fused}} ; \text{PPG}_{\text{fused}}] \in \mathbb{R}^{B \times 118 \times 128}$.

---

## 4. Temporal Sequence Modeling & Multi-Task Output Heads

### Bidirectional GRU Sequence Encoder
- **Input Dimension:** 128 ($2 \times d_{\text{model}}$).
- **Hidden Dimension:** 64 per direction $\implies 128$ total hidden units.
- **Layers:** 2 layers with dropout ($p=0.15$).
- **Output:** `(B, 118, 128)`.
- **Global Temporal Pooling:** Mean pooling over temporal dimension $\implies$ `(B, 128)`.

### Multi-Task Prediction Heads
1. **Continuous Respiratory Rate (RR) Head:**
   - Architecture: Linear($128 \to 64$) $\to$ GELU $\to$ Dropout(0.20) $\to$ Linear($64 \to 1$).
   - Bounded physiological scaling:
     $$\hat{y}_{RR} = 4.0 + 56.0 \times \text{Sigmoid}(\text{raw\_out}) \in [4.0, 60.0] \text{ bpm}$$
   - Output shape: `(B, 1)`.
2. **Aleatoric Uncertainty Head:**
   - Architecture: Linear($128 \to 32$) $\to$ GELU $\to$ Linear($32 \to 1$).
   - Output: Scalar predictive log-variance $\log(\sigma^2) \in \mathbb{R}^{B \times 1}$, enabling heteroscedastic loss:
     $$\mathcal{L}_{\text{NLL}} = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(\sigma^2)$$
3. **Temporal Respiratory Phase Profile Head:**
   - Architecture: Conv1d(128 $\to$ 1, kernel_size=1) applied across the 118 temporal frames.
   - Output shape: `(B, 118)`.
   - **Ground-Truth Target Construction:**
     Constructed via `derive_respiratory_phase_target`: the 3,750-sample impedance pneumography reference waveform is downsampled to length 118 using Fourier interpolation (`scipy.signal.resample`) and standardized (zero-mean, unit-variance). This surrogate modulation target trains the network to retain cyclic respiratory phase information throughout its latent representation, directly anchoring downstream XAI explanations.

---

## 5. Parameter Count and Measured GPU Memory Footprint

### Parameter Count
- **Total Trainable Parameters:** **353,059 parameters**.
- **Model Checkpoint Size:** $\approx \mathbf{1.35 \text{ MB}}$ (FP32).

### GPU Memory on NVIDIA GeForce RTX 3050 A Laptop GPU (4,096 MB VRAM)

We empirically separate **measured inference memory** from **measured training memory**:

| Mode | Batch Size | Sequence Length | Measured Peak VRAM | % of 4 GB VRAM | Notes |
|---|:---:|:---:|:---:|:---:|---|
| **Inference (Eval)** | **8** | **3,750 (30s)** | **50.23 MB** | **1.23%** | `torch.no_grad()`, weights + forward activations only |
| **Training (Train)** | **8** | **3,750 (30s)** | **121.54 MB** | **2.97%** | Forward + backward autograd graph + AdamW states |
| **Training (Train)** | **16** | **3,750 (30s)** | **194.40 MB** | **4.75%** | Scaled batch size with gradient computation |
| **Training (Train)** | **32** | **3,750 (30s)** | **340.83 MB** | **8.32%** | Optimal throughput batch size; easily fits in $< 1 \text{ GB}$ |

---

## 6. Modality Ablation & XAI Readiness

`CardioRespNet` supports unimodal ablation without architecture modification:
- `forward(ecg=x, ppg=torch.zeros_like(x))` for ECG-only contribution testing.
- `forward(ecg=torch.zeros_like(x), ppg=x)` for PPG-only contribution testing.
- Differentiable end-to-end design allows direct application of **Integrated Gradients** (Captum) and **SHAP** gradient attribution directly back to input waveform sample space.
