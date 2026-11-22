# Milestone 3B: CardioRespNet Experiment Results & Post-Training Audit

## 1. Executive Summary & Audit Verification

The first reproducible supervised training experiment for `CardioRespNet` was completed and audited:
- **Experiment Identifier:** `cardiorespnet_bidmc_v1`
- **Model Checkpoint:** [experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt) (4.47 MB)
- **Best Validation Checkpoint:** **Epoch 4**
- **Independent Verification:** Reloading the saved checkpoint reproduces validation metrics down to floating-point precision on CUDA:
  - **Validation MAE:** **2.76 bpm** (exact recomputed: $2.7585\text{ bpm}$)
  - **Validation RMSE:** **3.93 bpm** (exact recomputed: $3.9297\text{ bpm}$)
  - **Validation Bias:** **-1.15 bpm** (exact recomputed: $-1.1473\text{ bpm}$)
  - **Validation Error Standard Deviation:** **3.76 bpm** (exact recomputed: $3.7585\text{ bpm}$)
  - **Validation Pearson Correlation ($r$):** **-0.094**
- **Strict Partition Isolation Confirmed:**
  - $\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$ (Zero patient or recording leakage).
  - **BIDMC Internal Test (8 patients, 248 windows) and CapnoBase Benchmark (42 recordings, 1,302 windows) remain strictly untouched, unexposed, and frozen.**

---

## 2. Dataset Partition Dimensions & Evaluated Windows

| Partition | Recordings | Patients | Total 30s Windows | Evaluated Valid RR Targets | Excluded Invalid Targets | Phase Targets (118 frames) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Train** | **37** | **30** | **1,147** | **1,147 (100.0%)** | 0 (0.0%) | 1,147 (100.0%) |
| **Validation** | **8** | **8** | **248** | **246 (99.19%)** | **2 (0.81%)** | 248 (100.0%) |
| **Internal Test** | 8 | 8 | 248 | — | — | — (FROZEN) |
| **CapnoBase** | 42 | Benchmark | 1,302 | — | — | — (FROZEN) |

---

## 3. Investigation of Validation NLL Instability

### 3.1 Observed Phenomenon
From the recorded epoch-by-epoch training trajectory ([training_history.csv](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_bidmc_v1/training_history.csv)):
- While **Train Total Loss** consistently decreased ($6.21 \to 1.15$) and **Validation MAE** remained stable within a narrow range ($2.76\text{--}3.71\text{ bpm}$), the **Validation Total Loss** spiked significantly after Epoch 4 ($2.86 \to 5.66$ at Epoch 6 and $5.64$ at Epoch 8).
- The auxiliary phase MSE loss remained completely constant across all epochs ($\approx 1.00\text{--}1.03$), demonstrating that the instability originated entirely within the **Gaussian NLL** term.

### 3.2 Root Cause Analysis
1. **Mathematical Mechanics of Gaussian NLL:**
   $$\mathcal{L}_{\text{NLL}}(y, \hat{y}, s) = \frac{1}{2} \exp(-s) (y - \hat{y})^2 + \frac{1}{2} s, \quad \text{where } s = \log(\sigma^2)$$
   The loss penalizes squared residual errors weighted by precision $\exp(-s) = \frac{1}{\sigma^2}$.
2. **Confidence Shrinkage (Overconfidence):**
   As training progressed, the model became increasingly confident on training subjects, driving its mean predicted uncertainty down from $\hat{\sigma} = 2.62\text{ bpm}$ (Epoch 1) to $\hat{\sigma} = 1.77\text{ bpm}$ (Epoch 4) and further down to $\hat{\sigma} = 1.43\text{ bpm}$ (Epoch 11).
3. **Quadratic Penalty Amplification on Unseen Patients:**
   When $\hat{\sigma}$ decreases from $2.6$ to $1.4\text{ bpm}$, the precision multiplier $\frac{1}{\sigma^2}$ increases by $3.45\times$ (from $0.148$ to $0.510$).
   On unseen validation patients with atypical baselines (specifically subject `s17756` / recording `bidmc32`, whose true respiratory rate is $\approx 25\text{--}27\text{ bpm}$ while the model predicts $\approx 16\text{ bpm}$, giving a residual error of $\approx 10\text{ bpm}$), shrinking $\hat{\sigma}$ drastically inflates the per-sample NLL from $12.5$ to $> 25.0$.
4. **Disparity with MAE:**
   MAE evaluates linear residuals $|y - \hat{y}|$, unaffected by $\sigma$. Thus, MAE remained comparatively stable ($2.76 \to 3.20\text{ bpm}$) while NLL doubled due to the overconfidence penalty.

---

## 4. Uncertainty Assessment & Empirical Calibration

Evaluated on the 246 valid validation windows at Epoch 4:

### 4.1 Uncertainty & Error Statistics
- **Predicted Standard Deviation ($\hat{\sigma}$):**
  - Minimum: **1.41 bpm**
  - Median: **1.69 bpm**
  - Mean: **1.77 bpm**
  - Maximum: **2.88 bpm**
- **Empirical Absolute Error ($|y - \hat{y}|$):**
  - Minimum: **0.02 bpm**
  - Median: **1.69 bpm**
  - Mean: **2.76 bpm**
  - Maximum: **11.21 bpm**
- **Correlation between Error Magnitude and Predicted Uncertainty:**
  - $r(|y - \hat{y}|, \hat{\sigma}) = \mathbf{+0.3867}$ (moderate positive correlation: the model correctly assigns higher uncertainty to windows with larger errors).

### 4.2 Empirical Coverage of Gaussian Prediction Intervals

| Nominal Credible Interval | Theoretical Coverage | Empirical Coverage (Epoch 4) | Calibration Status |
|---|:---:|:---:|---|
| **50% Interval** ($\hat{y} \pm 0.6745 \hat{\sigma}$) | **50.0%** | **37.40%** | **Under-coverage (-12.6%)** |
| **80% Interval** ($\hat{y} \pm 1.2816 \hat{\sigma}$) | **80.0%** | **58.13%** | **Under-coverage (-21.9%)** |
| **95% Interval** ($\hat{y} \pm 1.9600 \hat{\sigma}$) | **95.0%** | **70.33%** | **Under-coverage (-24.7%)** |

### 4.3 Scientific Calibration Conclusion:
> [!WARNING]
> **Aleatoric Uncertainty vs. Empirical Spread:**
> While the model exhibits a healthy ordinal correlation between error and uncertainty ($r = +0.3867$), **it cannot be claimed as well-calibrated**. The empirical standard deviation of error is **3.76 bpm**, whereas the mean predicted aleatoric uncertainty $\hat{\sigma}$ is only **1.77 bpm**. The model underestimates total predictive uncertainty on unseen patient physiologies, resulting in nominal interval under-coverage. Downstream semantic communication and clinical prioritization (CAESP) must apply post-hoc temperature scaling or conformal prediction calibration.

---

## 5. Experimental Limitations

1. **Temporal Autocorrelation from Overlapping Windows:**
   - 30-second windows segmented with 50% overlap (15-second stride) share 1,875 samples with adjacent windows.
   - Consequently, errors across adjacent windows from the same recording are correlated. An atypical physiological state in one patient (e.g., `bidmc32`) impacts multiple consecutive windows simultaneously.
2. **Small Validation Cohort (8 Patients):**
   - The validation set comprises exactly 8 unique patients. Each individual patient accounts for $12.5\%$ ($1/8$) of the total validation cohort and 31 out of 248 windows.
   - Idiosyncratic patient morphology or uncommon resting rates exert substantial leverage on aggregate validation loss.
3. **Absence of Subject-Specific Calibration:**
   - As a zero-shot, patient-independent model, `CardioRespNet` infers respiratory modulation without prior baseline calibration on unseen patients.

---

## 6. Verification Artifacts & Test Suite Execution

All experiment artifacts are preserved in [experiments/cardiorespnet_bidmc_v1/](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/cardiorespnet_bidmc_v1/):
- `best_checkpoint.pt` (Epoch 4 checkpoint, 4.47 MB)
- `training_config.json` (Full hyperparameter config)
- `training_history.csv` (11-epoch log)
- `loss_curves.png` (Loss trajectory curves)
- `val_predictions_scatter.png` (Predictions vs references with uncertainty coloring)
- `val_error_distribution.png` (Prediction error histogram and bias)
- `experiment_summary.json` (Summary metrics)

### Regression Test Suite:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
**Total: 44 passed, 0 failed** across all test suites (`test_capnobase`, `test_multimodal_segmentation`, `test_signal_processing`, `test_training_pipeline`, `test_experiment_audit`).
