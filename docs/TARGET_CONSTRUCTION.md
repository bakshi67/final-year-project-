# Ground Truth Target Construction & Scientific Interval Categorization

## 1. Objective

This document defines the mathematical, algorithmic, and clinical methodology for:
1. Constructing continuous ground-truth respiratory rate (RR) targets from discrete manual/expert breath annotations.
2. Scientific categorization of breath intervals into ordinary cycles, short artifacts, and prolonged pauses.
3. Multi-task supervision of the temporal respiratory phase head from reference impedance pneumography.
4. Enforcing strict input vs. reference isolation.

---

## 2. Independent Annotator Strategy (BIDMC)

The PhysioNet BIDMC PPG and Respiration Dataset provides two independent sets of manual breath annotations:
- **Annotator 1 (`breaths_ann1`):** Annotated by the first clinical expert.
- **Annotator 2 (`breaths_ann2`):** Annotated by the second clinical expert.

### Critical Research Principle:
**Never average Annotator 1 and Annotator 2 into a single artificial ground-truth label.**
Averaging discrete time points or differing breath counts produces an artificial synthetic signal that obscures clinical inter-rater variability. 

Instead, our pipeline:
1. Derives target $RR_{\text{ann1}}$ strictly from Annotator 1 markers.
2. Derives target $RR_{\text{ann2}}$ strictly from Annotator 2 markers.
3. Evaluates model predictions against both annotators independently:
   - Primary metric: Performance against Annotator 1.
   - Secondary metric: Performance against Annotator 2.
   - Epistemic Reference Baseline: Inter-annotator disagreement ($|RR_{\text{ann1}} - RR_{\text{ann2}}|$), establishing the empirical human ceiling of accuracy on this benchmark.

---

## 3. Scientific Categorization of Inter-Breath Intervals (IBI)

For any given window $W = [t_{\text{start}}, t_{\text{end}})$ of duration $T = 30.0$ seconds ($3,750$ samples at $125 \text{ Hz}$):

### Step 1: Breath Selection & Boundary Rule
Identify all breath annotation timestamps $t_k$ occurring strictly within the half-open window interval:
$$\mathcal{B}_W = \{ t_k \mid t_{\text{start}} \le t_k < t_{\text{end}} \}$$
Let $k = |\mathcal{B}_W|$ be the number of breath annotations in the window.

If $k < 2$:
- An inter-breath interval requires at least two points.
- Target is marked invalid: `is_valid = False`, `rr_bpm = NaN`, `method = "INSUFFICIENT_BREATHS_FOR_IBI"`.
- Reason recorded: `"LESS_THAN_2_BREATHS_IN_WINDOW"`.

### Step 2: Consecutive Inter-Breath Intervals
For $k \ge 2$, calculate all consecutive intervals:
$$\text{IBI}_j = t_{j+1} - t_j, \quad \text{for } j = 1, \dots, k-1$$

### Step 3: Tri-Partite Interval Categorization

```
               Short Artifact              Ordinary Physiological Cycles              Prolonged Pause
         [0.0s ──────────────── 1.0s] [1.0s ────────────────────────────── 15.0s] [15.0s ──────────────── ...]
                > 60 bpm                              4 - 60 bpm                              < 4 bpm
         (Cardiogenic / QRS noise)              (Steady-State Rate)               (Pause Alert / Hypopnea)
```

1. **Short-Interval Artifacts ($\text{IBI} < 1.0\text{ s}$):**
   - *Instantaneous Rate:* $> 60.0\text{ bpm}$.
   - *Rationale:* In adult ICU monitoring, intervals under 1 second primarily reflect high-frequency noise, cardiogenic oscillations (heart contractions modulating the chest impedance signal), QRS cross-talk, or optical pulse bounce in photoplethysmography.
   - *Limitation:* Valid for adult populations (BIDMC median age > 60). In neonates or extreme pediatric tachypnea, breathing rates can physiologically exceed 60 bpm.
   - *Handling:* Tracked under `short_intervals_sec` and excluded from steady-state median RR computation.

2. **Ordinary Physiological Intervals ($1.0\text{ s} \le \text{IBI} \le 15.0\text{ s}$):**
   - *Instantaneous Rate:* $4.0\text{ bpm} \le \text{RR} \le 60.0\text{ bpm}$.
   - *Rationale:* Covers the full physiological spectrum of adult breathing, from severe resting bradypnea to acute tachypnea.
   - *Handling:* Used to derive the continuous steady-state respiratory rate target:
     $$\text{RR}_W = \frac{60.0}{\text{median}(\{ \text{IBI}_{\text{ordinary}} \})}$$

3. **Prolonged Respiratory Intervals ($\text{IBI} > 15.0\text{ s}$):**
   - *Instantaneous Rate:* $< 4.0\text{ bpm}$.
   - *Rationale:* Represents a potential prolonged respiratory pause, hypopnea, or cessation of breathing.
   - **CRITICAL SCIENTIFIC PRINCIPLE — NO SILENT DISCARD:**
     Prior pipelines silently rejected intervals $> 15.0\text{ s}$ as "invalid noise". This is scientifically flawed: a prolonged pause is a clinically salient event.
   - *Handling:*
     - Explicitly flagged: `has_prolonged_pause = True`, `pause_flag = True`.
     - Exact pause durations recorded: `prolonged_intervals_sec = [...]` and `max_prolonged_ibi_sec`.
     - Window tagged with `uncertainty_flag = "PROLONGED_RESPIRATORY_PAUSE_DETECTED"`.
     - **No Value Manufacturing:** If a window contains *only* prolonged pauses without sufficient ordinary breathing cycles ($n_{\text{ordinary}} < 2$), the continuous RR target is marked **invalid** (`is_valid = False`, `rr_bpm = NaN`) rather than manufacturing a false steady-state number.
   - **Clinical Caveat:** A prolonged annotation interval derived from breath markers is an **annotation-derived signal requiring further clinical interpretation**, not definitive diagnostic proof of central or obstructive sleep apnea.

---

## 4. Respiratory Phase Profile Supervision (Training Target ONLY)

To supervise the temporal respiratory phase head (`phase_head`), which outputs a 1D surrogate profile of length 118:
1. Extract the 125 Hz filtered impedance pneumography reference waveform over the 30-second window (3,750 samples).
2. Resample the 3,750-sample reference waveform to exactly **118 temporal points** using Fourier interpolation (`scipy.signal.resample`), matching the $32\times$ decimation factor of `CardioRespNet`.
3. Standardize to zero-mean and unit-variance:
   $$y_{\text{phase}} = \frac{s_{\text{resampled}} - \mu}{\sigma + \epsilon}$$
4. **Strict Isolation Boundary:**
   This standardized profile is strictly a **multi-task training target** for computing auxiliary MSE loss during model training. It is **never fed into model inputs or waveform encoders**. Model inputs consist purely of cardiovascular waveforms (`ecg_input` and `ppg_input`).

---

## 5. CapnoBase Ground-Truth Target Construction

CapnoBase provides expert-validated breath annotations marked on the **Capnography ($CO_2$)** signal.
- Expert annotations are given as exact sample indices at native $f_{s,\text{native}} = 300 \text{ Hz}$.
- Physical timestamps are computed as $t_k = \text{sample}_k / 300.0$.
- When waveforms are polyphase-resampled to the standardized $f_{s,\text{target}} = 125 \text{ Hz}$ for model evaluation, the target breath sample indices are scaled:
  $$\text{sample}_{k, 125\text{Hz}} = \text{round}\left(t_k \times 125.0\right)$$
- The continuous reference RR is derived identically via median IBI on the resampled time base.

---

## 6. Reference Modality Differences: Impedance vs. Capnography

| Property | BIDMC Reference | CapnoBase Reference |
|---|---|---|
| **Physical Mechanism** | **Transthoracic Electrical Impedance** | **Infrared Optical Absorption (End-Tidal $CO_2$)** |
| **Sensor Placement** | ECG chest electrodes | Nasal cannula / endotracheal adapter |
| **Physiological Domain** | **Mechanical Chest Wall Excursion** | **Alveolar Gas Exchange / Ventilation** |
| **Vulnerability to Artifacts** | High sensitivity to body movement, arm motion, and cardiogenic oscillations | Low sensitivity to movement, high sensitivity to mouth breathing or cannula displacement |
| **Clinical Gold Standard** | Standard in continuous bedside monitors | Gold standard in anesthesia and critical care |

### Research Implication:
Models trained on cardiovascular waveforms (ECG/PPG) learn autonomic and hemodynamic coupling (RSA, pulse transit time, stroke volume variations). Because BIDMC references chest mechanics while CapnoBase references expired $CO_2$, external evaluation on CapnoBase tests the true physiological generalizability of the learned representations rather than overfitting to impedance artifacts.
