# Window Segmentation Strategy & Alignment Specification

## 1. Overview & Sampling Rate Standard

In Remote Patient Monitoring (RPM), continuous physiological telemetry must be sliced into finite-length, reproducible temporal windows for feature extraction, deep neural network inference, and semantic transmission.

- **Standardized Waveform Sampling Frequency:** $f_s = 125 \text{ Hz}$ ($\Delta t = 8 \text{ ms}$).
- **Synchronization:** ECG Lead II and PPG (finger photoplethysmogram) share identical, synchronous sample clocks. At each window, the $i$-th sample of ECG corresponds exactly to the $i$-th sample of PPG.

---

## 2. Window Duration Comparison & Physiological Trade-Offs

We evaluated three candidate window durations:

| Window Duration | Samples at 125 Hz | Typical Breaths (at 12–20 bpm) | Statistical Stability of IBI | Temporal Alert Latency | Selected Role |
|:---:|:---:|:---:|:---:|:---:|:---|
| **30 seconds** | **3,750** | **6 – 10 breaths** | **High** (sufficient for robust median IBI) | **Low (Agile, 15s updates at 50% overlap)** | **Primary Operational Window** |
| **60 seconds** | 7,500 | 12 – 20 breaths | Very High (captures slow baseline drift) | Moderate (30s latency) | Secondary / Comparative Scale |
| **120 seconds** | 15,000 | 24 – 40 breaths | Maximum stability | High (unsuitable for fast acute alarms) | Macro-Trend / Baseline Drift Scale |

### Rationale for Primary Selection (30 Seconds):
1. **Clinical Responsiveness:** A 30s window with 50% overlap generates a new inference every 15 seconds, enabling rapid detection of tachypnea ($> 25 \text{ bpm}$), bradypnea ($< 8 \text{ bpm}$), or cessation of respiration (apnea).
2. **Physiological Signal Stationarity:** Cardiovascular dynamics remain approximately stationary over 30s intervals in ICU/telemetry environments, reducing non-stationary motion artifact interference.
3. **GPU Computational Efficiency:** 3,750 time-points per channel yields efficient tensor shapes `(B, 1, 3750)` without excessive memory overhead during cross-attention computation.

---

## 3. Sliding Window Overlap & Index Tracking

- **Default Overlap:** 50% (stride = 1,875 samples / 15 seconds for a 30s window).
- **Metadata Preserved per Window:**
  - `record_id`: String identifier (e.g., `bidmc01`, `0009_8min`).
  - `window_idx`: Sequential integer 0-indexed within the recording.
  - `start_sample`: Absolute start sample index in the original 125 Hz recording.
  - `end_sample`: Absolute end sample index ($start\_sample + L$).
  - `start_time_s`: Absolute start timestamp in seconds ($start\_sample / 125$).
  - `end_time_s`: Absolute end timestamp in seconds ($end\_sample / 125$).
  - `window_duration_s`: Window length in seconds (30.0).

---

## 4. Boundary Non-Crossing Rules

1. **Recording Boundary Isolation:** Windows **never** cross between different recordings. When the remaining samples at the end of a recording are fewer than $L$ ($3,750$), the incomplete window is discarded.
2. **Subject Boundary Isolation:** Multiple recordings from the same patient are segmented strictly independently. No window combines tail samples from one recording with head samples of another.

---

## 5. Signal Quality Index (SQI) Thresholding & Window Filtering

Each segmented window is evaluated against physiological signal quality standards:
- **ECG SQI:** Kurtosis, skewness, zero-crossing rate, and spectral energy ratio in the QRS band (5–25 Hz). Threshold: $SQI_{ECG} \ge 0.50$.
- **PPG SQI:** Perfusion index, harmonic energy ratio, and envelope continuity. Threshold: $SQI_{PPG} \ge 0.50$.
- **Invalid Window Handling:**
  - Windows with $NaN$, $\pm \infty$, flatline segments ($> 2 \text{ seconds}$ constant amplitude), or clipping ($> 99.5\%$ rail saturation) are flagged as `is_valid = False`.
  - Windows failing quality thresholds are tagged with specific diagnostic reason flags (`NAN_OR_INF`, `POOR_ECG_SQI`, `POOR_PPG_SQI`, `INSUFFICIENT_BREATHS`).
  - Flagged invalid windows are excluded from gradient updates during training, but tracked for communication monitoring in the Clinician Dashboard.

---

## 6. Strict Input vs. Reference Separation

During window segmentation:
- **Model Inputs:** Only preprocessed, normalized `ecg_filtered` and `ppg_filtered` waveforms are packaged into `inputs['ecg']` and `inputs['ppg']`.
- **References:** Impedance pneumography (BIDMC) or Capnography (CapnoBase) are strictly isolated into `references['resp_reference_waveform']` and are never exposed to the model feature extractors.
- **Contextual Numerics:** SpO2 is preserved as a 1 Hz scalar summary vector `references['spo2_numeric_1hz']` and is explicitly barred from input waveforms.
