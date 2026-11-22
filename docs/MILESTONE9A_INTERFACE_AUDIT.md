# Milestone 9A — End-to-End Interface and Public API Audit (Revised)

**Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP  
**Milestone:** 9A — End-to-End Integration Architecture and Interface Audit  
**Document Status:** Revised Design & Inspection Report (Addressing Review Feedback)  
**Date:** 2026-11-21  

---

## 1. Executive Summary & Review Corrections

This document provides a comprehensive, verified, code-level interface audit across all existing modules in `src/` to support Milestone 9 integration. In accordance with the Milestone 9A review feedback, this revised audit enforces:

1. **Integrated Gradients Configuration:** Strictly preserves the audited Milestone 4 configuration: **60 Gauss-Legendre quadrature steps** ($m = 60$). It does not use 50 steps.
2. **Model Output & Uncertainty Labeling:** The model output is explicitly designated as **Predicted Respiratory Rate** ($\hat{y} \in [4.0, 60.0]$ bpm) and **Estimated Aleatoric Uncertainty ($\sigma$)**. The parameter $\sigma$ represents uncalibrated model-level variance from the heteroscedastic loss formulation and is **strictly prohibited from being labeled as a clinically validated confidence interval**.
3. **Separate, Explicit Signal Quality Indicators:** The dashboard specification removes all composite radar charts. It mandates independent, non-concealing indicators for ECG SQI and PPG SQI, guaranteeing that degraded, missing, or OOD sensor channels remain distinctly visible.
4. **Transparent Transport Scope:** All MQTT latency (e.g. 0.63 ms) and throughput metrics are explicitly categorized as **Local In-Memory Mock-Broker / Simulated Transport Results**. Physical wireless propagation, cellular RTT, Wi-Fi jitter, and TLS handshake overhead are explicitly identified as outside the scope of the in-memory mock broker.
5. **Rigorous Payload-Reduction Presentation:** Distinguishes the uncompressed continuous raw waveform baseline ($30,000$ bytes) from the Canonical ESHE JSON baseline ($3,362.5$ bytes), reporting exact empirical measurements from `experiments/mqtt_v1/`.
6. **Exhaustive Code-Level Verification:** Audits the exact Python class constructors, method signatures, parameter defaults, return types, tensor dimensions, and adapter interfaces directly against the repository source code.

---

## 2. Complete Module Inventory & Verified Source Locations

The table below lists every verified source module, its file path, primary exports, and architectural role:

| Module Path | Primary Classes / Functions | Architectural Role | Source Status |
| :--- | :--- | :--- | :---: |
| `src/acquisition/bidmc_loader.py` | `BIDMCLoader` | Raw waveform (125 Hz) & 1 Hz numerics loader | Frozen / Audited |
| `src/acquisition/split_manager.py` | `get_bidmc_patient_mapping`, `create_leakage_safe_split` | Patient-grouped 70/15/15 deterministic splits | Frozen / Audited |
| `src/signal_processing/filtering.py` | `filter_ecg`, `filter_ppg` | Zero-phase Butterworth bandpass & notch filters | Frozen / Audited |
| `src/signal_processing/sqi.py` | `compute_ecg_sqi`, `compute_ppg_sqi` | Composite SQI calculators (Kurtosis, Skew, SNR) | Frozen / Audited |
| `src/signal_processing/segmentation.py` | `segment_bidmc_recording` | 30s sliding window segmentation (3,750 samples) | Frozen / Audited |
| `src/models/multimodal_rr_net.py` | `CardioRespNet`, `Conv1DBlock`, `CrossModalAttention` | Dual-branch 1D-CNN + Cross-Modal Attn + BiGRU | Frozen Checkpoint |
| `src/xai/integrated_gradients.py` | `MultimodalIntegratedGradientsExplainer`, `CardioRespNetRRWrapper` | 60-step Gauss-Legendre Integrated Gradients | Frozen / Audited |
| `src/xai/signal_grounding.py` | `analyze_ecg_grounding`, `analyze_ppg_grounding`, `detect_ecg_rpeaks` | R-peak / pulse peak ROI attribution concentration | Frozen / Audited |
| `src/clinical_nlp/evidence_extractor.py`| `EvidenceExtractor` | Structured evidence extraction (Live vs. Research) | Frozen / Audited |
| `src/clinical_nlp/explanation_generator.py`| `ClinicalExplanationEngine` | Deterministic evidence-grounded narrative synthesis | Frozen / Audited |
| `src/clinical_nlp/explanation_schema.py` | `StructuredClinicalExplanation` | Pydantic v2 clinical explanation data contract | Frozen / Audited |
| `src/semantic_communication/eshe_builder.py`| `ESHEBuilder` | Deterministic machine-readable ESHE event builder | Frozen / Audited |
| `src/semantic_communication/eshe_schema.py` | `ESHEEvent`, `OriginalSignalReference` | Pydantic v2 semantic health event schema | Frozen / Audited |
| `src/semantic_communication/eshe_serializer.py`| `ESHESerializer` | Canonical JSON, Compact JSON, & zlib compression | Frozen / Audited |
| `src/semantic_communication/caesp_scorer.py` | `CAESPScorer`, `CAESPConfig`, `CAESPScoreResult` | 7-dimension prioritization & safety escalation | Frozen / Audited |
| `src/semantic_communication/caesp_queue.py` | `CAESPEventQueue`, `PrioritizedESHEEvent` | 4-key deterministic sort with 100% preservation | Frozen / Audited |
| `src/transport/durable_storage.py` | `DurableOutbox`, `DurableReceiverStore` | SQLite transaction-safe outbox & deduplication store | Frozen / Audited |
| `src/transport/mock_broker.py` | `MockMQTTBroker` | In-memory thread-safe mock broker (QoS 0/1, chaos) | Frozen / Audited |
| `src/transport/mqtt_config.py` | `MQTTTransportConfig`, `generate_patient_pseudonym` | Configuration models, salted SHA-256 pseudonymizer | Frozen / Audited |
| `src/transport/mqtt_publisher.py` | `CAESPMQTTPublisher` | Stop-and-Wait publisher, application ACK gating | Frozen / Audited |
| `src/transport/mqtt_subscriber.py` | `ESHEMQTTSubscriber` | Validating, deduplicating, ACK-emitting subscriber | Frozen / Audited |

---

## 3. Verified Function Signatures & Data Contracts

### Stage 1 & 2: Acquisition & Loading
- **File:** `src/acquisition/bidmc_loader.py`
  ```python
  class BIDMCLoader:
      def __init__(self, data_dir: Optional[Path] = None): ...
      def load_recording(self, rec_id: str) -> Dict[str, Any]: ...
  ```
  - **Inputs:** `rec_id: str` (e.g. `'bidmc43'` or `'43'`).
  - **Outputs:** `Dict[str, Any]` containing:
    - `'recording_id'`: `str` (normalized, e.g. `'bidmc43'`)
    - `'waveform_fs'`: `float` ($125.0$ Hz)
    - `'time_waveforms_s'`: `np.ndarray` of shape `(N,)` (dtype `float64`)
    - `'raw_ecg'`: `np.ndarray` of shape `(N,)` (Lead II, dtype `float64`)
    - `'ecg_lead_name'`: `str` (`'II'`)
    - `'raw_ppg'`: `np.ndarray` of shape `(N,)` (PLETH channel, dtype `float64`)
    - `'ppg_channel_name'`: `str` (`'PLETH'`)
    - `'raw_resp'`: `Optional[np.ndarray]` (Impedance pneumography - quarantined from inference)
    - `'numerics_fs'`: `float` ($1.0$ Hz)
    - `'raw_spo2'`: `np.ndarray` of shape `(M,)` (1 Hz contextual numerics)

### Stage 3: Filtering & Signal Quality Indexing
- **File:** `src/signal_processing/filtering.py`
  ```python
  def filter_ecg(raw_ecg: np.ndarray, fs: float = 125.0) -> Tuple[np.ndarray, np.ndarray]: ...
  def filter_ppg(raw_ppg: np.ndarray, fs: float = 125.0) -> Tuple[np.ndarray, np.ndarray]: ...
  ```
  - **Returns:** `(filtered_signal, raw_signal)` as `np.ndarray` float64.
- **File:** `src/signal_processing/sqi.py`
  ```python
  def compute_ecg_sqi(filtered_ecg: np.ndarray, fs: float = 125.0) -> Dict[str, Any]: ...
  def compute_ppg_sqi(filtered_ppg: np.ndarray, fs: float = 125.0) -> Dict[str, Any]: ...
  ```
  - **Returns:** Dictionary with keys:
    - `'composite_sqi'`: `float` $\in [0.0, 1.0]$
    - `'quality_tier'`: `str` (`"OPTIMAL"`, `"ACCEPTABLE"`, `"DEGRADED"`, `"UNUSABLE"`)
    - `'is_usable'`: `bool`

### Stage 4: Window Segmentation & Contract Adapter
- **File:** `src/signal_processing/segmentation.py`
  ```python
  def segment_bidmc_recording(npz_path: Path, window_duration_sec: float = 30.0, overlap_ratio: float = 0.50, target_fs: float = 125.0) -> List[Dict[str, Any]]: ...
  ```
- **New Adapter Contract (`src/integration/pipeline_adapter.py`):**
  ```python
  def extract_window_from_signals(
      filtered_ecg: np.ndarray,
      filtered_ppg: np.ndarray,
      rec_id: str,
      window_index: int,
      window_duration_sec: float = 30.0,
      overlap_ratio: float = 0.50,
      target_fs: float = 125.0
  ) -> Dict[str, Any]:
      """
      Extracts synchronized 30-second window in memory without requiring disk NPZ serialization.
      Returns:
          recording_id: str
          window_index: int
          start_time_s: float
          end_time_s: float
          ecg_input: np.ndarray of shape (3750,) float32
          ppg_input: np.ndarray of shape (3750,) float32
      """
  ```

### Stage 5 & 6: CardioRespNet Inference
- **File:** `src/models/multimodal_rr_net.py`
  ```python
  class CardioRespNet(nn.Module):
      def __init__(self, d_model: int = 64, gru_hidden: int = 64, gru_layers: int = 2, use_spo2_context: bool = False): ...
      def forward(self, ecg: torch.Tensor, ppg: torch.Tensor, spo2: Optional[torch.Tensor] = None, return_attn_weights: bool = False) -> Dict[str, Any]: ...
  ```
  - **Inputs:** `ecg`: `torch.Tensor` $[B, 1, 3750]$, `ppg`: `torch.Tensor` $[B, 1, 3750]$ (dtype `torch.float32`).
  - **Outputs:** `Dict[str, Any]` containing:
    - `'rr_pred'`: `torch.Tensor` $[B, 1]$ in range $[4.0, 60.0]$ bpm.
    - `'log_variance'`: `torch.Tensor` $[B, 1]$ (predictive aleatoric log-variance $s$).
    - `'phase_profile'`: `torch.Tensor` $[B, 118]$.
    - `'latent_representation'`: `torch.Tensor` $[B, 128]$.
  - **Uncertainty Formulation:**
    $$\sigma = \exp\left(0.5 \times \text{clamp}(s, -4.0, 4.0)\right) \quad (\text{bpm})$$
    *Labeling Requirement:* Explicitly labeled as **estimated aleatoric uncertainty ($\sigma$)**, reflecting observational data noise. **Must not be labeled as a clinical confidence interval.**

### Stage 7: Integrated Gradients XAI (60 Gauss-Legendre Steps)
- **File:** `src/xai/integrated_gradients.py`
  ```python
  class MultimodalIntegratedGradientsExplainer:
      def __init__(self, model: CardioRespNet, n_steps: int = 60, method: str = "gausslegendre"): ...
      def explain_window(self, ecg: torch.Tensor, ppg: torch.Tensor, baseline_type: str = "zero") -> Dict[str, Any]: ...
  ```
  - **Configuration Constraint:** Preserves $n\_steps = 60$ Gauss-Legendre steps ($m = 60$).
  - **Outputs:** `attr_ecg` $[B, 1, 3750]$, `attr_ppg` $[B, 1, 3750]$, `residual_joint` $[B]$, `is_finite: bool`.
- **File:** `src/xai/signal_grounding.py`
  ```python
  def analyze_ecg_grounding(ecg_signal: np.ndarray, attributions_zero: np.ndarray, attributions_smoothed: np.ndarray, sampling_rate: float = 125.0) -> Dict[str, Any]: ...
  def analyze_ppg_grounding(ppg_signal: np.ndarray, attributions_zero: np.ndarray, attributions_smoothed: np.ndarray, sampling_rate: float = 125.0) -> Dict[str, Any]: ...
  ```
- **New Adapter Contract (`src/integration/pipeline_adapter.py`):**
  ```python
  def generate_live_xai_evidence(
      model: CardioRespNet,
      ecg_tensor: torch.Tensor,
      ppg_tensor: torch.Tensor,
      n_steps: int = 60,
      sampling_rate: float = 125.0
  ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
      """
      Executes 60-step Gauss-Legendre Integrated Gradients and physiological peak grounding.
      Returns:
          xai_entry: Dict formatted for ClinicalExplanationEngine:
              - grounding_ecg: {'zero_baseline': {'concentration_factor': float, 'peak_energy_ratio': float}}
              - grounding_ppg: {'zero_baseline': {'concentration_factor': float, 'peak_energy_ratio': float}}
              - completeness_zero: {'residual_joint': float}
              - baseline_type: 'zero'
          raw_attributions: {'attr_ecg': np.ndarray, 'attr_ppg': np.ndarray} for dashboard plotting.
      """
  ```

### Stage 8: Clinical Explanation Generation
- **File:** `src/clinical_nlp/explanation_generator.py`
  ```python
  class ClinicalExplanationEngine:
      def __init__(self, engine_version: str = "2.0.0"): ...
      def generate_explanation(
          self,
          window_dict: Dict[str, Any],
          model_output: Dict[str, Any],
          xai_entry: Optional[Dict[str, Any]] = None,
          patient_id: Optional[str] = None,
          event_id: Optional[str] = None,
          pipeline_mode: Literal["LIVE_INFERENCE", "RESEARCH_EVALUATION"] = "LIVE_INFERENCE",
          is_ecg_zero_replaced: bool = False,
          is_ppg_zero_replaced: bool = False
      ) -> StructuredClinicalExplanation: ...
  ```
  - **Safety Invariant:** `pipeline_mode="LIVE_INFERENCE"`. Post-generation validation raises `ValueError` if research labels or reference pauses leak.

### Stage 9 & 10: ESHE Event Assembly & CAESP Prioritization
- **File:** `src/semantic_communication/eshe_builder.py`
  ```python
  class ESHEBuilder:
      @classmethod
      def from_clinical_explanation(
          cls,
          explanation: StructuredClinicalExplanation,
          raw_ecg: Optional[np.ndarray] = None,
          raw_ppg: Optional[np.ndarray] = None,
          storage_uri: Optional[str] = None,
          source_model: str = "CardioRespNet_v1"
      ) -> ESHEEvent: ...
  ```
- **File:** `src/semantic_communication/caesp_scorer.py`
  ```python
  class CAESPScorer:
      def __init__(self, config: Optional[CAESPConfig] = None): ...
      def score_event(self, event: ESHEEvent, baseline_rr: Optional[float] = None) -> CAESPScoreResult: ...
  ```

### Stage 11, 12, 13 & 14: Reliable MQTT Transport
- **File:** `src/transport/mqtt_publisher.py`
  ```python
  class CAESPMQTTPublisher:
      def __init__(self, config: Optional[MQTTTransportConfig] = None, outbox: Optional[DurableOutbox] = None, queue: Optional[CAESPEventQueue] = None, metrics: Optional[TransportMetricsTracker] = None, mock_broker: Optional[MockMQTTBroker] = None, serialization_format: str = "compact_json"): ...
      def enqueue_event(self, event: ESHEEvent, baseline_rr: Optional[float] = None) -> PrioritizedESHEEvent: ...
      def step_transmission(self) -> Optional[str]: ...
      def on_application_ack(self, ack: ApplicationAck) -> None: ...
  ```
- **File:** `src/transport/mqtt_subscriber.py`
  ```python
  class ESHEMQTTSubscriber:
      def __init__(self, config: Optional[MQTTTransportConfig] = None, store: Optional[DurableReceiverStore] = None, metrics: Optional[TransportMetricsTracker] = None, mock_broker: Optional[MockMQTTBroker] = None, on_telemetry_event: Optional[Callable[[ESHEEvent, str], None]] = None, on_urgent_event: Optional[Callable[[ESHEEvent, str], None]] = None): ...
      def process_incoming_payload(self, topic: str, payload_bytes: bytes) -> bool: ...
  ```

---

## 4. End-to-End Orchestrator Contract (`src/integration/telemetry_runner.py`)

To eliminate integration risk and guarantee verified application ACKs before dashboard presentation, a dedicated orchestrator contract is defined:

```python
class TelemetryRunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    recording_id: str
    patient_pseudonym: str
    window_index: int
    start_time_s: float
    end_time_s: float
    # Verified Waveform References
    raw_ecg: np.ndarray
    filtered_ecg: np.ndarray
    raw_ppg: np.ndarray
    filtered_ppg: np.ndarray
    # Model Outputs
    predicted_rr_bpm: float
    estimated_aleatoric_uncertainty_sigma: float
    uncertainty_tier: str
    # Independent Signal Quality Metrics (No aggregation)
    ecg_composite_sqi: float
    ecg_quality_tier: str
    ppg_composite_sqi: float
    ppg_quality_tier: str
    is_usable: bool
    # XAI Attributions & Grounding
    xai_evidence: Dict[str, Any]
    attr_ecg: np.ndarray
    attr_ppg: np.ndarray
    # Synthesized Clinical Intelligence
    clinical_explanation: StructuredClinicalExplanation
    eshe_event: ESHEEvent
    caesp_score: CAESPScoreResult
    # Confirmed Transport Lifecycle
    outbox_status: str
    broker_receipt_confirmed: bool
    application_ack: ApplicationAck
    wire_payload_bytes: int
    raw_waveform_baseline_bytes: int = 30000
    canonical_json_baseline_bytes: int = 3362
    bandwidth_reduction_vs_raw_pct: float
    bandwidth_reduction_vs_canonical_pct: float
    round_trip_latency_ms: float
    transport_mode_label: str = "Local In-Memory Mock-Broker (Simulated Transport)"


class TelemetryRunner:
    def __init__(
        self,
        checkpoint_path: Path,
        use_mock_broker: bool = True,
        outbox_db_path: Optional[str] = None,
        receiver_db_path: Optional[str] = None
    ): ...

    def run_telemetry_window(
        self,
        rec_id: str,
        window_index: int,
        baseline_rr: Optional[float] = None
    ) -> TelemetryRunResult:
        """
        Executes Steps 1 through 15 synchronously:
        1. Validates record against authorized whitelist.
        2. Loads raw signals and preprocesses waveforms.
        3. Extracts 30s window.
        4. Runs CardioRespNet inference.
        5. Computes 60-step Integrated Gradients and physiological grounding.
        6. Generates live clinical NLP explanation.
        7. Builds ESHE event and scores with CAESP.
        8. Enqueues in durable outbox.
        9. Dispatches over MQTT.
        10. Receiver validates, deduplicates, and commits success.
        11. Receiver emits ApplicationAck(RECEIVED_AND_VALIDATED).
        12. Publisher clears outbox.
        13. Returns fully verified TelemetryRunResult to dashboard.
        """
```

---

## 5. Conclusion

This interface audit directly reflects the verified repository codebase. All function signatures, tensor requirements, and Pydantic contracts are documented. The adapter contracts in `src/integration/` bridge the remaining gaps while strictly preserving the existing frozen checkpoint, dataset manifests, and earlier milestone code.
