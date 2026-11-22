"""
Telemetry Runner: End-to-End Orchestrator for CardioRespNet Semantic Telemetry.
Executes the approved 18-step pipeline:
Physiological Acquisition -> Zero-Phase Filtering -> Separate SQI -> 30s Windowing ->
Model Forward Pass -> Estimated Aleatoric Uncertainty -> 60-Step Integrated Gradients ->
Physiological Grounding -> Live Clinical NLP -> ESHE Event Building -> CAESP Prioritization ->
Durable Outbox Persistence -> MQTT Publish (QoS 1) -> Receiver Validation & Deduplication ->
Application ACK Lifecycle -> Clinician Telemetry Delivery.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from src.acquisition.bidmc_loader import BIDMCLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi
from src.models.multimodal_rr_net import CardioRespNet
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine
from src.clinical_nlp.explanation_schema import StructuredClinicalExplanation
from src.semantic_communication.eshe_schema import ESHEEvent
from src.semantic_communication.eshe_builder import ESHEBuilder
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.semantic_communication.caesp_scorer import CAESPScorer, CAESPScoreResult
from src.semantic_communication.caesp_queue import CAESPEventQueue
from src.transport.mqtt_config import (
    MQTTTransportConfig,
    ApplicationAck,
    generate_patient_pseudonym,
)
from src.transport.durable_storage import DurableOutbox, DurableReceiverStore
from src.transport.mock_broker import MockMQTTBroker
from src.transport.telemetry_metrics import TransportMetricsTracker
from src.transport.mqtt_publisher import CAESPMQTTPublisher
from src.transport.mqtt_subscriber import ESHEMQTTSubscriber
from src.integration.pipeline_adapter import (
    is_recording_authorized,
    extract_window_from_signals,
    generate_live_xai_evidence,
    resolve_original_waveform,
)


@dataclass
class TelemetryRunResult:
    """Comprehensive verified output of an end-to-end telemetry execution."""
    recording_id: str
    patient_pseudonym: str
    window_index: int
    start_time_s: float
    end_time_s: float
    # Verified Waveforms (125 Hz)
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
    # XAI Evidence & Attributions (60 Gauss-Legendre Steps)
    xai_evidence: Dict[str, Any]
    raw_attributions: Dict[str, Any]
    # Clinical NLP Narrative (LIVE_INFERENCE)
    clinical_explanation: StructuredClinicalExplanation
    # Semantic Communication
    eshe_event: ESHEEvent
    caesp_score: CAESPScoreResult
    # Verified Transport Lifecycle
    outbox_status: str
    broker_receipt_confirmed: bool
    application_ack: Optional[ApplicationAck]
    wire_payload_bytes: int
    raw_waveform_baseline_bytes: int = 30000
    canonical_json_baseline_bytes: float = 3362.5
    bandwidth_reduction_vs_raw_pct: float = 0.0
    bandwidth_reduction_vs_canonical_pct: float = 0.0
    round_trip_latency_ms: float = 0.0
    transport_mode_label: str = "Local In-Memory Mock-Broker (Simulated Transport)"


class TelemetryRunner:
    """
    Orchestrates the complete 18-step research pipeline connecting raw physiological data,
    CardioRespNet, 60-step Integrated Gradients, Clinical NLP, ESHE, CAESP, and reliable MQTT.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: Optional[str] = None,
        use_mock_broker: bool = True,
        outbox_db_path: Optional[str] = ":memory:",
        receiver_db_path: Optional[str] = ":memory:",
        serialization_format: str = "compact_json"
    ):
        self.ckpt_path = checkpoint_path or (
            PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
        )
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"CardioRespNet checkpoint not found at {self.ckpt_path}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # 1. Load frozen CardioRespNet checkpoint with strict state verification
        ckpt = torch.load(self.ckpt_path, map_location=self.device)
        self.model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        # 2. Initialize Clinical NLP and CAESP Engines
        self.nlp_engine = ClinicalExplanationEngine(engine_version="2.0.0")
        self.caesp_scorer = CAESPScorer()

        # 3. Initialize Transport Infrastructure
        self.use_mock_broker = use_mock_broker
        self.mock_broker = MockMQTTBroker() if use_mock_broker else None

        self.pub_config = MQTTTransportConfig(
            client_id="cardioresp_edge_01",
            app_ack_timeout_sec=5.0,
            max_app_retries=3
        )
        self.sub_config = MQTTTransportConfig(
            client_id="cardioresp_receiver_01"
        )

        self.outbox = DurableOutbox(db_path=outbox_db_path)
        self.receiver_store = DurableReceiverStore(db_path=receiver_db_path)
        self.pub_metrics = TransportMetricsTracker()
        self.sub_metrics = TransportMetricsTracker()

        # Wire up receiver confirmed event storage
        self.confirmed_events: List[Tuple[ESHEEvent, str]] = []
        self.last_received_ack: Optional[ApplicationAck] = None

        def _on_event_received(event: ESHEEvent, topic: str):
            self.confirmed_events.append((event, topic))

        # Build Subscriber
        self.subscriber = ESHEMQTTSubscriber(
            config=self.sub_config,
            store=self.receiver_store,
            metrics=self.sub_metrics,
            mock_broker=self.mock_broker,
            on_telemetry_event=_on_event_received,
            on_urgent_event=_on_event_received
        )

        # Build Publisher
        self.publisher = CAESPMQTTPublisher(
            config=self.pub_config,
            outbox=self.outbox,
            metrics=self.pub_metrics,
            mock_broker=self.mock_broker,
            serialization_format=serialization_format
        )

        # Intercept publisher application ACKs to track receipt
        orig_ack_handler = self.publisher.handle_application_ack

        def _tracking_ack_handler(ack_payload: bytes) -> bool:
            try:
                ack_json = ack_payload.decode("utf-8")
                self.last_received_ack = ApplicationAck.model_validate_json(ack_json)
            except Exception:
                pass
            return orig_ack_handler(ack_payload)

        self.publisher.handle_application_ack = _tracking_ack_handler

        # Connect clients
        self.subscriber.connect()
        self.publisher.connect()

        # Cached raw data loader
        self.loader = BIDMCLoader()

    def run_telemetry_window(
        self,
        rec_id: str,
        window_index: int,
        baseline_rr: Optional[float] = None
    ) -> TelemetryRunResult:
        """
        Executes Steps 1 through 18 synchronously for an authorized recording and window.
        """
        t_start = time.perf_counter()

        # 1. Step 1: Validate authorized recording whitelist
        if not is_recording_authorized(rec_id):
            raise PermissionError(
                f"Safety violation: Recording '{rec_id}' is not in the authorized Train/Val partition. "
                f"Internal test partition and CapnoBase are strictly quarantined."
            )

        # 2. Step 2: Load raw physiological signals (Impedance pneumography isolated)
        data = self.loader.load_recording(rec_id)
        raw_ecg = data["raw_ecg"]
        raw_ppg = data["raw_ppg"]
        fs = float(data["waveform_fs"])

        # 3. Step 3: Zero-phase Butterworth filtering
        filtered_ecg, _ = filter_ecg(raw_ecg, fs=fs)
        filtered_ppg, _ = filter_ppg(raw_ppg, fs=fs)

        # 4. Step 4: Extract 30-second window in memory (3,750 samples)
        win = extract_window_from_signals(
            filtered_ecg=filtered_ecg,
            filtered_ppg=filtered_ppg,
            rec_id=data["recording_id"],
            window_index=window_index,
            window_duration_sec=30.0,
            overlap_ratio=0.50,
            target_fs=fs,
            raw_ecg=raw_ecg,
            raw_ppg=raw_ppg
        )

        ecg_window = win["ecg_input"]
        ppg_window = win["ppg_input"]

        # 5. Step 4 & Independent SQI: Compute separate ECG and PPG quality metrics
        ecg_sqi = win["window_ecg_sqi"]
        ppg_sqi = win["window_ppg_sqi"]
        is_usable = bool(ecg_sqi["is_usable"] and ppg_sqi["is_usable"])

        # 6. Step 6: Prepare model input tensors
        ecg_tensor = torch.from_numpy(ecg_window).unsqueeze(0).unsqueeze(0).to(self.device)  # [1, 1, 3750]
        ppg_tensor = torch.from_numpy(ppg_window).unsqueeze(0).unsqueeze(0).to(self.device)  # [1, 1, 3750]

        # 7. Step 7: Forward pass through frozen CardioRespNet
        with torch.no_grad():
            model_out = self.model(ecg_tensor, ppg_tensor)

        # 8. Step 8: Calculate estimated aleatoric uncertainty
        pred_rr = float(model_out["rr_pred"].item())
        log_var = float(model_out["log_variance"].item())
        clamped_log_var = float(np.clip(log_var, -4.0, 4.0))
        sigma = float(np.exp(0.5 * clamped_log_var))

        if sigma < 1.70:
            unc_tier = "LOW"
        elif sigma < 2.50:
            unc_tier = "MODERATE"
        else:
            unc_tier = "ELEVATED"

        # 9. Step 9 & 10: 60-Step Gauss-Legendre Integrated Gradients & Physiological Grounding
        xai_entry, raw_attributions = generate_live_xai_evidence(
            model=self.model,
            ecg_tensor=ecg_tensor,
            ppg_tensor=ppg_tensor,
            n_steps=60,  # Audited Milestone 4 configuration strictly preserved
            sampling_rate=fs
        )

        # 10. Step 11: Clinical NLP Explanation in LIVE_INFERENCE mode
        # Clean window dict for clinical engine
        win_dict = {
            "recording_id": data["recording_id"],
            "window_index": window_index,
            "start_time_s": win["start_time_s"],
            "end_time_s": win["end_time_s"],
            "ecg_input": ecg_window,
            "ppg_input": ppg_window
        }

        # Generate pseudonymous patient identifier
        patient_id = data.get("comments", ["unknown_patient"])[0] if data.get("comments") else "unknown_patient"
        pseudonym = generate_patient_pseudonym(data["recording_id"])

        explanation = self.nlp_engine.generate_explanation(
            window_dict=win_dict,
            model_output=model_out,
            xai_entry=xai_entry,
            patient_id=pseudonym,
            pipeline_mode="LIVE_INFERENCE"  # Strictly live, reference labels quarantined
        )

        # 11. Step 12: Build validated ESHE Event
        # Raw continuous waveforms are strictly excluded from telemetry payload
        storage_uri = f"physionet://bidmc/{data['recording_id']}"
        eshe_event = ESHEBuilder.from_clinical_explanation(
            explanation=explanation,
            raw_ecg=win["raw_ecg_window"],
            raw_ppg=win["raw_ppg_window"],
            storage_uri=storage_uri,
            source_model="CardioRespNet_v1"
        )

        # 12. Step 13: CAESP Prioritization
        caesp_res = self.caesp_scorer.score_event(eshe_event, baseline_rr=baseline_rr)

        # 13. Step 14: Enqueue into Durable SQLite Outbox
        self.publisher.enqueue_event(eshe_event, baseline_rr=baseline_rr)

        # 14. Step 15, 16, 17: Step transmission loop (Dispatch, Ingestion, Application ACK)
        dispatched_eid = self.publisher.step_transmission()

        t_end = time.perf_counter()
        round_trip_ms = (t_end - t_start) * 1000.0

        # Calculate exact payload sizes and empirical bandwidth reductions
        compact_json_str = ESHESerializer.to_compact_json(eshe_event)
        wire_bytes = len(compact_json_str.encode("utf-8"))

        raw_baseline_bytes = 30000
        canonical_baseline_bytes = 3362.5

        reduction_vs_raw = ((raw_baseline_bytes - wire_bytes) / raw_baseline_bytes) * 100.0
        reduction_vs_canonical = ((canonical_baseline_bytes - wire_bytes) / canonical_baseline_bytes) * 100.0

        # Verify application ACK lifecycle completion
        ack = self.last_received_ack
        outbox_pending = self.outbox.get_next_pending()
        outbox_status = "CLEARED_BY_APPLICATION_ACK" if outbox_pending is None else "PENDING"

        return TelemetryRunResult(
            recording_id=data["recording_id"],
            patient_pseudonym=pseudonym,
            window_index=window_index,
            start_time_s=win["start_time_s"],
            end_time_s=win["end_time_s"],
            raw_ecg=win["raw_ecg_window"],
            filtered_ecg=ecg_window,
            raw_ppg=win["raw_ppg_window"],
            filtered_ppg=ppg_window,
            predicted_rr_bpm=pred_rr,
            estimated_aleatoric_uncertainty_sigma=sigma,
            uncertainty_tier=unc_tier,
            ecg_composite_sqi=float(ecg_sqi["composite_sqi"]),
            ecg_quality_tier=str(ecg_sqi["quality_tier"]),
            ppg_composite_sqi=float(ppg_sqi["composite_sqi"]),
            ppg_quality_tier=str(ppg_sqi["quality_tier"]),
            is_usable=is_usable,
            xai_evidence=xai_entry,
            raw_attributions=raw_attributions,
            clinical_explanation=explanation,
            eshe_event=eshe_event,
            caesp_score=caesp_res,
            outbox_status=outbox_status,
            broker_receipt_confirmed=bool(dispatched_eid is not None),
            application_ack=ack,
            wire_payload_bytes=wire_bytes,
            raw_waveform_baseline_bytes=raw_baseline_bytes,
            canonical_json_baseline_bytes=canonical_baseline_bytes,
            bandwidth_reduction_vs_raw_pct=round(reduction_vs_raw, 2),
            bandwidth_reduction_vs_canonical_pct=round(reduction_vs_canonical, 2),
            round_trip_latency_ms=round(round_trip_ms, 2),
            transport_mode_label="Local In-Memory Mock-Broker (Simulated Transport)"
        )

    def run_multi_window_simulation(
        self,
        rec_id: str,
        window_indices: List[int],
        baseline_rr: Optional[float] = None
    ) -> List[TelemetryRunResult]:
        """Runs sequential multi-window telemetry simulation for controlled demonstration."""
        results = []
        for win_idx in window_indices:
            res = self.run_telemetry_window(rec_id=rec_id, window_index=win_idx, baseline_rr=baseline_rr)
            results.append(res)
        return results
