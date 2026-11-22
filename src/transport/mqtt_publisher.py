"""
CAESP-Prioritized, Reliability-Gated MQTT Telemetry Publisher.
Enforces deterministic Stop-and-Wait application-level acknowledgment, crash-resilient
durable outbox persistence, Live/Research boundary privacy, and zero raw waveform transmission.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Callable

from src.semantic_communication.eshe_schema import ESHEEvent
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.semantic_communication.caesp_scorer import CAESPScorer, CAESPScoreResult, CAESPTier
from src.semantic_communication.caesp_queue import CAESPEventQueue, PrioritizedESHEEvent
from src.transport.mqtt_config import (
    MQTTTransportConfig,
    TransportQoS,
    ApplicationAck,
    AckStatus,
    generate_patient_pseudonym,
)
from src.transport.durable_storage import DurableOutbox
from src.transport.telemetry_metrics import TransportMetricsTracker
from src.transport.mock_broker import MockMQTTBroker

# Optional paho-mqtt live import
try:
    import paho.mqtt.client as paho_mqtt
    PAHO_AVAILABLE = True
except ImportError:
    paho_mqtt = None
    PAHO_AVAILABLE = False

logger = logging.getLogger("CAESPMQTTPublisher")


class CAESPMQTTPublisher:
    """
    Semantic Telemetry Publisher connecting CAESP priority queues to MQTT transport.
    Features:
    - Stop-and-Wait single in-flight transmission for deterministic CAESP priority ordering.
    - Durable outbox persistence (events survive process restart).
    - True application-level ACK handling (PUBACK alone does NOT remove events).
    - Opaque patient pseudonymization on all topics.
    - Strict live/research boundary and zero raw waveform transmission enforcement.
    """

    def __init__(
        self,
        config: Optional[MQTTTransportConfig] = None,
        outbox: Optional[DurableOutbox] = None,
        metrics: Optional[TransportMetricsTracker] = None,
        scorer: Optional[CAESPScorer] = None,
        mock_broker: Optional[MockMQTTBroker] = None,
        serialization_format: str = "compact_json"  # "canonical_json", "compact_json", "compact_bytes"
    ):
        self.config = config or MQTTTransportConfig()
        self.outbox = outbox or DurableOutbox()
        self.metrics = metrics or TransportMetricsTracker()
        self.scorer = scorer or CAESPScorer()
        self.queue = CAESPEventQueue(scorer=self.scorer)
        self.mock_broker = mock_broker
        self.serialization_format = serialization_format

        # Internal state
        self._connected: bool = False
        self._current_in_flight: Optional[Dict[str, Any]] = None
        self._in_flight_send_time: Optional[float] = None
        self._in_flight_retries: int = 0
        self._paho_client = None

        if self.mock_broker:
            self.mock_broker.register_client(
                client_id=self.config.client_id,
                on_message=self._on_mqtt_message,
                on_publish=self._on_broker_puback
            )
            # Subscribe to publisher's application acknowledgment topic
            ack_topic = self.config.get_ack_topic()
            self.mock_broker.subscribe(self.config.client_id, ack_topic, qos=int(self.config.qos))
            self._connected = True

    def connect(self) -> bool:
        """Connects publisher to configured MQTT broker (live or mock)."""
        if self.mock_broker:
            self.mock_broker.reconnect_client(self.config.client_id)
            self._connected = True
            self.metrics.record_reconnection()
            # On reconnect, requeue any in-flight event back to PENDING for priority re-evaluation
            self.outbox.requeue_in_flight()
            self._current_in_flight = None
            return True

        if not PAHO_AVAILABLE:
            raise RuntimeError("paho-mqtt library is not installed in the environment.")

        try:
            self._paho_client = paho_mqtt.Client(
                client_id=self.config.client_id,
                clean_session=self.config.clean_session
            )
            if self.config.username:
                self._paho_client.username_pw_set(self.config.username, self.config.password)
            if self.config.use_tls:
                self._paho_client.tls_set()

            self._paho_client.on_connect = self._on_paho_connect
            self._paho_client.on_message = self._on_paho_message
            self._paho_client.on_publish = self._on_paho_publish
            self._paho_client.on_disconnect = self._on_paho_disconnect

            self._paho_client.connect(
                self.config.broker_host,
                self.config.broker_port,
                keepalive=self.config.keepalive_sec
            )
            self._paho_client.loop_start()
            self._connected = True
            self.outbox.requeue_in_flight()
            self._current_in_flight = None
            return True
        except Exception as e:
            logger.error(f"Failed to connect live MQTT client: {e}")
            self._connected = False
            return False

    def disconnect(self) -> None:
        """Gracefully disconnects publisher from broker."""
        self._connected = False
        if self.mock_broker:
            self.mock_broker.disconnect_client(self.config.client_id)
        elif self._paho_client:
            self._paho_client.loop_stop()
            self._paho_client.disconnect()

    def is_connected(self) -> bool:
        """Reports whether the transport layer is currently connected."""
        if self.mock_broker:
            return self.mock_broker.is_connected(self.config.client_id)
        return self._connected

    def enqueue_event(
        self,
        event: ESHEEvent,
        baseline_rr: Optional[float] = None
    ) -> PrioritizedESHEEvent:
        """
        Validates, scores with CAESP, serializes, and durably persists an ESHE event into the outbox.
        Enforces privacy, boundary separation, and raw waveform exclusion.
        """
        # Privacy & Boundary Verification 1: Live mode must not contain research metadata
        mode_str = event.pipeline_mode if isinstance(event.pipeline_mode, str) else event.pipeline_mode.value
        if mode_str == "LIVE_INFERENCE" and event.research_metadata is not None:
            raise ValueError(
                f"Privacy violation: Live inference event {event.event_id} cannot contain research metadata."
            )

        # Verification 2: Ensure raw waveforms are never transmitted in ordinary telemetry
        event_dict = event.model_dump()
        for forbidden in ["raw_ecg_waveform", "raw_ppg_waveform", "samples", "signals"]:
            if forbidden in event_dict:
                raise ValueError(f"Waveform leakage detected: '{forbidden}' is not permitted in semantic telemetry.")

        # Score event using CAESP
        score_res = self.scorer.score_event(event, baseline_rr=baseline_rr)

        # Derive topic with opaque patient pseudonym
        patient_id = event.original_signal_reference.patient_id if event.original_signal_reference else "anonymous"
        if score_res.priority_tier == CAESPTier.MANUAL_REVIEW_REQUIRED or event.requires_review:
            topic = self.config.get_urgent_topic(mode_str, patient_id)
        else:
            topic = self.config.get_telemetry_topic(mode_str, patient_id)

        # Serialize payload according to configured format
        if self.serialization_format == "canonical_json":
            payload_str = ESHESerializer.to_json(event, indent=None)
        elif self.serialization_format == "compact_bytes":
            # Hex-encoded string for SQLite text storage
            payload_str = ESHESerializer.to_compact_bytes(event).hex()
        else:  # "compact_json" default
            payload_str = ESHESerializer.to_compact_json(event)

        # Enqueue into in-memory CAESP queue
        prioritized = self.queue.enqueue(event, baseline_rr=baseline_rr)

        # Persist into durable SQLite outbox
        self.outbox.enqueue(
            event_id=event.event_id,
            tier_rank=score_res.tier_rank,
            composite_score=score_res.composite_score,
            timestamp_iso=event.timestamp,
            sequence_id=prioritized.sequence_id,
            payload_str=payload_str,
            topic=topic
        )

        self.metrics.record_enqueue(len(payload_str.encode("utf-8")))
        return prioritized

    def step_transmission(self) -> Optional[str]:
        """
        Drives the Stop-and-Wait transmission loop:
        1. Checks if current in-flight event has timed out waiting for Application ACK; retries if needed.
        2. If channel is idle (no in-flight event), fetches the next highest CAESP priority event from durable outbox.
        3. Publishes with QoS 1.
        Returns event_id of dispatched event, or None if idle/waiting.
        """
        if not self.is_connected():
            return None

        now = time.time()

        # Check existing in-flight event timeout
        if self._current_in_flight is not None:
            elapsed = now - (self._in_flight_send_time or now)
            if elapsed > self.config.app_ack_timeout_sec:
                # Timed out waiting for Application ACK
                if self._in_flight_retries < self.config.max_app_retries:
                    eid = self._current_in_flight["event_id"]
                    self._in_flight_retries += 1
                    self.metrics.record_retry()
                    self._dispatch_in_flight()
                    return eid
                else:
                    # Max retries exhausted
                    eid = self._current_in_flight["event_id"]
                    logger.error(f"Event {eid} exhausted {self.config.max_app_retries} retries without Application ACK.")
                    self.outbox.mark_failed(eid)
                    self._current_in_flight = None
                    self._in_flight_send_time = None
                    self._in_flight_retries = 0
            else:
                # Still waiting for Application ACK
                return None

        # Fetch next event in strict CAESP order from durable outbox
        next_event = self.outbox.get_next_pending()
        if next_event is None:
            return None

        self._current_in_flight = next_event
        self._in_flight_retries = 0
        self._dispatch_in_flight()
        return next_event["event_id"]

    def _dispatch_in_flight(self) -> None:
        """Dispatches the currently assigned in-flight event to the MQTT broker."""
        if not self._current_in_flight:
            return

        item = self._current_in_flight
        eid = item["event_id"]
        topic = item["topic"]
        payload_str = item["payload_str"]

        if self.serialization_format == "compact_bytes":
            payload_bytes = bytes.fromhex(payload_str)
        else:
            payload_bytes = payload_str.encode("utf-8")

        self.outbox.mark_in_flight(eid)
        self._in_flight_send_time = time.time()

        # Publish via mock or live client with configured QoS (QoS 1)
        qos_val = int(self.config.qos)
        if self.mock_broker:
            self.mock_broker.publish(
                publisher_id=self.config.client_id,
                topic=topic,
                payload=payload_bytes,
                qos=qos_val
            )
        elif self._paho_client:
            self._paho_client.publish(topic, payload_bytes, qos=qos_val)

        self.metrics.record_publish(len(payload_bytes))

    def handle_application_ack(self, ack_payload: bytes) -> bool:
        """
        Processes an incoming ApplicationAck payload.
        Removes the event from the durable outbox ONLY if status is SUCCESS.
        """
        try:
            ack_json = ack_payload.decode("utf-8")
            ack = ApplicationAck.model_validate_json(ack_json)
        except Exception as e:
            logger.error(f"Failed to parse application ACK payload: {e}")
            return False

        if self._current_in_flight and self._current_in_flight["event_id"] == ack.event_id:
            latency_ms = (time.time() - (self._in_flight_send_time or time.time())) * 1000.0
            if ack.status in (AckStatus.RECEIVED_AND_VALIDATED, AckStatus.DUPLICATE_IGNORED):
                self.outbox.mark_acknowledged(ack.event_id)
                self.metrics.record_app_ack(latency_ms)
                self._current_in_flight = None
                self._in_flight_send_time = None
                self._in_flight_retries = 0
                return True
            else:
                logger.warning(f"Application NACK received for {ack.event_id}: {ack.error_detail}")
                self.metrics.record_app_nack()
                self.outbox.mark_failed(ack.event_id)
                self._current_in_flight = None
                self._in_flight_send_time = None
                self._in_flight_retries = 0
                return False
        else:
            # Stale or unexpected ACK
            if ack.status == AckStatus.RECEIVED_AND_VALIDATED:
                self.outbox.mark_acknowledged(ack.event_id)
            return False

    def flush_all(self, max_iterations: int = 1000) -> int:
        """
        Synchronously flushes all pending outbox events until empty or iterations exhausted.
        Useful for batch benchmark experiments.
        """
        dispatched = 0
        iters = 0
        while self.outbox.get_pending_count() > 0 and iters < max_iterations:
            eid = self.step_transmission()
            if eid:
                dispatched += 1
            iters += 1
        return dispatched

    # -------------------------------------------------------------
    # Internal Callbacks
    # -------------------------------------------------------------
    def _on_broker_puback(self, mid: int) -> None:
        """Broker-level PUBACK received. Does NOT remove event from durable outbox."""
        self.metrics.record_puback()

    def _on_mqtt_message(self, topic: str, payload: bytes, qos: int) -> None:
        """Receives incoming messages on subscribed topics (such as application ACKs)."""
        if topic == self.config.get_ack_topic():
            self.handle_application_ack(payload)

    def _on_paho_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            ack_topic = self.config.get_ack_topic()
            self._paho_client.subscribe(ack_topic, qos=int(self.config.qos))
        else:
            self._connected = False

    def _on_paho_disconnect(self, client, userdata, rc):
        self._connected = False

    def _on_paho_publish(self, client, userdata, mid):
        self._on_broker_puback(mid)

    def _on_paho_message(self, client, userdata, msg):
        self._on_mqtt_message(msg.topic, msg.payload, msg.qos)
