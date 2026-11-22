"""
Deduplicating, Idempotent MQTT Semantic Telemetry Subscriber.
Enforces persistent processed-event deduplication, strict schema/boundary validation,
dead-letter recording, and priority topic routing (urgent vs. ordinary telemetry).
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional, Callable, Dict, Any, List

from src.semantic_communication.eshe_schema import ESHEEvent
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.transport.mqtt_config import (
    MQTTTransportConfig,
    TransportQoS,
    ApplicationAck,
    AckStatus,
    DeadLetterRecord,
)
from src.transport.durable_storage import DurableReceiverStore
from src.transport.telemetry_metrics import TransportMetricsTracker
from src.transport.mock_broker import MockMQTTBroker

try:
    import paho.mqtt.client as paho_mqtt
    PAHO_AVAILABLE = True
except ImportError:
    paho_mqtt = None
    PAHO_AVAILABLE = False

logger = logging.getLogger("ESHEMQTTSubscriber")


class ESHEMQTTSubscriber:
    """
    Semantic Telemetry Subscriber.
    Features:
    - Persistent SQLite deduplication tracking (survives restarts).
    - Validation of ESHE schema and strict Live/Research boundary rules.
    - Dead-letter logging: corrupted or violating events are durably recorded.
    - Idempotency: duplicate deliveries return ACK to clear publisher outbox without re-processing.
    - Clinical topic separation: routes urgent manual-review events to dedicated urgent handler.
    """

    def __init__(
        self,
        config: Optional[MQTTTransportConfig] = None,
        store: Optional[DurableReceiverStore] = None,
        metrics: Optional[TransportMetricsTracker] = None,
        mock_broker: Optional[MockMQTTBroker] = None,
        on_telemetry_event: Optional[Callable[[ESHEEvent, str], None]] = None,
        on_urgent_event: Optional[Callable[[ESHEEvent, str], None]] = None
    ):
        if config is None:
            self.config = MQTTTransportConfig(client_id="cardioresp_receiver_01")
        elif config.client_id == "cardioresp_edge_01":
            self.config = config.model_copy(update={"client_id": "cardioresp_receiver_01"})
        else:
            self.config = config

        self.store = store or DurableReceiverStore()
        self.metrics = metrics or TransportMetricsTracker()
        self.mock_broker = mock_broker
        self.on_telemetry_event = on_telemetry_event
        self.on_urgent_event = on_urgent_event

        self.received_events: List[ESHEEvent] = []
        self._connected: bool = False
        self._paho_client = None

        if self.mock_broker:
            self.mock_broker.register_client(
                client_id=self.config.client_id,
                on_message=self._on_mqtt_message
            )
            # Subscribe to all telemetry and urgent streams
            sub_pattern = f"{self.config.topic_prefix}/+/patients/+/#"
            self.mock_broker.subscribe(self.config.client_id, sub_pattern, qos=int(self.config.qos))
            self._connected = True

    def connect(self) -> bool:
        """Connects subscriber to configured MQTT broker."""
        if self.mock_broker:
            self.mock_broker.reconnect_client(self.config.client_id)
            self._connected = True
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
            self._paho_client.on_disconnect = self._on_paho_disconnect

            self._paho_client.connect(
                self.config.broker_host,
                self.config.broker_port,
                keepalive=self.config.keepalive_sec
            )
            self._paho_client.loop_start()
            self._connected = True
            return True
        except Exception as e:
            logger.error(f"Failed to connect subscriber to live broker: {e}")
            self._connected = False
            return False

    def disconnect(self) -> None:
        """Disconnects subscriber from broker."""
        self._connected = False
        if self.mock_broker:
            self.mock_broker.disconnect_client(self.config.client_id)
        elif self._paho_client:
            self._paho_client.loop_stop()
            self._paho_client.disconnect()

    def process_incoming_payload(self, topic: str, payload_bytes: bytes) -> bool:
        """
        Core ingestion pipeline:
        1. Deserializes payload (handles compact JSON, canonical JSON, compact bytes).
        2. Validates schema, boundary rules, and identity.
        3. Checks persistent deduplication store.
        4. Emits ApplicationAck back to publisher.
        5. Dispatches to urgent or routine telemetry callback.
        """
        self.metrics.record_receive(len(payload_bytes))

        # 1. Attempt deserialization
        event: Optional[ESHEEvent] = None
        raw_str = ""
        try:
            # Check if payload is zlib-compressed binary
            if payload_bytes.startswith(b"\x78\x9c") or payload_bytes.startswith(b"\x78\xda") or payload_bytes.startswith(b"\x78\x01"):
                event = ESHESerializer.from_compact_bytes(payload_bytes)
                raw_str = f"<compressed_bytes_{len(payload_bytes)}B>"
            else:
                raw_str = payload_bytes.decode("utf-8")
                # Try compact JSON first, then canonical JSON
                if "eid" in raw_str:
                    event = ESHESerializer.from_compact_json(raw_str)
                else:
                    event = ESHESerializer.from_json(raw_str)
        except Exception as e:
            # Unparseable / corrupted payload -> Dead Letter
            rec_id = f"dl_{uuid.uuid4().hex[:8]}"
            self.store.record_dead_letter(
                record_id=rec_id,
                raw_payload_str=raw_str or str(payload_bytes[:100]),
                topic=topic,
                error_reason=f"DeserializationError: {str(e)}"
            )
            self.metrics.record_dead_letter()
            self._send_ack("unknown_event", AckStatus.DEAD_LETTER, error_detail=str(e))
            return False

        eid = event.event_id

        # 2. Strict Semantic & Privacy Boundary Validation
        mode_str = event.pipeline_mode if isinstance(event.pipeline_mode, str) else event.pipeline_mode.value
        if mode_str == "LIVE_INFERENCE" and event.research_metadata is not None:
            err = f"Privacy violation: Live inference event {eid} cannot contain research metadata."
            self.store.record_dead_letter(
                record_id=f"dl_{eid}",
                raw_payload_str=raw_str,
                topic=topic,
                error_reason=err
            )
            self.metrics.record_dead_letter()
            self._send_ack(eid, AckStatus.VALIDATION_FAILED, error_detail=err)
            return False

        # Verify zero raw waveforms in semantic telemetry
        event_dict = event.model_dump()
        for forbidden in ["raw_ecg_waveform", "raw_ppg_waveform", "samples", "signals"]:
            if forbidden in event_dict:
                err = f"Waveform leakage detected: '{forbidden}' is forbidden in telemetry."
                self.store.record_dead_letter(
                    record_id=f"dl_{eid}",
                    raw_payload_str=raw_str,
                    topic=topic,
                    error_reason=err
                )
                self.metrics.record_dead_letter()
                self._send_ack(eid, AckStatus.VALIDATION_FAILED, error_detail=err)
                return False

        # 3. Persistent Deduplication Check
        if self.store.is_processed(eid):
            # Already processed -> Re-emit ACK so publisher outbox clears, but DO NOT re-process downstream
            self.metrics.record_duplicate()
            self._send_ack(eid, AckStatus.DUPLICATE_IGNORED)
            return True

        # 4. Durable Recording of Successful Processing
        self.store.record_success(eid, topic)
        self.received_events.append(event)

        # 5. Emit Application-Level ACK to Publisher (Milestone 8 contract: RECEIVED_AND_VALIDATED)
        self._send_ack(eid, AckStatus.RECEIVED_AND_VALIDATED)

        # 6. Priority Topic Routing
        is_urgent = topic.endswith("/urgent") or event.requires_review
        if is_urgent and self.on_urgent_event:
            self.on_urgent_event(event, topic)
        elif self.on_telemetry_event:
            self.on_telemetry_event(event, topic)

        return True

    def _send_ack(self, event_id: str, status: AckStatus, error_detail: Optional[str] = None) -> None:
        """Publishes an ApplicationAck back to the publisher client."""
        ack = ApplicationAck(
            event_id=event_id,
            status=status,
            receiver_id=self.config.client_id,
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            error_detail=error_detail
        )
        ack_bytes = ack.model_dump_json().encode("utf-8")
        ack_topic = self.config.get_ack_topic("cardioresp_edge_01")  # Default edge publisher topic

        if self.mock_broker:
            self.mock_broker.publish(
                publisher_id=self.config.client_id,
                topic=ack_topic,
                payload=ack_bytes,
                qos=1
            )
        elif self._paho_client and self._connected:
            self._paho_client.publish(ack_topic, ack_bytes, qos=1)

    # -------------------------------------------------------------
    # Internal Callbacks
    # -------------------------------------------------------------
    def _on_mqtt_message(self, topic: str, payload: bytes, qos: int) -> None:
        """Invoked when message arrives on subscribed topic."""
        # Avoid processing ACKs meant for publisher
        if "/acks/" in topic:
            return
        self.process_incoming_payload(topic, payload)

    def _on_paho_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            sub_pattern = f"{self.config.topic_prefix}/+/patients/+/#"
            self._paho_client.subscribe(sub_pattern, qos=int(self.config.qos))
        else:
            self._connected = False

    def _on_paho_disconnect(self, client, userdata, rc):
        self._connected = False

    def _on_paho_message(self, client, userdata, msg):
        self._on_mqtt_message(msg.topic, msg.payload, msg.qos)
