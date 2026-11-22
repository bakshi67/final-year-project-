"""
MQTT Transport Configuration and Topic Taxonomy for CardioRespNet Semantic Telemetry.
Defines broker settings, opaque patient pseudonymization, topic routing schemas,
and application-level acknowledgment payloads.
"""

import hashlib
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict, field_validator


class TransportQoS(int, Enum):
    """MQTT Quality of Service levels."""
    AT_MOST_ONCE = 0
    AT_LEAST_ONCE = 1
    EXACTLY_ONCE = 2  # Not used for lightweight telemetry; QoS 1 with app ACKs used instead


class AckStatus(str, Enum):
    """Application-level acknowledgment status conforming to approved Milestone 8 semantics."""
    RECEIVED_AND_VALIDATED = "RECEIVED_AND_VALIDATED"
    DUPLICATE_IGNORED = "DUPLICATE_IGNORED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    DEAD_LETTER = "DEAD_LETTER"
    # Backward compatibility alias
    SUCCESS = "RECEIVED_AND_VALIDATED"


def generate_patient_pseudonym(patient_id: str, salt: str = "cardioresp_salt_v1") -> str:
    """
    Derives an opaque, deterministic pseudonymous identifier from raw patient ID.
    Guarantees raw identifiers (e.g., s29125) are never exposed in plaintext MQTT topics.
    """
    if not patient_id:
        return "pt_anonymous"
    h = hashlib.sha256(f"{salt}:{patient_id}".encode("utf-8")).hexdigest()[:12]
    return f"pt_{h}"


class ApplicationAck(BaseModel):
    """
    Application-level acknowledgment payload sent by the receiver back to publisher.
    Distinct from MQTT network PUBACK; confirms semantic validation and durable processing.
    """
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., description="Correlated ESHE event_id")
    status: AckStatus = Field(..., description="Processing outcome")
    receiver_id: str = Field(..., description="Identity of receiving node")
    timestamp_iso: str = Field(..., description="ISO 8601 timestamp of processing")
    error_detail: Optional[str] = Field(None, description="Error reason if validation failed")

    @field_validator("status", mode="before")
    @classmethod
    def normalize_ack_status(cls, v: Any) -> Any:
        if v == "SUCCESS" or getattr(v, "name", None) == "SUCCESS":
            return AckStatus.RECEIVED_AND_VALIDATED
        return v


class DeadLetterRecord(BaseModel):
    """
    Durable dead-letter record for unprocessable or corrupt incoming payloads.
    Ensures invalid events are never silently discarded.
    """
    model_config = ConfigDict(extra="forbid")

    record_id: str
    topic: str
    raw_payload_str: str
    error_reason: str
    received_at_iso: str
    client_id: Optional[str] = None


class MQTTTransportConfig(BaseModel):
    """
    Configuration parameters for MQTT semantic communication layer.
    """
    model_config = ConfigDict(extra="forbid")

    broker_host: str = Field("localhost", description="MQTT broker hostname or IP")
    broker_port: int = Field(1883, ge=1, le=65535, description="MQTT broker TCP port")
    keepalive_sec: int = Field(60, ge=5, le=3600, description="Keepalive ping interval in seconds")
    client_id: str = Field("cardioresp_edge_01", description="Unique client identifier")
    qos: TransportQoS = Field(TransportQoS.AT_LEAST_ONCE, description="Default MQTT QoS level (QoS 1)")
    clean_session: bool = Field(False, description="Persistent MQTT session flag")
    username: Optional[str] = Field(None, description="Broker authentication username")
    password: Optional[str] = Field(None, description="Broker authentication password")
    use_tls: bool = Field(False, description="Enable TLS/SSL encryption")

    # Timeouts and retries for stop-and-wait application acknowledgment
    app_ack_timeout_sec: float = Field(2.0, gt=0.1, le=60.0, description="Timeout waiting for application ACK")
    max_app_retries: int = Field(3, ge=1, le=10, description="Max delivery retries before dead-lettering")
    retry_backoff_sec: float = Field(0.5, ge=0.05, le=10.0, description="Backoff between transmission retries")

    # Topic Taxonomy Configuration
    topic_prefix: str = Field("cardioresp/v1", description="Root topic hierarchy namespace")
    salt: str = Field("cardioresp_salt_v1", description="Pseudonymization salt for patient IDs")

    def get_telemetry_topic(self, pipeline_mode: str, patient_id: str) -> str:
        """Constructs ordinary telemetry topic using pseudonymous patient identifier."""
        mode_str = "live" if pipeline_mode == "LIVE_INFERENCE" else "research"
        pseudo = generate_patient_pseudonym(patient_id, self.salt)
        return f"{self.topic_prefix}/{mode_str}/patients/{pseudo}/telemetry"

    def get_urgent_topic(self, pipeline_mode: str, patient_id: str) -> str:
        """Constructs urgent manual-review topic using pseudonymous patient identifier."""
        mode_str = "live" if pipeline_mode == "LIVE_INFERENCE" else "research"
        pseudo = generate_patient_pseudonym(patient_id, self.salt)
        return f"{self.topic_prefix}/{mode_str}/patients/{pseudo}/urgent"

    def get_ack_topic(self, publisher_client_id: Optional[str] = None) -> str:
        """Constructs application acknowledgment topic for a publisher client."""
        cid = publisher_client_id or self.client_id
        return f"{self.topic_prefix}/acks/{cid}"

    def get_dead_letter_topic(self) -> str:
        """Constructs dead-letter queue topic for invalid/unparseable messages."""
        return f"{self.topic_prefix}/dead_letter/{self.client_id}"
