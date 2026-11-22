# Milestone 8: MQTT Semantic Communication Methodology
## Reliable, Priority-Aware Telemetry Layer for Explainable Semantic Health Events

- **Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP
- **Target Pipeline:**  
  $$\text{CardioRespNet} \longrightarrow \text{XAI} \longrightarrow \text{Clinical NLP} \longrightarrow \text{ESHE} \longrightarrow \text{CAESP} \longrightarrow \mathbf{MQTT\;Publisher} \longrightarrow \mathbf{MQTT\;Broker} \longrightarrow \mathbf{MQTT\;Subscriber} \longrightarrow \mathbf{Event\;Receiver}$$
- **Module Path:** `src/transport/`
- **Status:** Approved Methodology, Implemented, Empirically Benchmarked

---

## 1. System Overview and Architectural Objectives

In remote patient monitoring over resource-constrained and unreliable wireless channels (cellular IoT, LoRaWAN, satellite links), transmitting continuous raw multi-channel physiological waveforms ($30\text{s} \times 125\text{Hz} \times 2\text{ channels} = 30,000\text{ bytes}$ per window) imposes severe transmission latency, battery drain, and channel congestion.

Milestone 8 integrates the **Explainable Semantic Health Event (ESHE)** representation and the **Confidence-Aware Explainable Semantic Prioritization (CAESP)** queue with an enterprise-grade **MQTT transport layer**.

### Core Operational Principles:
1. **Semantic Compression:** Transmits validated, self-describing clinical evidence messages instead of raw waveforms ($>91\%$ bandwidth reduction).
2. **Deterministic Priority Preservation:** Guarantees that urgent manual-review events (`MANUAL_REVIEW_REQUIRED`) are dispatched ahead of routine nominal telemetry across network links.
3. **Application-Level Reliability:** Distinguishes broker network delivery (`PUBACK`) from true application processing confirmation (`ApplicationAck`).
4. **Crash-Resilient Persistence:** Employs persistent SQLite-backed outbox and receiver deduplication stores to survive process restarts without data loss.
5. **Zero-PII Wire Privacy:** Employs opaque pseudonymous identifiers on all topic paths; excludes retrospective research targets from live topics.
6. **Zero Raw Waveform Transmission:** Ordinary telemetry messages carry only verifiable cryptographic references (`OriginalSignalReference`), with zero raw time-series arrays.

---

## 2. Acknowledgment Semantics: Transport vs. Application

MQTT Quality of Service Level 1 (QoS 1) provides network-level delivery confirmation between client and broker via the packet identifier (`PUBACK`). However, in edge-to-cloud healthcare systems:
- A broker `PUBACK` only confirms that the MQTT broker received the TCP packet; it does **not** guarantee that the downstream clinical receiving node validated, parsed, or durably committed the event.
- Network retransmissions under QoS 1 can produce duplicates at the subscriber.

### Two-Tier Acknowledgment Protocol:
```
Publisher (Edge)                 MQTT Broker                Subscriber (Receiver)
   │                                  │                                │
   ├─── PUBLISH (QoS 1, Topic) ───────►                                │
   │    [Event marked IN_FLIGHT]      │                                │
   │                                  ├─── PUBLISH (QoS 1, Topic) ─────►
   ◄─── PUBACK (Broker Mid) ──────────┤                                │
   │    [Network delivery confirmed;  │                                ├── Validate Schema
   │     Event REMAINS in Outbox]     │                                ├── Check Deduplication
   │                                  │                                ├── Durable Store Write
   │                                  │                                └── Invoke Handler
   │                                  │                                │
   │                                  │◄── PUBLISH (QoS 1, /acks/) ────┤
   │                                  │    [ApplicationAck: SUCCESS]   │
   │◄── PUBLISH (QoS 1, /acks/) ──────┤                                │
   │                                  │                                │
   └─── Mark ACKNOWLEDGED & Delete    │                                │
        from Durable Outbox           │                                │
```

1. **Broker PUBACK:** Confirms hop-by-hop broker receipt. Recorded in transport metrics; **never removes an event from the durable outbox**.
2. **Application-Level Acknowledgment (`ApplicationAck`):** Sent on dedicated topic `cardioresp/v1/acks/{publisher_client_id}` containing:
   - `event_id`: Unique event correlation identifier.
   - `status`: `SUCCESS`, `VALIDATION_FAILED`, or `DUPLICATE_IGNORED`.
   - `receiver_id`: Identifier of the processing receiver node.
   - `timestamp_iso`: UTC processing timestamp.
   - `error_detail`: Explanatory string if validation failed.
3. **Outbox Deletion Rule:** An event is deleted from the publisher outbox **only upon receipt of a valid `ApplicationAck` with status `SUCCESS` or `DUPLICATE_IGNORED`**.

---

## 3. Durable Storage and Crash Survival

### 3.1 Persistent Publisher Outbox (`DurableOutbox`)
To satisfy crash-survival requirements, the publisher utilizes a dedicated SQLite store (`outbox_events`):

```sql
CREATE TABLE IF NOT EXISTS outbox_events (
    event_id TEXT PRIMARY KEY,
    tier_rank INTEGER NOT NULL,
    composite_score REAL,
    timestamp_iso TEXT NOT NULL,
    sequence_id INTEGER NOT NULL,
    payload_str TEXT NOT NULL,
    topic TEXT NOT NULL,
    status TEXT NOT NULL, -- 'PENDING', 'IN_FLIGHT', 'ACKNOWLEDGED', 'FAILED'
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at_iso TEXT NOT NULL,
    last_attempt_at_iso TEXT
);
```

### Deterministic Retrieval Query:
When fetching the next pending event, the query replicates the CAESP 4-key hierarchy natively in SQL:
```sql
SELECT event_id, tier_rank, composite_score, timestamp_iso, sequence_id, payload_str, topic
FROM outbox_events
WHERE status = 'PENDING'
ORDER BY tier_rank DESC, composite_score DESC, timestamp_iso ASC, event_id ASC
LIMIT 1;
```

### Backpressure Enforcement:
If the number of unacknowledged events reaches `max_capacity` (default 10,000), `enqueue()` raises an `OverflowError`, engaging application backpressure. **Events are never silently dropped or truncated.**

### 3.2 Persistent Receiver Deduplication Store (`DurableReceiverStore`)
To ensure idempotency across receiver process restarts:
```sql
CREATE TABLE IF NOT EXISTS processed_events (
    event_id TEXT PRIMARY KEY,
    received_at_iso TEXT NOT NULL,
    status TEXT NOT NULL,
    topic TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dead_letters (
    record_id TEXT PRIMARY KEY,
    raw_payload_str TEXT NOT NULL,
    topic TEXT NOT NULL,
    error_reason TEXT NOT NULL,
    received_at_iso TEXT NOT NULL
);
```
- If an incoming `event_id` is present in `processed_events`, it is flagged as a network duplicate:
  - Recorded in `duplicates_filtered` metrics.
  - Re-emits `ApplicationAck(status=DUPLICATE_IGNORED)` to allow the publisher outbox to clear.
  - **Does NOT re-trigger downstream clinical alerts.**

---

## 4. Priority Scheduling and Ordering Boundaries

### 4.1 Stop-and-Wait Single In-Flight Transmission
To eliminate network packet reordering over intermediate multi-hop broker paths, the publisher enforces a **Stop-and-Wait single in-flight transmission model**:
1. The publisher dispatches the top-priority event from the outbox.
2. The event is marked `IN_FLIGHT`.
3. The publisher channel is locked until an `ApplicationAck` is received, or `app_ack_timeout_sec` expires.
4. Upon timeout, the in-flight event is retried up to `max_app_retries` (default 3 retries) with exponential backoff.
5. If retries are exhausted, the event is marked `FAILED`, and the channel unblocks for the next event.

### 4.2 Reconnection Priority Re-Evaluation
Upon broker disconnect and subsequent reconnect:
1. The publisher calls `outbox.requeue_in_flight()`.
2. All in-flight events revert to `PENDING`.
3. The next transmission step re-evaluates all pending events using the CAESP 4-key SQL query.
4. If a newly arrived urgent event (`tier_rank = 3`) was enqueued while offline, it is dispatched **immediately ahead of older routine telemetry**.

### 4.3 Documented Ordering Limits
- **Single-Publisher Scope:** CAESP priority ordering is strictly deterministic across a single publisher node.
- **Multi-Publisher Limits:** If multiple edge devices publish concurrently to the same broker, global inter-patient ordering at the broker depends on broker arrival timestamps. Global prioritization across patients requires cloud-side CAESP aggregation.

---

## 5. Privacy, Pseudonymization, and Topic Security

### 5.1 Opaque Patient Pseudonymization
To prevent Patient Health Information (PHI) leakage, direct identifiers (e.g. `s29125`) are **never** exposed in MQTT topic strings:
$$\text{Pseudonym} = \texttt{pt\_} + \text{SHA256}(\text{salt} \parallel \text{patient\_id})[0:12]$$
- Example: Patient `s29125` $\implies$ `pt_15be948db184`.
- Topic strings contain only the opaque token:
  - Urgent: `cardioresp/v1/live/patients/pt_15be948db184/urgent`
  - Telemetry: `cardioresp/v1/live/patients/pt_15be948db184/telemetry`

### 5.2 Live vs. Research Boundary Isolation
- In `LIVE_INFERENCE` mode, `event.research_metadata` must strictly be `None`.
- Both the publisher enqueue guardrail and the subscriber ingestion pipeline enforce this condition: any live message containing research labels or errors is rejected and diverted to the dead-letter queue.

### 5.3 Zero Raw Waveform Transmission
- Semantic telemetry conveys the model prediction, uncertainty, SQI, explanation, and `OriginalSignalReference`.
- Raw waveform sample arrays are strictly forbidden; any payload containing waveform keys raises a validation error.
- Signal verification is conducted via the cryptographic `waveform_checksum_sha256` reference.

---

## 6. Dead-Letter Queue and Receiver Error Handling

When an incoming payload:
1. Fails JSON/binary deserialization,
2. Violates Pydantic schema constraints,
3. Violates live/research privacy boundaries, or
4. Contains forbidden waveform arrays:

The receiver:
1. Rejects processing downstream.
2. Persists the unparseable string into `dead_letters` table (`DurableReceiverStore`).
3. Emits `ApplicationAck(status=VALIDATION_FAILED, error_detail=...)`.
4. Increments the `dead_letters_recorded` metric.
5. **Never silently drops corrupted or invalid telemetry.**

---

## 7. Clinical Governance and Disclaimer

All MQTT transport mechanisms, QoS levels, and stop-and-wait retries are **communication-engineering protocols** designed for reliable telemetry scheduling over bandwidth-constrained edge networks. They do **not** constitute medical device software, clinical alert diagnostic systems, or emergency dispatch protocols. All semantic health events must be verified by a licensed clinician before making medical decisions.
