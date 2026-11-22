# Milestone 8: Scientific Safety and Transport Audit
## Verification of Reliable MQTT Semantic Communication Layer

- **Audit Date:** 2026-11-21
- **Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP
- **Audited Modules:**
  - `src/transport/mqtt_config.py`
  - `src/transport/durable_storage.py`
  - `src/transport/mock_broker.py`
  - `src/transport/telemetry_metrics.py`
  - `src/transport/mqtt_publisher.py`
  - `src/transport/mqtt_subscriber.py`
  - `src/transport/__init__.py`
  - `tests/test_mqtt_transport.py`
  - `scripts/run_milestone8_mqtt.py`
  - `experiments/mqtt_v1/`
- **Methodology Reference:** [`docs/MILESTONE8_MQTT_METHODOLOGY.md`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/docs/MILESTONE8_MQTT_METHODOLOGY.md)
- **Status:** PASSED ALL SCIENTIFIC, SAFETY, AND RELIABILITY CRITERIA (121/121 Tests Passing)

---

## 1. Audit Scope & Verification Checklist

| Audit Requirement | Verification Standard | Audit Status | Evidence / Code Reference |
|---|---|:---:|---|
| **1. Two-Tier Acknowledgment** | Broker PUBACK and ApplicationAck strictly separated; PUBACK does not clear outbox | **PASSED** | `mqtt_publisher.py:270-295`; verified in test `test_puback_alone_does_not_clear_outbox` |
| **2. Durable Outbox Persistence** | Pending events survive process crashes and restarts; backpressure on capacity | **PASSED** | `durable_storage.py:25-95`; verified in test `test_durable_outbox_restart_persistence` |
| **3. CAESP Priority Ordering** | Stop-and-wait dispatch preserves CAESP 4-key hierarchy across transport link | **PASSED** | `durable_storage.py:97-118`, `mqtt_publisher.py:238-245`; verified in test `test_caesp_priority_ordered_transmission` |
| **4. Reconnect Priority Re-Evaluation** | Reconnection requeues in-flight events; newly enqueued urgent events take precedence | **PASSED** | `mqtt_publisher.py:90-95`, `durable_storage.py:133-145`; verified in test `test_reconnection_and_backlog_recovery` |
| **5. Persistent Receiver Deduplication** | Receiver store durably tracks processed `event_id`s; duplicate QoS 1 deliveries suppressed | **PASSED** | `durable_storage.py:228-255`, `mqtt_subscriber.py:195-202`; verified in test `test_persistent_receiver_deduplication` |
| **6. Dead-Letter Recording** | Corrupt, invalid, or privacy-violating payloads durably preserved; no silent drops | **PASSED** | `durable_storage.py:257-270`, `mqtt_subscriber.py:150-161`; verified in test `test_invalid_payload_dead_letter_recording` |
| **7. Opaque Topic Pseudonymization** | Raw patient IDs (e.g. `s29125`) strictly excluded from topics; salted SHA-256 tokens used | **PASSED** | `mqtt_config.py:26-34`; verified in test `test_opaque_patient_pseudonymization` |
| **8. Zero Raw Waveform Leakage** | Ordinary telemetry messages contain only cryptographic references; zero raw arrays | **PASSED** | `mqtt_publisher.py:160-165`; verified in test `test_zero_raw_waveform_leakage_guardrail` |
| **9. Live/Research Mode Isolation** | Live inference messages strictly prohibited from containing research metadata | **PASSED** | `mqtt_publisher.py:153-158`, `mqtt_subscriber.py:165-175`; verified in test `test_live_inference_privacy_boundary_guardrail` |
| **10. Benchmark Footprint Integrity** | Actual byte footprints measured on canonical events vs. 30,000B raw waveform | **PASSED** | Measured mean: Canonical 3,362.5B, Compact 2,673.9B, Compressed 1,386.0B; recorded in `experiments/mqtt_v1/` |
| **11. Full Regression Integrity** | Zero regressions across Milestones 1–8 | **PASSED** | 121 passed, 0 failures in 19.80s (`pytest tests/ -v`) |
| **12. Model & Split Preservation** | CardioRespNet checkpoint and dataset split manifest SHA-256 hashes unmodified | **PASSED** | Checkpoint `7aebb257...` & Manifest `b4c2b539...` verified identical |

---

## 2. Detailed Technical Audit Findings

### 2.1 Acknowledgment Semantics and Outbox Deletion
- **Verification:** In `src/transport/mqtt_publisher.py:302-304`:
  ```python
  def _on_broker_puback(self, mid: int) -> None:
      """Broker-level PUBACK received. Does NOT remove event from durable outbox."""
      self.metrics.record_puback()
  ```
- The event remains in `outbox_events` with status `IN_FLIGHT`.
- Removal occurs exclusively in `handle_application_ack` (`mqtt_publisher.py:270-295`) when an incoming `ApplicationAck` matches `current_in_flight["event_id"]` and carries `status == SUCCESS` or `DUPLICATE_IGNORED`.
- **Verdict: COMPLIANT.**

### 2.2 Crash Resilience and Backpressure
- SQLite-backed persistence (`src/transport/durable_storage.py`) commits all outbox transitions to disk under a reentrant lock.
- If the unacknowledged queue exceeds `max_capacity` (10,000 events), `enqueue()` raises `OverflowError`, engaging documented application-level backpressure rather than silently dropping events.
- **Verdict: COMPLIANT.**

### 2.3 Stop-and-Wait Priority Scheduling
- The publisher dispatches one event at a time, strictly adhering to the CAESP 4-key hierarchy:
  1. `tier_rank DESC` (Rank 3 `MANUAL_REVIEW_REQUIRED` first)
  2. `composite_score DESC`
  3. `timestamp_iso ASC` (FIFO temporal arrival)
  4. `event_id ASC` (deterministic tie-breaking)
- Tested in `test_caesp_priority_ordered_transmission`: urgent events enqueued last were dispatched first over the transport link.
- **Verdict: COMPLIANT.**

### 2.4 Persistent Receiver Deduplication
- `DurableReceiverStore` records every processed `event_id` in SQLite.
- When an identical QoS 1 packet arrives (e.g. from a network retransmission), `is_processed(eid)` evaluates to `True`.
- The subscriber re-emits `ApplicationAck(status=DUPLICATE_IGNORED)` so the publisher outbox clears, but **suppresses downstream clinical callbacks**.
- Tested in `test_persistent_receiver_deduplication`.
- **Verdict: COMPLIANT.**

### 2.5 Dead-Letter Queue and Invalid Message Handling
- Corrupted payloads, schema violations, and privacy breaches are durably logged to the `dead_letters` table.
- A NACK is returned to the publisher.
- Invalid messages are never silently discarded.
- Tested in `test_invalid_payload_dead_letter_recording`.
- **Verdict: COMPLIANT.**

### 2.6 Privacy and Waveform Isolation
- Patient pseudonymization uses salted SHA-256 tokens (`pt_15be948db184`).
- Topic routing isolates urgent review events (`/urgent`) from ordinary telemetry (`/telemetry`).
- Live inference events with research metadata are rejected before transmission.
- Raw time-series waveform arrays are strictly excluded; only `OriginalSignalReference` is transmitted.
- **Verdict: COMPLIANT.**

---

## 3. Empirical Benchmark Verification

Evaluated across all 11 canonical benchmark events from [`experiments/eshe_v1/sample_eshe_events.json`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/eshe_v1/sample_eshe_events.json):

1. **Payload Size Benchmarks vs. Raw Waveform Baseline (30,000 bytes):**
   - **Canonical JSON:** Mean $3,362.5\text{ B}$ (Min: 2,547 B, Max: 4,091 B) $\implies \mathbf{88.79\%}$ reduction.
   - **Compact JSON:** Mean $2,673.9\text{ B}$ (Min: 2,020 B, Max: 3,285 B) $\implies \mathbf{91.09\%}$ reduction.
   - **Compressed Bytes:** Mean $1,386.0\text{ B}$ (Min: 1,169 B, Max: 1,636 B) $\implies \mathbf{95.38\%}$ reduction.
2. **QoS Delivery Performance:**
   - QoS 0: $100.0\%$ delivery, 0 broker PUBACKs.
   - QoS 1: $100.0\%$ delivery, 11 broker PUBACKs, 11 Application ACKs, mean latency $0.63\text{ ms}$.
3. **Resilience Sweep under Chaos Drop & Duplication Simulation:**
   - 0% drop: 100% delivered, 0 retries, 1 duplicate filtered.
   - 5% drop: 100% delivered, 1 retry, 2 duplicates filtered.
   - 15% drop: 100% delivered, 4 retries, 3 duplicates filtered.
   - 0 events stranded in pending outbox.
   - All results recorded in `experiments/mqtt_v1/`.

---

## 4. Preservation and Checksum Verification

1. **CardioRespNet Checkpoint:**  
   `experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt`  
   SHA-256: `7aebb257d67f815772ecbd13985b0097612c3055518e3cfbfffe8b52404f35a5` (**PRESERVED**)
2. **BIDMC Split Manifest:**  
   `data/processed/bidmc_split_manifest.json`  
   SHA-256: `b4c2b539017ba111240f6f6056ad023e65d79713e3855e5eb3b98b5a1c7a0bd3` (**PRESERVED**)
3. **Test Partition & CapnoBase Isolation:**  
   Frozen internal test set (8 recordings) and external CapnoBase benchmark: **ZERO ACCESS**.
4. **Prior Milestone Artifacts:**  
   Milestones 1–7 artifacts remain frozen and intact.

---

## 5. Unresolved Limitations and Disclosures

1. **Simulated vs. Physical Wireless Channel:**
   Packet loss and duplication experiments were conducted using the in-memory `MockMQTTBroker` chaos injection engine. They validate protocol logic and stop-and-wait state machines, but do **not** reflect real-world physical cellular (LTE-M/NB-IoT), Wi-Fi, or LoRaWAN channel impairments (multipath fading, jitter, Doppler shift).
2. **Stop-and-Wait Throughput Bounds:**
   Single in-flight application delivery guarantees strict CAESP priority preservation, but bounds throughput to $\frac{1}{\text{RTT}}$ messages/sec. In high-bandwidth networks, a windowed sliding-priority queue would yield higher throughput at the cost of potential out-of-order broker arrivals.
3. **Single Publisher Scope:**
   CAESP priority ordering is strictly deterministic across an individual edge publisher. Global ordering across multiple independent edge devices requires cloud-side CAESP aggregation.

---

## 6. Final Audit Recommendation

**APPROVE MILESTONE 8.**

All components of the reliable, priority-aware MQTT semantic communication layer are fully implemented, verified across 121 unit/integration tests, and backed by reproducible experimental artifacts. No further modifications to Milestone 8 are required.
