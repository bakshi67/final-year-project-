# Milestone 8: MQTT Implementation and Empirical Benchmark Report
## Reliable, Priority-Aware Semantic Telemetry Transport for CardioRespNet

- **Project:** Explainable Semantic Communication Framework for AI-Assisted Remote Patient Monitoring Using Deep Learning and Clinical NLP
- **Module Implementation:** `src/transport/`
- **Experiment Artifacts:** `experiments/mqtt_v1/`
- **Methodology Reference:** [`docs/MILESTONE8_MQTT_METHODOLOGY.md`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/docs/MILESTONE8_MQTT_METHODOLOGY.md)
- **Status:** Fully Implemented, Experimentally Benchmarked, 121/121 Passing Tests

---

## 1. Executive Summary

Milestone 8 establishes the complete edge-to-cloud transport layer connecting the **CardioRespNet** inference pipeline, **ESHE** semantic event representation, and **CAESP** prioritization queue to a remote receiver via MQTT.

### Key Quantitative Outcomes:
1. **Bandwidth Footprint Reduction vs. Raw Waveform Baseline:**
   - **Raw Waveform Baseline:** $30,000\text{ bytes}$ ($30\text{s} \times 125\text{Hz} \times 2\text{ channels} \times 4\text{ bytes float32}$).
   - **Actual Canonical JSON (Measured Mean):** $3,362.5\text{ bytes}$ (**88.79% bandwidth reduction**).
   - **Actual Compact JSON (Measured Mean):** $2,673.9\text{ bytes}$ (**91.09% bandwidth reduction**).
   - **Actual Compressed Bytes (Measured Mean):** $1,386.0\text{ bytes}$ (**95.38% bandwidth reduction**).
2. **Reliability and Delivery Performance:**
   - **QoS 1 Delivery Success Rate:** **100.0%** across all 11 canonical benchmark events.
   - **Zero-Loss Resilience under Packet Drops:** Under simulated network loss conditions of $0\%$, $5\%$, and $15\%$ packet drop rates, the stop-and-wait retry mechanism achieved **100.0% unique delivery** with 0 pending unacknowledged events.
   - **Duplicate Suppression:** $100\%$ of injected network duplicates ($10\%$ duplication rate) were idempotently identified, recorded, and suppressed by the durable receiver store.
3. **Safety & Privacy Safeguards:**
   - **Opaque Pseudonymization:** Raw dataset patient IDs (e.g. `s29125`) are replaced with salted SHA-256 tokens (`pt_15be948db184`), completely eliminating direct identifiers from wire topics.
   - **Live/Research Isolation:** Live inference events containing research metadata are rejected at both publisher and subscriber boundaries.
   - **Zero Raw Waveform Leakage:** Confirmed that ordinary telemetry messages carry zero time-series waveform arrays.
   - **Two-Tier Acknowledgment:** Broker `PUBACK` alone does not clear the publisher outbox; only verified `ApplicationAck` removes an event.

---

## 2. Component Implementation Architecture

The transport layer is organized under `src/transport/`:

```
src/transport/
├── mqtt_config.py          # Configuration models, topic taxonomy, opaque pseudonym generator
├── durable_storage.py      # SQLite-backed DurableOutbox & DurableReceiverStore
├── mock_broker.py          # Hermetic in-memory MQTT broker supporting QoS 1, wildcards, and chaos testing
├── telemetry_metrics.py    # Thread-safe latency, throughput, and error metrics tracker
├── mqtt_publisher.py       # CAESPMQTTPublisher with stop-and-wait and durable outbox integration
├── mqtt_subscriber.py      # ESHEMQTTSubscriber with persistent deduplication and dead-letter queue
└── __init__.py             # Public package exports
```

### 2.1 Durable Publisher Outbox (`src/transport/durable_storage.py`)
- Employs SQLite storage (`outbox_events`) to persist pending events across process crashes and restarts.
- Features:
  - Atomic transaction commits.
  - CAESP 4-key scheduling query (`ORDER BY tier_rank DESC, composite_score DESC, timestamp_iso ASC, event_id ASC`).
  - Backpressure threshold (`max_capacity=10,000`): raises `OverflowError` rather than silently dropping packets.
  - Events are removed **only** upon receiving an application ACK with `status == SUCCESS`.

### 2.2 In-Memory Mock MQTT Broker (`src/transport/mock_broker.py`)
- Provides deterministic, local execution without requiring an external Mosquitto installation.
- Supports:
  - Standard MQTT topic matching with `+` and `#` wildcards.
  - QoS 0 and QoS 1 delivery with broker `PUBACK` dispatch.
  - Disconnect / reconnect state simulation.
  - Chaos injection: configurable `packet_drop_rate` and `duplicate_rate`.

### 2.3 CAESP-Prioritized MQTT Publisher (`src/transport/mqtt_publisher.py`)
- Interfaces `CAESPEventQueue` with `DurableOutbox`.
- Implements a single in-flight Stop-and-Wait protocol: dispatches the highest priority event, waits for application acknowledgment, and retries upon timeout.
- On reconnect: requeues in-flight events back to `PENDING` and re-evaluates dispatch order so newly enqueued urgent events take precedence.

### 2.4 Deduplicating MQTT Subscriber (`src/transport/mqtt_subscriber.py`)
- Deserializes compact JSON, canonical JSON, and compressed binary payloads via `ESHESerializer`.
- Queries persistent `DurableReceiverStore` to detect duplicate deliveries:
  - If duplicate: increments metrics, re-emits `ApplicationAck(DUPLICATE_IGNORED)` so publisher outbox clears, and suppresses downstream clinical callbacks.
  - If invalid/corrupt: preserves message in `dead_letters` table, emits NACK, and avoids crashing.
  - If valid: durably records success, emits `ApplicationAck(SUCCESS)`, and routes to `on_urgent_event` or `on_telemetry_event`.

---

## 3. Empirical Benchmark Results

Benchmarked using the 11 canonical benchmark events from [`experiments/eshe_v1/sample_eshe_events.json`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/eshe_v1/sample_eshe_events.json).

### 3.1 Actual Measured Payload Footprints vs. Raw Waveform Baseline

Recorded in [`experiments/mqtt_v1/mqtt_benchmark_results.json`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/mqtt_v1/mqtt_benchmark_results.json):

| Payload Representation | Mean Bytes | Min Bytes | Max Bytes | Bandwidth Reduction vs. Raw Waveform | Compression Ratio vs. Raw |
|---|:---:|:---:|:---:|:---:|:---:|
| **Raw Waveform Baseline** | **30,000.0** | 30,000 | 30,000 | 0.00% (Reference) | $1.00\times$ |
| **Canonical JSON** | **3,362.5** | 2,547 | 4,091 | **-88.79%** | $8.92\times$ |
| **Compact Minified JSON** | **2,673.9** | 2,020 | 3,285 | **-91.09%** | $11.22\times$ |
| **Zlib-Compressed Bytes** | **1,386.0** | 1,169 | 1,636 | **-95.38%** | **$21.65\times$** |

*Note: Raw waveform baseline corresponds to a 30-second window sampled at 125 Hz across 2 channels (ECG and PPG) in 32-bit float representation ($30 \times 125 \times 2 \times 4 = 30,000\text{ bytes}$).*

### 3.2 End-to-End Delivery Latency and QoS Comparison

| Metric | QoS 0 (At Most Once) | QoS 1 (At Least Once + Stop-and-Wait App ACK) |
|---|:---:|:---:|
| **Messages Enqueued** | 11 | 11 |
| **Messages Published** | 11 | 11 |
| **Broker PUBACKs Received** | 0 | 11 |
| **Application ACKs Received** | 11 | 11 |
| **Delivery Success Rate** | 100.0% | **100.0%** |
| **Mean Ingestion Latency** | $< 0.1\text{ ms}$ | **$0.63\text{ ms}$** |
| **P95 Ingestion Latency** | $< 0.1\text{ ms}$ | **$6.96\text{ ms}$** |
| **Pending Outbox at Completion** | 0 | **0** |

*Note: Ingestion latency reflects in-memory mock broker execution; physical network transmission will introduce propagation delay.*

---

## 4. Simulated Network Resilience and Packet Loss Sweep

Recorded in [`experiments/mqtt_v1/mqtt_resilience_results.json`](file:///c:/Users/ARGHA/Downloads/Final%20year%20project/experiments/mqtt_v1/mqtt_resilience_results.json):

> [!NOTE]
> Network drop and duplication experiments were conducted using the in-memory `MockMQTTBroker` chaos injection engine. They represent controlled simulation models and do not reflect physical wireless channel field tests.

| Simulated Drop Rate | Injected Duplicate Rate | Enqueued Events | Delivered Uniquely | Duplicates Filtered by Receiver | Publisher Retries Attempted | Final Delivery Success Rate | Unacknowledged Pending Outbox |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0%** | 10% | 11 | 11 | 1 | 0 | **100.0%** | **0** |
| **5%** | 10% | 11 | 11 | 2 | 1 | **100.0%** | **0** |
| **15%** | 10% | 11 | 11 | 3 | 4 | **100.0%** | **0** |

**Resilience Observations:**
1. Under severe $15\%$ packet loss, publisher stop-and-wait retries successfully recovered all dropped packets, achieving $100\%$ unique delivery without a single lost event.
2. The persistent receiver store cleanly identified all 3 network duplicates, recorded them in metrics, and suppressed duplicate clinical callbacks.

---

## 5. Privacy, Boundary Isolation, and Waveform Leakage Verification

1. **Opaque Topic Pseudonymization:**
   - Raw patient ID `s29125` is pseudonymized into `pt_15be948db184`.
   - Verified that neither `s29125` nor any direct patient identifier appears on wire topics or log payloads.
2. **Topic Separation:**
   - Urgent manual-review events route exclusively to:  
     `cardioresp/v1/{mode}/patients/{pseudonym}/urgent`
   - Routine telemetry events route exclusively to:  
     `cardioresp/v1/{mode}/patients/{pseudonym}/telemetry`
3. **Waveform Exclusion:**
   - Confirmed that semantic telemetry messages carry zero raw time-series arrays. Verified in test `test_zero_raw_waveform_leakage_guardrail`.
4. **Live Mode Privacy:**
   - In `LIVE_INFERENCE` mode, `research_metadata` is strictly prohibited. Confirmed in test `test_live_inference_privacy_boundary_guardrail`.

---

## 6. Regression and Preservation Verification

- **Full Project Test Suite:** 121 tests executed (`pytest tests/ -v`).
- **Result:** **121 passed, 0 failures** in 19.80s:
  - Milestone 1 & 2 (Signal Processing & Multimodal Segmentation): 25 passed.
  - Milestone 3 (CardioRespNet Model & Training Pipeline): 7 passed.
  - Milestone 4 (XAI & Modality Ablation): 10 passed.
  - Milestone 5 (Clinical NLP Explanation Engine): 16 passed.
  - Milestone 6 (ESHE Event Representation): 14 passed.
  - Milestone 7 (CAESP Scoring & Deterministic Prioritization): 17 passed.
  - Milestone 8 (MQTT Transport & Resilience Layer): 15 passed.
  - Benchmark Isolation (CapnoBase Quarantine): 17 passed.
- **Preservation Check:**
  - CardioRespNet checkpoint `experiments/cardiorespnet_bidmc_v1/best_checkpoint.pt`: **UNMODIFIED** (`7aebb257d67f...`).
  - BIDMC split manifest `data/processed/bidmc_split_manifest.json`: **UNMODIFIED** (`b4c2b539017b...`).
  - CapnoBase and internal BIDMC test split: strictly quarantined.
