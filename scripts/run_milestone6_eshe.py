"""
Milestone 6 Demonstration & Benchmarking Script.
Executes the ESHE (Explainable Semantic Health Event) Framework on:
1. Dual-Pathway Validation: The 4 approved Milestone 4 validation windows
   demonstrated under BOTH LIVE_INFERENCE and RESEARCH_EVALUATION modes.
2. Clinical edge cases:
   - Zero-replaced PPG (EXPERIMENTAL_OOD_WARNING)
   - Degraded signal quality (SIGNAL_QUALITY_WARNING)
   - Degraded SQI with low uncertainty (Safety Override Verification)
3. Cryptographic waveform checksum provenance (SHA-256)
4. Telemetry size benchmarking:
   - Canonical Pretty JSON vs Canonical Compact JSON vs Field-Minified JSON vs Compressed Binary
   - Bandwidth savings vs raw waveform transmission
5. Serializes sample events and benchmark metrics to experiments/eshe_v1/.
"""

import sys
import json
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multimodal_rr_net import CardioRespNet
from src.models.dataset import get_bidmc_dataloaders
from src.clinical_nlp.explanation_generator import ClinicalExplanationEngine
from src.semantic_communication.eshe_builder import ESHEBuilder
from src.semantic_communication.eshe_serializer import ESHESerializer
from src.semantic_communication.eshe_schema import ESHEEvent


def run_milestone6_pipeline():
    print("=" * 80)
    print("MILESTONE 6: ESHE (EXPLAINABLE SEMANTIC HEALTH EVENT) FRAMEWORK")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = PROJECT_ROOT / "experiments" / "eshe_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load trained CardioRespNet checkpoint (Epoch 4, preserved)
    ckpt_path = PROJECT_ROOT / "experiments" / "cardiorespnet_bidmc_v1" / "best_checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model = CardioRespNet(d_model=64, gru_hidden=64, gru_layers=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # 2. Load validation dataset (patient-grouped, no internal test or CapnoBase)
    _, val_loader, _ = get_bidmc_dataloaders(batch_size=1, augment_train=False)
    val_dataset = val_loader.dataset

    # 3. Load saved Milestone 4 XAI metrics
    xai_path = PROJECT_ROOT / "experiments" / "cardiorespnet_xai_v1" / "xai_metrics.json"
    with open(xai_path, "r") as f:
        xai_metrics = json.load(f)
    xai_map = {item["window_meta"]["role"]: item for item in xai_metrics}

    selected_cases = [
        {"role": "ordinary_low_error_primary", "val_idx": 130, "rec_id": "bidmc43", "pt_id": "s29125", "win_idx": 6},
        {"role": "prolonged_pause_window", "val_idx": 198, "rec_id": "bidmc46", "pt_id": "s29866", "win_idx": 12},
        {"role": "high_prediction_error_tachypnea", "val_idx": 100, "rec_id": "bidmc32", "pt_id": "s17756", "win_idx": 7},
        {"role": "ordinary_low_error_secondary", "val_idx": 242, "rec_id": "bidmc53", "pt_id": "s32628", "win_idx": 25}
    ]

    engine = ClinicalExplanationEngine(engine_version="2.0.0")
    eshe_events = []
    size_benchmarks = []

    print("\n--- Part 1: Generating ESHE Events for Approved Validation Windows ---")
    for case in selected_cases:
        val_idx = case["val_idx"]
        item = val_dataset[val_idx]
        assert item["record_id"] == case["rec_id"]
        assert item["window_index"] == case["win_idx"]

        ecg_raw = item["ecg"].numpy()
        ppg_raw = item["ppg"].numpy()

        # Model forward pass
        ecg_t = item["ecg"].unsqueeze(0).to(device)
        ppg_t = item["ppg"].unsqueeze(0).to(device)
        with torch.no_grad():
            m_out = model(ecg_t, ppg_t)

        xai_entry = xai_map.get(case["role"])

        win_dict = {
            "recording_id": case["rec_id"],
            "window_index": case["win_idx"],
            "start_time_s": float(item["start_time_s"]),
            "end_time_s": float(item["end_time_s"]),
            "ecg_input": ecg_raw,
            "ppg_input": ppg_raw,
            "target_rr_ann1": float(item["rr_target"].item()),
            "target_is_valid_ann1": bool(item["rr_mask"].item() > 0.5),
            "has_prolonged_pause": bool(item["pause_flag"].item() > 0.5),
            "pause_flag": bool(item["pause_flag"].item() > 0.5),
            "prolonged_intervals_ann1": [18.5] if item["pause_flag"].item() > 0.5 else []
        }

        # 1A. LIVE_INFERENCE ESHE Event
        exp_live = engine.generate_explanation(
            window_dict=win_dict,
            model_output=m_out,
            xai_entry=xai_entry,
            patient_id=case["pt_id"],
            pipeline_mode="LIVE_INFERENCE"
        )
        event_live = ESHEBuilder.from_clinical_explanation(
            explanation=exp_live,
            raw_ecg=ecg_raw,
            raw_ppg=ppg_raw,
            storage_uri=f"telemetry://bidmc/{case['rec_id']}/w{case['win_idx']}.npz"
        )
        eshe_events.append(event_live)
        bench_live = ESHESerializer.measure_sizes(event_live)
        bench_live["event_id"] = event_live.event_id
        bench_live["pipeline_mode"] = event_live.pipeline_mode
        bench_live["event_type"] = event_live.event_type.value
        size_benchmarks.append(bench_live)

        print(f"\n[LIVE_INFERENCE] {case['role'].upper()}")
        print(f"  Event ID: {event_live.event_id} | Type: {event_live.event_type.value}")
        print(f"  Predicted RR: {event_live.predicted_rr_bpm:.1f} bpm | Uncertainty: {event_live.uncertainty_status} (sigma={event_live.model_uncertainty_sigma:.2f})")
        print(f"  Requires Review: {event_live.requires_review} | Priority Inputs: {event_live.priority_inputs}")
        print(f"  Raw Waveforms: {bench_live['raw_waveform_equivalent_bytes']:,} B -> Compressed ESHE: {bench_live['compact_bytes_compressed']} B ({bench_live['reduction_vs_raw_waveform_pct']:.1f}% bandwidth reduction)")

        # 1B. RESEARCH_EVALUATION ESHE Event
        exp_rsch = engine.generate_explanation(
            window_dict=win_dict,
            model_output=m_out,
            xai_entry=xai_entry,
            patient_id=case["pt_id"],
            pipeline_mode="RESEARCH_EVALUATION"
        )
        event_rsch = ESHEBuilder.from_clinical_explanation(
            explanation=exp_rsch,
            raw_ecg=ecg_raw,
            raw_ppg=ppg_raw,
            storage_uri=f"telemetry://bidmc/{case['rec_id']}/w{case['win_idx']}.npz"
        )
        eshe_events.append(event_rsch)
        bench_rsch = ESHESerializer.measure_sizes(event_rsch)
        bench_rsch["event_id"] = event_rsch.event_id
        bench_rsch["pipeline_mode"] = event_rsch.pipeline_mode
        bench_rsch["event_type"] = event_rsch.event_type.value
        size_benchmarks.append(bench_rsch)

        ref_str = f"{event_rsch.research_metadata.reference_rr_bpm:.1f} bpm" if event_rsch.research_metadata.reference_rr_bpm else "N/A"
        err_str = f"{event_rsch.research_metadata.prediction_error_bpm:.1f} bpm" if event_rsch.research_metadata.prediction_error_bpm else "N/A"
        print(f"\n[RESEARCH_EVALUATION] {case['role'].upper()}")
        print(f"  Event ID: {event_rsch.event_id} | Type: {event_rsch.event_type.value}")
        print(f"  Predicted RR: {event_rsch.predicted_rr_bpm:.1f} bpm | Ref RR: {ref_str} (Err: {err_str})")
        print(f"  Requires Review: {event_rsch.requires_review} (Reasons: {event_rsch.review_reasons})")
        print(f"  Raw Waveforms: {bench_rsch['raw_waveform_equivalent_bytes']:,} B -> Compressed ESHE: {bench_rsch['compact_bytes_compressed']} B ({bench_rsch['reduction_vs_raw_waveform_pct']:.1f}% reduction)")

    # 4. Generate Synthetic Edge Cases
    print("\n--- Part 2: Generating ESHE Events for Clinical Edge Cases ---")

    # Edge Case 1: Experimentally Zero-Replaced PPG (EXPERIMENTAL_OOD_WARNING)
    sample_item = val_dataset[130]
    win_missing_ppg = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": sample_item["ecg"].numpy(),
        "ppg_input": np.zeros_like(sample_item["ppg"].numpy()),
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    with torch.no_grad():
        ecg_t = sample_item["ecg"].unsqueeze(0).to(device)
        zeros_ppg = torch.zeros_like(ecg_t)
        out_ecg_only = model(ecg_t, zeros_ppg)

    exp_missing_ppg = engine.generate_explanation(
        window_dict=win_missing_ppg,
        model_output=out_ecg_only,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE",
        is_ppg_zero_replaced=True
    )
    event_ood = ESHEBuilder.from_clinical_explanation(
        explanation=exp_missing_ppg,
        raw_ecg=sample_item["ecg"].numpy(),
        raw_ppg=np.zeros_like(sample_item["ppg"].numpy())
    )
    eshe_events.append(event_ood)
    bench_ood = ESHESerializer.measure_sizes(event_ood)
    bench_ood["event_id"] = event_ood.event_id
    bench_ood["pipeline_mode"] = event_ood.pipeline_mode
    bench_ood["event_type"] = event_ood.event_type.value
    size_benchmarks.append(bench_ood)

    print(f"\n[EDGE CASE 1: ZERO-REPLACED PPG (OOD)]")
    print(f"  Type: {event_ood.event_type.value} | OOD: {event_ood.is_out_of_distribution} | Validated Unimodal: {event_ood.validated_unimodal_model}")
    print(f"  Requires Review: {event_ood.requires_review} (Reasons: {event_ood.review_reasons})")

    # Edge Case 2: Degraded Signal Quality (SIGNAL_QUALITY_WARNING)
    noisy_ecg = sample_item["ecg"].numpy().copy()
    noisy_ecg[0, : int(noisy_ecg.shape[1] * 0.45)] = 0.0  # 45% flatline -> UNUSABLE
    win_degraded = {
        "recording_id": "bidmc43",
        "window_index": 6,
        "start_time_s": 90.0,
        "end_time_s": 120.0,
        "ecg_input": noisy_ecg,
        "ppg_input": sample_item["ppg"].numpy(),
        "target_rr_ann1": 16.18,
        "target_is_valid_ann1": True,
        "has_prolonged_pause": False,
        "pause_flag": False
    }
    exp_degraded = engine.generate_explanation(
        window_dict=win_degraded,
        model_output=m_out,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )
    event_sqi = ESHEBuilder.from_clinical_explanation(
        explanation=exp_degraded,
        raw_ecg=noisy_ecg,
        raw_ppg=sample_item["ppg"].numpy()
    )
    eshe_events.append(event_sqi)
    bench_sqi = ESHESerializer.measure_sizes(event_sqi)
    bench_sqi["event_id"] = event_sqi.event_id
    bench_sqi["pipeline_mode"] = event_sqi.pipeline_mode
    bench_sqi["event_type"] = event_sqi.event_type.value
    size_benchmarks.append(bench_sqi)

    print(f"\n[EDGE CASE 2: DEGRADED ECG (SQI WARNING)]")
    print(f"  Type: {event_sqi.event_type.value} | ECG Tier: {event_sqi.signal_quality.ecg_quality_tier}")
    print(f"  Requires Review: {event_sqi.requires_review} (Reasons: {event_sqi.review_reasons})")

    # Edge Case 3: Degraded SQI with Low Uncertainty (Safety Override Test)
    low_unc_model_output = {
        "rr_pred": torch.tensor([[16.2]]),
        "log_variance": torch.tensor([[0.5]]),  # std ~1.28 bpm -> LOW tier
        "phase_profile": torch.zeros((1, 32))
    }
    exp_low_unc = engine.generate_explanation(
        window_dict=win_degraded,
        model_output=low_unc_model_output,
        patient_id="s29125",
        pipeline_mode="LIVE_INFERENCE"
    )
    event_low_unc = ESHEBuilder.from_clinical_explanation(
        explanation=exp_low_unc,
        raw_ecg=noisy_ecg,
        raw_ppg=sample_item["ppg"].numpy()
    )
    eshe_events.append(event_low_unc)
    bench_low_unc = ESHESerializer.measure_sizes(event_low_unc)
    bench_low_unc["event_id"] = event_low_unc.event_id
    bench_low_unc["pipeline_mode"] = event_low_unc.pipeline_mode
    bench_low_unc["event_type"] = event_low_unc.event_type.value
    size_benchmarks.append(bench_low_unc)

    print(f"\n[EDGE CASE 3: DEGRADED SQI WITH LOW UNCERTAINTY]")
    print(f"  Uncertainty: {event_low_unc.uncertainty_status} (sigma={event_low_unc.model_uncertainty_sigma:.2f})")
    print(f"  Requires Review: {event_low_unc.requires_review} | Review Suppressed? {not event_low_unc.requires_review}")

    # 5. Round-trip Integrity Verification
    print("\n--- Part 3: Round-Trip Integrity Verification ---")
    all_passed = True
    for ev in eshe_events:
        # Canonical JSON round-trip
        j_str = ESHESerializer.to_json(ev)
        restored_j = ESHESerializer.from_json(j_str)
        assert restored_j.event_id == ev.event_id

        # Compact bytes round-trip
        b_payload = ESHESerializer.to_compact_bytes(ev)
        restored_b = ESHESerializer.from_compact_bytes(b_payload)
        assert restored_b.event_id == ev.event_id
        assert restored_b.pipeline_mode == ev.pipeline_mode
        assert restored_b.event_type == ev.event_type
        assert restored_b.requires_review == ev.requires_review
        assert restored_b.is_out_of_distribution == ev.is_out_of_distribution
        if ev.predicted_rr_bpm is not None:
            assert abs(restored_b.predicted_rr_bpm - ev.predicted_rr_bpm) < 0.05
    print(f"  Successfully verified 100% round-trip fidelity across all {len(eshe_events)} generated ESHE events.")

    # 6. Save Sample Events and Benchmark Summary
    sample_json_path = output_dir / "sample_eshe_events.json"
    with open(sample_json_path, "w") as f:
        json.dump([e.model_dump() for e in eshe_events], f, indent=2)

    compact_json_path = output_dir / "sample_compact_eshe_events.json"
    with open(compact_json_path, "w") as f:
        json.dump([ESHESerializer.to_compact_dict(e) for e in eshe_events], f, indent=2)

    # Compute Aggregate Size Statistics
    avg_pretty = np.mean([b["canonical_json_pretty_bytes"] for b in size_benchmarks])
    avg_canon = np.mean([b["canonical_json_compact_bytes"] for b in size_benchmarks])
    avg_compact = np.mean([b["compact_json_bytes"] for b in size_benchmarks])
    avg_bytes = np.mean([b["compact_bytes_compressed"] for b in size_benchmarks])
    raw_equiv = 30000

    benchmark_summary = {
        "event_count": len(size_benchmarks),
        "raw_waveform_equivalent_bytes_per_30s": raw_equiv,
        "mean_canonical_json_pretty_bytes": round(float(avg_pretty), 1),
        "mean_canonical_json_compact_bytes": round(float(avg_canon), 1),
        "mean_compact_json_bytes": round(float(avg_compact), 1),
        "mean_compressed_compact_bytes": round(float(avg_bytes), 1),
        "mean_reduction_vs_raw_waveform_pct": round(float((1.0 - (avg_bytes / raw_equiv)) * 100.0), 2),
        "mean_reduction_vs_canonical_json_pct": round(float((1.0 - (avg_bytes / avg_canon)) * 100.0), 2),
        "per_event_measurements": size_benchmarks
    }

    bench_json_path = output_dir / "eshe_size_benchmark.json"
    with open(bench_json_path, "w") as f:
        json.dump(benchmark_summary, f, indent=2)

    print("\n" + "=" * 80)
    print("ESHE COMMUNICATION EFFICIENCY BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"  Raw Waveform Payload (30s @ 125 Hz bimodal) : {raw_equiv:,} bytes")
    print(f"  Mean Canonical Pretty JSON Size            : {avg_pretty:.1f} bytes")
    print(f"  Mean Canonical Compact JSON Size           : {avg_canon:.1f} bytes")
    print(f"  Mean Field-Minified Compact JSON Size      : {avg_compact:.1f} bytes")
    print(f"  Mean Compressed Compact Payload Size       : {avg_bytes:.1f} bytes")
    print(f"  Bandwidth Reduction vs. Raw Waveforms      : {benchmark_summary['mean_reduction_vs_raw_waveform_pct']:.2f}%")
    print(f"  Payload Reduction vs. Canonical JSON       : {benchmark_summary['mean_reduction_vs_canonical_json_pct']:.2f}%")
    print("=" * 80)
    print(f"Saved {len(eshe_events)} sample ESHE events to: {sample_json_path}")
    print(f"Saved compact events to: {compact_json_path}")
    print(f"Saved size benchmark metrics to: {bench_json_path}")
    print("=" * 80)


if __name__ == "__main__":
    run_milestone6_pipeline()
