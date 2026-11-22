"""
CapnoBase Preprocessing and Benchmark Feature Conditioning Pipeline.
Processes the 42 CapnoBase benchmark records at their native 300 Hz sampling rate.
Saves processed benchmark data strictly in data/processed/capnobase/.
CRITICAL: Tagged as FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN to prevent data leakage.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings
from src.acquisition.capnobase_loader import CapnoBaseLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi


class CapnoBasePipeline:
    """End-to-end processing pipeline for CapnoBase benchmark cases."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None
    ):
        self.loader = CapnoBaseLoader(data_dir=raw_dir)
        self.output_dir = output_dir or (settings.PROCESSED_DATA_DIR / "capnobase")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_case(self, case_id: str) -> Dict[str, Any]:
        """
        Processes a single CapnoBase benchmark recording:
        Applies zero-phase digital filtering at 300 Hz, evaluates signal quality,
        and saves a structured .npz file tagged with external benchmark isolation.
        """
        data = self.loader.load_case(case_id)
        std_id = data["case_id"]
        fs = data["fs_hz"]
        logger.info(f"Processing CapnoBase benchmark case {std_id} (fs={fs} Hz)...")

        # 1. Filter ECG (300 Hz)
        filtered_ecg, raw_ecg = filter_ecg(data["raw_ecg"], fs=fs, lowcut=0.5, highcut=40.0)
        ecg_sqi = compute_ecg_sqi(filtered_ecg, fs=fs)

        # 2. Filter PPG (300 Hz)
        filtered_ppg, raw_ppg = filter_ppg(data["raw_ppg"], fs=fs, lowcut=0.5, highcut=8.0)
        ppg_sqi = compute_ppg_sqi(filtered_ppg, fs=fs)

        # 3. Compile serializable metadata
        metadata = {
            "case_id": std_id,
            "fs_hz": float(fs),
            "duration_s": float(len(raw_ppg) / fs),
            "total_samples": len(raw_ppg),
            "ventilation_mode": data["ventilation_mode"],
            "demographics": data["demographics"],
            "ecg_sqi": ecg_sqi,
            "ppg_sqi": ppg_sqi,
            "expert_breath_count": len(data["expert_breath_samples"]),
            "expert_pulse_peak_count": len(data["expert_pulse_peak_samples"]),
            "expert_r_peak_count": len(data["expert_r_peak_samples"]),
            "has_artifacts": any(len(v) > 0 for v in data["artifact_indices"].values()),
            "dataset_origin": "CapnoBase_IEEE_TBME_Benchmark",
            "benchmark_constraint": "FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN"
        }

        def json_serializable_fallback(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return str(obj)

        # 4. Save structured NPZ archive
        out_npz_path = self.output_dir / f"{std_id}_processed.npz"
        np.savez_compressed(
            out_npz_path,
            time_s=data["time_s"],
            raw_ppg=raw_ppg,
            filtered_ppg=filtered_ppg,
            raw_ecg=raw_ecg,
            filtered_ecg=filtered_ecg,
            raw_co2=data["raw_co2"],
            expert_breath_samples=np.array(data["expert_breath_samples"]),
            expert_pulse_peak_samples=np.array(data["expert_pulse_peak_samples"]),
            expert_r_peak_samples=np.array(data["expert_r_peak_samples"]),
            metadata_json=json.dumps(metadata, default=json_serializable_fallback)
        )
        logger.info(f"Saved processed CapnoBase benchmark output to {out_npz_path}")

        return {
            "case_id": std_id,
            "output_path": str(out_npz_path),
            "metadata": metadata
        }

    def process_all(self, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
        """Processes all or a subset of CapnoBase benchmark cases."""
        inventory_path = settings.PROCESSED_DATA_DIR / "capnobase_dataset_inventory.csv"
        if inventory_path.exists():
            df = pd.read_csv(inventory_path)
            case_ids = df["case_id"].tolist()
        else:
            case_ids = [f.stem.replace("_param", "") for f in (self.loader.data_dir).glob("*_param.tab")]

        if max_records:
            case_ids = case_ids[:max_records]

        results = []
        for cid in case_ids:
            try:
                res = self.process_case(cid)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed to process CapnoBase case {cid}: {e}")

        logger.info(f"Processed {len(results)} CapnoBase benchmark cases.")
        return results


if __name__ == "__main__":
    pipeline = CapnoBasePipeline()
    print("Processing all 42 CapnoBase benchmark cases into data/processed/capnobase/...")
    res = pipeline.process_all()
    print(f"Successfully processed all {len(res)} CapnoBase cases.")
    sample = res[0]["metadata"]
    print(f"Sample Case ({sample['case_id']}): Mode={sample['ventilation_mode']}, Fs={sample['fs_hz']}Hz, Breaths={sample['expert_breath_count']}, ECG SQI={sample['ecg_sqi']['composite_sqi']:.2f}, PPG SQI={sample['ppg_sqi']['composite_sqi']:.2f}")
