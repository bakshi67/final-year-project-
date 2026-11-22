"""
BIDMC Preprocessing and Feature Conditioning Pipeline.
Coordinates loading, zero-phase filtering, quality indexing, and serialization
of multimodal physiological recordings while preserving raw waveforms and 1 Hz numerics.
Outputs saved to: data/processed/bidmc/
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
from src.acquisition.bidmc_loader import BIDMCLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi, compute_spo2_quality


class BIDMCPipeline:
    """End-to-end preprocessing pipeline for BIDMC records."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None
    ):
        self.loader = BIDMCLoader(data_dir=raw_dir)
        self.output_dir = output_dir or (settings.PROCESSED_DATA_DIR / "bidmc")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_recording(self, rec_id: str) -> Dict[str, Any]:
        """
        Processes a single recording: loads raw signals, filters waveforms,
        computes SQIs, and writes structured .npz output.
        """
        # 1. Load authentic data
        data = self.loader.load_recording(rec_id)
        std_id = data["recording_id"]
        logger.info(f"Processing recording {std_id}...")

        # 2. Filter ECG (125 Hz)
        filtered_ecg, raw_ecg = filter_ecg(data["raw_ecg"], fs=data["waveform_fs"])
        ecg_sqi = compute_ecg_sqi(filtered_ecg, fs=data["waveform_fs"])

        # 3. Filter PPG (125 Hz)
        filtered_ppg, raw_ppg = filter_ppg(data["raw_ppg"], fs=data["waveform_fs"])
        ppg_sqi = compute_ppg_sqi(filtered_ppg, fs=data["waveform_fs"])

        # 4. SpO2 numerical quality (1 Hz)
        spo2_quality = compute_spo2_quality(data["raw_spo2"], fs=data["numerics_fs"])

        # 5. Compile serializable metadata
        metadata = {
            "recording_id": std_id,
            "waveform_fs": float(data["waveform_fs"]),
            "numerics_fs": float(data["numerics_fs"]),
            "waveform_duration_s": float(len(raw_ecg) / data["waveform_fs"]),
            "numerics_duration_s": float(len(data["raw_spo2"]) / data["numerics_fs"]),
            "ecg_lead_name": data["ecg_lead_name"],
            "ppg_channel_name": data["ppg_channel_name"],
            "ecg_sqi": ecg_sqi,
            "ppg_sqi": ppg_sqi,
            "spo2_quality": spo2_quality,
            "breath_ann1_count": len(data["breath_ann1_samples"]),
            "breath_ann2_count": len(data["breath_ann2_samples"]),
            "breath_annotations_count": len(data["breath_annotation_samples"]),
            "comments": data["comments"]
        }

        # 6. Save structured NPZ archive
        out_npz_path = self.output_dir / f"{std_id}_processed.npz"
        np.savez_compressed(
            out_npz_path,
            time_waveforms_s=data["time_waveforms_s"],
            raw_ecg=raw_ecg,
            filtered_ecg=filtered_ecg,
            raw_ppg=raw_ppg,
            filtered_ppg=filtered_ppg,
            raw_resp=data["raw_resp"] if data["raw_resp"] is not None else np.array([]),
            time_numerics_s=data["time_numerics_s"],
            raw_spo2=data["raw_spo2"],
            raw_hr=data["raw_hr"] if data["raw_hr"] is not None else np.array([]),
            raw_pulse=data["raw_pulse"] if data["raw_pulse"] is not None else np.array([]),
            breath_ann1_samples=np.array(data["breath_ann1_samples"]),
            breath_ann2_samples=np.array(data["breath_ann2_samples"]),
            breath_annotations=np.array(data["breath_annotation_samples"]),
            metadata_json=json.dumps(metadata)
        )
        logger.info(f"Saved processed output to {out_npz_path}")

        return {
            "recording_id": std_id,
            "output_path": str(out_npz_path),
            "metadata": metadata
        }

    def process_all(self, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
        """Processes all or a subset of BIDMC recordings."""
        inventory_path = settings.PROCESSED_DATA_DIR / "bidmc_dataset_inventory.csv"
        if inventory_path.exists():
            df = pd.read_csv(inventory_path)
            rec_ids = df["recording_id"].tolist()
        else:
            rec_ids = [f"bidmc{i:02d}" for i in range(1, 54)]

        if max_records:
            rec_ids = rec_ids[:max_records]

        results = []
        for rec_id in rec_ids:
            try:
                res = self.process_recording(rec_id)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed to process {rec_id}: {e}")

        logger.info(f"Processed {len(results)} recordings successfully.")
        return results


if __name__ == "__main__":
    pipeline = BIDMCPipeline()
    print("Running initial processing pipeline on sample recordings (bidmc01 to bidmc05)...")
    res = pipeline.process_all(max_records=5)
    print(f"Successfully processed {len(res)} recordings.")
    for r in res:
        meta = r["metadata"]
        print(f"  {r['recording_id']}: ECG SQI={meta['ecg_sqi']['composite_sqi']:.2f} ({meta['ecg_sqi']['quality_tier']}), PPG SQI={meta['ppg_sqi']['composite_sqi']:.2f} ({meta['ppg_sqi']['quality_tier']}), SpO2 Tier={meta['spo2_quality']['quality_tier']}")
