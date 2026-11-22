"""
CapnoBase Benchmark Dataset Loader.
Dedicated loader for the CapnoBase IEEE TBME Respiratory Rate Benchmark records.
Preserves native 300 Hz signals (ECG, PPG, Capnography/CO2) and expert annotations.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings
from src.acquisition.capnobase_inspector import (
    parse_space_separated_samples,
    parse_space_separated_floats
)


class CapnoBaseLoader:
    """Dedicated loader for CapnoBase benchmark cases."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or (
            settings.RAW_DATA_DIR / "capnobase" / "extracted" / "data" / "csv"
        )
        if not self.data_dir.exists():
            raise FileNotFoundError(f"CapnoBase raw directory not found: {self.data_dir}")

    def normalize_case_id(self, case_id: str) -> str:
        """Ensures standard 'XXXX_8min' format (e.g. '0009_8min' or 9 -> '0009_8min')."""
        clean = str(case_id).strip().replace(".mat", "").replace(".tab", "")
        if "_" not in clean:
            num = int(clean)
            return f"{num:04d}_8min"
        return clean

    def load_case(self, case_id: str) -> Dict[str, Any]:
        """
        Loads signals, annotations, reference trends, and metadata for a single CapnoBase case.
        """
        std_id = self.normalize_case_id(case_id)

        param_path = self.data_dir / f"{std_id}_param.tab"
        sig_path = self.data_dir / f"{std_id}_signal.tab"
        labels_path = self.data_dir / f"{std_id}_labels.tab"
        meta_path = self.data_dir / f"{std_id}_meta.tab"
        ref_path = self.data_dir / f"{std_id}_reference.tab"

        if not sig_path.exists():
            raise FileNotFoundError(f"Signals file not found: {sig_path}")

        # 1. Read Param (Sampling rates)
        df_param = pd.read_csv(param_path, sep="\t")
        ppg_fs = float(df_param["samplingrate_pleth"].iloc[0])
        ecg_fs = float(df_param["samplingrate_ecg"].iloc[0])
        co2_fs = float(df_param["samplingrate_co2"].iloc[0])
        vent_mode = str(df_param["case_ventilation"].iloc[0]).strip('"') if "case_ventilation" in df_param else "unknown"

        # 2. Read Signals (300 Hz)
        df_sig = pd.read_csv(sig_path, sep="\t")
        n_samples = len(df_sig)
        time_s = np.arange(n_samples, dtype=np.float64) / ppg_fs

        raw_ppg = df_sig["pleth_y"].values.astype(np.float64) if "pleth_y" in df_sig else np.array([])
        raw_ecg = df_sig["ecg_y"].values.astype(np.float64) if "ecg_y" in df_sig else np.array([])
        raw_co2 = df_sig["co2_y"].values.astype(np.float64) if "co2_y" in df_sig else np.array([])

        # 3. Read Labels (Expert annotations)
        df_labels = pd.read_csv(labels_path, sep="\t")
        breath_samples = parse_space_separated_samples(df_labels["co2_startinsp_x"].iloc[0]) if "co2_startinsp_x" in df_labels else []
        if not breath_samples and "co2_startexp_x" in df_labels:
            breath_samples = parse_space_separated_samples(df_labels["co2_startexp_x"].iloc[0])

        pulse_peak_samples = parse_space_separated_samples(df_labels["pleth_peak_x"].iloc[0]) if "pleth_peak_x" in df_labels else []
        r_peak_samples = parse_space_separated_samples(df_labels["ecg_peak_x"].iloc[0]) if "ecg_peak_x" in df_labels else []
        co2_artifacts = parse_space_separated_samples(df_labels["co2_artif_x"].iloc[0]) if "co2_artif_x" in df_labels else []
        ppg_artifacts = parse_space_separated_samples(df_labels["pleth_artif_x"].iloc[0]) if "pleth_artif_x" in df_labels else []
        ecg_artifacts = parse_space_separated_samples(df_labels["ecg_artif_x"].iloc[0]) if "ecg_artif_x" in df_labels else []

        # 4. Read Meta
        demographics = {}
        if meta_path.exists():
            df_meta = pd.read_csv(meta_path, sep="\t")
            for col in df_meta.columns:
                demographics[col] = df_meta[col].iloc[0]

        # 5. Read Reference Trends
        ref_trends = {}
        if ref_path.exists():
            df_ref = pd.read_csv(ref_path, sep="\t")
            for col in df_ref.columns:
                if col.endswith("_y"):
                    ref_trends[col] = parse_space_separated_floats(df_ref[col].iloc[0])

        data_packet = {
            "case_id": std_id,
            "fs_hz": ppg_fs,
            "time_s": time_s,
            "raw_ppg": raw_ppg,
            "raw_ecg": raw_ecg,
            "raw_co2": raw_co2,
            "expert_breath_samples": breath_samples,
            "expert_pulse_peak_samples": pulse_peak_samples,
            "expert_r_peak_samples": r_peak_samples,
            "artifact_indices": {
                "co2": co2_artifacts,
                "ppg": ppg_artifacts,
                "ecg": ecg_artifacts
            },
            "ventilation_mode": vent_mode,
            "demographics": demographics,
            "reference_trends": ref_trends,
            "dataset_origin": "CapnoBase_IEEE_TBME_Benchmark",
            "benchmark_constraint": "FROZEN_EXTERNAL_BENCHMARK_DO_NOT_TRAIN"
        }
        return data_packet
