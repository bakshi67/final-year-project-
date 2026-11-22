"""
BIDMC Dataset Loader.
Loads raw 125 Hz waveform signals (ECG Lead II/primary, PPG) and
1 Hz physiological numerics (SpO2, HR, Pulse) with complete metadata.
Preserves raw signal arrays intact without distortion.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings


class BIDMCLoader:
    """Loader for PhysioNet BIDMC PPG and Respiration Dataset recordings."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or (settings.RAW_DATA_DIR / "bidmc" / "bidmc-ppg-and-respiration-dataset-1.0.0")
        if not self.data_dir.exists():
            raise FileNotFoundError(f"BIDMC raw data directory not found: {self.data_dir}")

    def normalize_rec_id(self, rec_id: str) -> str:
        """Converts integer or string ID (e.g. 1, '1', 'bidmc01') to standard 'bidmcXX' format."""
        clean = str(rec_id).strip().lower().replace("bidmc", "").replace("_", "")
        num = int(clean)
        return f"bidmc{num:02d}"

    def load_recording(self, rec_id: str) -> Dict[str, Any]:
        """
        Loads both waveform (125 Hz) and numeric (1 Hz) data for a given recording ID.
        Returns a dictionary containing raw waveforms, numerics, and metadata.
        """
        std_id = self.normalize_rec_id(rec_id)
        wf_path = self.data_dir / std_id
        num_path = self.data_dir / f"{std_id}n"

        if not (self.data_dir / f"{std_id}.hea").exists():
            raise FileNotFoundError(f"Waveform header not found: {std_id}.hea")
        if not (self.data_dir / f"{std_id}n.hea").exists():
            raise FileNotFoundError(f"Numerics header not found: {std_id}n.hea")

        # 1. Read Waveforms (125 Hz)
        wf_record = wfdb.rdrecord(str(wf_path))
        sig_names = [s.strip().rstrip(",") for s in wf_record.sig_name]
        wf_fs = float(wf_record.fs)
        n_samples = wf_record.sig_len
        time_waveforms = np.arange(n_samples, dtype=np.float64) / wf_fs

        # Select PPG channel (PLETH)
        if "PLETH" in sig_names:
            ppg_idx = sig_names.index("PLETH")
            raw_ppg = wf_record.p_signal[:, ppg_idx].copy()
            ppg_channel_name = "PLETH"
        else:
            raise KeyError(f"PPG (PLETH) channel not found in {std_id}. Found: {sig_names}")

        # Select primary ECG channel (prefer II, else V, else first available ECG lead)
        ecg_lead_name = None
        ecg_idx = None
        for preferred in ["II", "V", "AVR", "I", "III"]:
            if preferred in sig_names:
                ecg_lead_name = preferred
                ecg_idx = sig_names.index(preferred)
                break

        if ecg_idx is not None:
            raw_ecg = wf_record.p_signal[:, ecg_idx].copy()
        else:
            raise KeyError(f"No recognizable ECG lead found in {std_id}. Found: {sig_names}")

        # Extract optional Respiration waveform if present
        resp_idx = sig_names.index("RESP") if "RESP" in sig_names else None
        raw_resp = wf_record.p_signal[:, resp_idx].copy() if resp_idx is not None else None

        # 2. Read Numerics (1 Hz)
        num_record = wfdb.rdrecord(str(num_path))
        num_sig_names = [s.strip().rstrip(",") for s in num_record.sig_name]
        num_fs = float(num_record.fs)
        n_num_samples = num_record.sig_len
        time_numerics = np.arange(n_num_samples, dtype=np.float64) / num_fs

        spo2_indices = [i for i, s in enumerate(num_sig_names) if "SPO2" in s.upper()]
        if spo2_indices:
            spo2_idx = spo2_indices[0]
            raw_spo2 = num_record.p_signal[:, spo2_idx].copy()
        else:
            raise KeyError(f"SpO2 not found in numerics for {std_id}n. Found: {num_sig_names}")

        hr_indices = [i for i, s in enumerate(num_sig_names) if "HR" in s.upper()]
        raw_hr = num_record.p_signal[:, hr_indices[0]].copy() if hr_indices else None

        pulse_indices = [i for i, s in enumerate(num_sig_names) if "PULSE" in s.upper()]
        raw_pulse = num_record.p_signal[:, pulse_indices[0]].copy() if pulse_indices else None

        # 3. Read Breath Annotations (isolated per annotator from CSV)
        breath_ann1 = []
        breath_ann2 = []
        csv_breath = self.data_dir / "bidmc_csv" / f"bidmc_{int(std_id[-2:]):02d}_Breaths.csv"
        if csv_breath.exists():
            try:
                bdf = pd.read_csv(csv_breath)
                bdf.columns = [c.strip().lower() for c in bdf.columns]
                c1 = [c for c in bdf.columns if "ann1" in c]
                c2 = [c for c in bdf.columns if "ann2" in c]
                if c1:
                    breath_ann1 = bdf[c1[0]].dropna().astype(int).tolist()
                if c2:
                    breath_ann2 = bdf[c2[0]].dropna().astype(int).tolist()
            except Exception as e:
                logger.warning(f"Failed to read breath CSV for {std_id}: {e}")

        # If CSV was unavailable, fallback to WFDB .breath file
        if not breath_ann1 and not breath_ann2:
            breath_file = self.data_dir / f"{std_id}.breath"
            if breath_file.exists():
                try:
                    ann = wfdb.rdann(str(wf_path), "breath")
                    breath_ann1 = ann.sample.tolist()
                except Exception:
                    pass

        data_packet = {
            "recording_id": std_id,
            # Waveform signals (125 Hz)
            "waveform_fs": wf_fs,
            "time_waveforms_s": time_waveforms,
            "raw_ecg": raw_ecg,
            "ecg_lead_name": ecg_lead_name,
            "raw_ppg": raw_ppg,
            "ppg_channel_name": ppg_channel_name,
            "raw_resp": raw_resp,
            # Numerics time series (1 Hz)
            "numerics_fs": num_fs,
            "time_numerics_s": time_numerics,
            "raw_spo2": raw_spo2,
            "raw_hr": raw_hr,
            "raw_pulse": raw_pulse,
            # Metadata & Annotations (Annotator 1 & Annotator 2 distinct)
            "breath_ann1_samples": breath_ann1,
            "breath_ann2_samples": breath_ann2,
            "breath_annotation_samples": breath_ann1,  # Primary reference
            "comments": wf_record.comments
        }
        return data_packet
