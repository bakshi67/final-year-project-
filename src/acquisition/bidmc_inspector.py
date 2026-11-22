"""
BIDMC Dataset Inspection and Inventory Generator.
Inspects all 53 BIDMC recordings, reads WFDB and CSV representations,
documents ECG, PPG, SpO2 (1 Hz numeric) channels, sampling frequencies,
missing values, and manual breath annotations.
Outputs: data/processed/bidmc_dataset_inventory.csv
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings


def inspect_bidmc_dataset(
    raw_dir: Path = settings.RAW_DATA_DIR / "bidmc" / "bidmc-ppg-and-respiration-dataset-1.0.0",
    output_csv: Path = settings.PROCESSED_DATA_DIR / "bidmc_dataset_inventory.csv"
) -> pd.DataFrame:
    """
    Scans all recordings in the BIDMC dataset and produces a structured inventory.
    """
    logger.info(f"Inspecting BIDMC dataset in {raw_dir}...")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    records_file = raw_dir / "RECORDS"
    if records_file.exists():
        with open(records_file, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        # Extract base IDs (e.g. bidmc01, bidmc02 ... excluding the 'n' numerics suffix)
        base_record_ids = sorted(list(set(
            line[:-1] if line.endswith("n") else line for line in lines
        )))
    else:
        # Fallback to scanning hea files
        hea_files = list(raw_dir.glob("bidmc[0-9][0-9].hea"))
        base_record_ids = sorted([f.stem for f in hea_files])

    logger.info(f"Found {len(base_record_ids)} base recordings to inspect.")
    inventory_rows = []

    for rec_id in base_record_ids:
        row = {
            "recording_id": rec_id,
            "has_waveform_record": False,
            "waveform_channels": "",
            "ecg_channels_found": "",
            "ecg_fs_hz": np.nan,
            "ppg_channel_found": "",
            "ppg_fs_hz": np.nan,
            "waveform_duration_sec": np.nan,
            "waveform_samples_count": 0,
            "waveform_nan_count": 0,
            "has_numerics_record": False,
            "numerics_channels": "",
            "spo2_available": False,
            "spo2_fs_hz": np.nan,
            "spo2_duration_sec": np.nan,
            "spo2_samples_count": 0,
            "spo2_nan_count": 0,
            "spo2_min": np.nan,
            "spo2_max": np.nan,
            "spo2_median": np.nan,
            "other_numerics": "",
            "has_breath_annotations": False,
            "breath_annotations_count": 0,
            "metadata_age": "",
            "metadata_sex": "",
            "metadata_location": ""
        }

        # 1. Inspect Waveform WFDB Record (e.g. bidmc01)
        wf_path = raw_dir / rec_id
        if (raw_dir / f"{rec_id}.hea").exists():
            try:
                # Read header only first
                header = wfdb.rdheader(str(wf_path))
                row["has_waveform_record"] = True
                # Clean signal names (WFDB header comments sometimes retain trailing commas)
                clean_sig_names = [s.strip().rstrip(",") for s in header.sig_name]
                row["waveform_channels"] = ";".join(clean_sig_names)
                row["waveform_samples_count"] = header.sig_len
                row["waveform_duration_sec"] = header.sig_len / header.fs

                # Identify ECG and PPG channels
                ecg_leads = [sig for sig in clean_sig_names if sig.upper() in ["II", "V", "AVR", "AVL", "AVF", "I", "III", "EKG", "ECG", "MLII"]]
                row["ecg_channels_found"] = ";".join(ecg_leads)
                if ecg_leads:
                    row["ecg_fs_hz"] = float(header.fs)

                ppg_sig = [sig for sig in clean_sig_names if "PLETH" in sig.upper() or "PPG" in sig.upper()]
                if ppg_sig:
                    row["ppg_channel_found"] = ppg_sig[0]
                    row["ppg_fs_hz"] = float(header.fs)

                # Extract comments/demographics
                for comment in header.comments:
                    if "<age>:" in comment:
                        parts = comment.split("<")
                        for p in parts:
                            if p.startswith("age>:"):
                                row["metadata_age"] = p.replace("age>:", "").strip()
                            elif p.startswith("sex>:"):
                                row["metadata_sex"] = p.replace("sex>:", "").strip()
                            elif p.startswith("location>:"):
                                row["metadata_location"] = p.replace("location>:", "").strip()

                # Read signals for NaN / quality check
                rec_sig = wfdb.rdrecord(str(wf_path))
                nan_count = int(np.isnan(rec_sig.p_signal).sum())
                row["waveform_nan_count"] = nan_count

            except Exception as e:
                logger.error(f"Error reading waveform record {rec_id}: {e}")

        # 2. Inspect Numerics WFDB Record (e.g. bidmc01n)
        num_id = f"{rec_id}n"
        num_path = raw_dir / num_id
        if (raw_dir / f"{num_id}.hea").exists():
            try:
                num_header = wfdb.rdheader(str(num_path))
                clean_num_names = [s.strip().rstrip(",") for s in num_header.sig_name]
                row["has_numerics_record"] = True
                row["numerics_channels"] = ";".join(clean_num_names)
                row["spo2_samples_count"] = num_header.sig_len
                row["spo2_duration_sec"] = num_header.sig_len / num_header.fs

                # Check SpO2 channel
                spo2_indices = [i for i, sig in enumerate(clean_num_names) if "SPO2" in sig.upper()]
                other_num = [sig for sig in clean_num_names if "SPO2" not in sig.upper()]
                row["other_numerics"] = ";".join(other_num)

                if spo2_indices:
                    row["spo2_available"] = True
                    row["spo2_fs_hz"] = float(num_header.fs)

                    # Read numeric values
                    num_rec = wfdb.rdrecord(str(num_path))
                    spo2_vals = num_rec.p_signal[:, spo2_indices[0]]
                    row["spo2_nan_count"] = int(np.isnan(spo2_vals).sum())
                    valid_spo2 = spo2_vals[~np.isnan(spo2_vals)]
                    if len(valid_spo2) > 0:
                        row["spo2_min"] = float(np.min(valid_spo2))
                        row["spo2_max"] = float(np.max(valid_spo2))
                        row["spo2_median"] = float(np.median(valid_spo2))

            except Exception as e:
                logger.error(f"Error reading numerics record {num_id}: {e}")

        # 3. Check Manual Breath Annotations (e.g. bidmc01.breath)
        breath_file = raw_dir / f"{rec_id}.breath"
        if breath_file.exists():
            try:
                ann = wfdb.rdann(str(raw_dir / rec_id), "breath")
                row["has_breath_annotations"] = True
                row["breath_annotations_count"] = len(ann.sample)
            except Exception as e:
                # Alternatively check CSV if rdann is not applicable for custom extension
                csv_breath = raw_dir / "bidmc_csv" / f"bidmc_{rec_id[5:]}_Breaths.csv"
                if csv_breath.exists():
                    b_df = pd.read_csv(csv_breath)
                    row["has_breath_annotations"] = True
                    row["breath_annotations_count"] = len(b_df)

        inventory_rows.append(row)

    df_inventory = pd.DataFrame(inventory_rows)
    df_inventory.to_csv(output_csv, index=False)
    logger.info(f"Inventory saved successfully to {output_csv} with {len(df_inventory)} records.")
    return df_inventory


if __name__ == "__main__":
    df = inspect_bidmc_dataset()
    print("Dataset Inspection Summary:")
    print(f"Total recordings inspected: {len(df)}")
    print(f"Recordings with Waveforms:  {df['has_waveform_record'].sum()} / {len(df)}")
    print(f"Waveform Fs:               {df['ecg_fs_hz'].dropna().unique()} Hz")
    print(f"Waveform Durations:        {df['waveform_duration_sec'].dropna().unique()} sec")
    print(f"ECG channels present:      {df['ecg_channels_found'].value_counts().to_dict()}")
    print(f"PPG channels present:      {df['ppg_channel_found'].value_counts().to_dict()}")
    print(f"Recordings with SpO2:       {df['spo2_available'].sum()} / {len(df)}")
    print(f"SpO2 Fs:                   {df['spo2_fs_hz'].dropna().unique()} Hz")
    print(f"SpO2 Median range:         [{df['spo2_median'].min():.1f}%, {df['spo2_median'].max():.1f}%]")
    print(f"Recordings with Breaths:   {df['has_breath_annotations'].sum()} / {len(df)}")
    print(f"Inventory CSV written to:  {settings.PROCESSED_DATA_DIR / 'bidmc_dataset_inventory.csv'}")
