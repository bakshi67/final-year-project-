"""
CapnoBase Dataset Inspector and Inventory Generator.
Inspects all 42 benchmark recordings from the CapnoBase IEEE TBME benchmark repository.
Extracts signals, actual sampling rates (300 Hz), channels (ECG, PPG, Capnography/CO2),
expert annotations (breaths, pulses, R-peaks, artifacts), demographics, and ventilation mode.
Outputs: data/processed/capnobase_dataset_inventory.csv
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings


def parse_space_separated_samples(val: Any) -> List[int]:
    """Parses tab-separated quoted string of sample indices into list of integers."""
    if pd.isna(val) or val is None:
        return []
    s = str(val).strip().strip('"').strip("'")
    if not s:
        return []
    parts = s.split()
    try:
        return [int(round(float(p))) for p in parts if p.strip()]
    except Exception:
        return []


def parse_space_separated_floats(val: Any) -> List[float]:
    """Parses tab-separated quoted string of floats, filtering infinities and NaNs."""
    if pd.isna(val) or val is None:
        return []
    s = str(val).strip().strip('"').strip("'")
    if not s:
        return []
    parts = s.split()
    res = []
    for p in parts:
        try:
            v = float(p.strip())
            if np.isfinite(v):
                res.append(v)
        except Exception:
            pass
    return res


def inspect_capnobase_dataset(
    data_dir: Path = settings.RAW_DATA_DIR / "capnobase" / "extracted" / "data" / "csv",
    output_csv: Path = settings.PROCESSED_DATA_DIR / "capnobase_dataset_inventory.csv"
) -> pd.DataFrame:
    """
    Inspects all 42 CapnoBase recordings and saves a comprehensive inventory.
    """
    logger.info(f"Inspecting CapnoBase benchmark records in {data_dir}...")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"CapnoBase CSV directory not found: {data_dir}")

    # Discover case IDs
    param_files = sorted(list(data_dir.glob("*_param.tab")))
    case_ids = [f.name.replace("_param.tab", "") for f in param_files]
    logger.info(f"Found {len(case_ids)} CapnoBase cases.")

    inventory_rows = []

    for case_id in case_ids:
        row = {
            "case_id": case_id,
            "has_signals": False,
            "ppg_fs_hz": np.nan,
            "ecg_fs_hz": np.nan,
            "co2_fs_hz": np.nan,
            "duration_sec": np.nan,
            "total_samples": 0,
            "has_ppg": False,
            "ppg_nan_count": 0,
            "has_ecg": False,
            "ecg_nan_count": 0,
            "has_co2": False,
            "co2_nan_count": 0,
            "expert_breath_count": 0,
            "expert_pulse_peaks_count": 0,
            "expert_ecg_r_peaks_count": 0,
            "has_co2_artifacts": False,
            "has_ppg_artifacts": False,
            "has_ecg_artifacts": False,
            "subject_age": "",
            "subject_gender": "",
            "subject_weight_kg": "",
            "ventilation_mode": "",
            "reference_rr_mean": np.nan,
            "reference_hr_pleth_mean": np.nan,
            "reference_hr_ecg_mean": np.nan,
            "dataset_role": "FROZEN_EXTERNAL_BENCHMARK_ONLY"
        }

        # 1. Read Param tab
        param_path = data_dir / f"{case_id}_param.tab"
        if param_path.exists():
            try:
                df_param = pd.read_csv(param_path, sep="\t")
                row["ppg_fs_hz"] = float(df_param["samplingrate_pleth"].iloc[0])
                row["co2_fs_hz"] = float(df_param["samplingrate_co2"].iloc[0])
                row["ecg_fs_hz"] = float(df_param["samplingrate_ecg"].iloc[0])
                if "case_ventilation" in df_param.columns:
                    row["ventilation_mode"] = str(df_param["case_ventilation"].iloc[0]).strip('"')
            except Exception as e:
                logger.error(f"Error reading param for {case_id}: {e}")

        # 2. Read Meta tab
        meta_path = data_dir / f"{case_id}_meta.tab"
        if meta_path.exists():
            try:
                df_meta = pd.read_csv(meta_path, sep="\t")
                if "subject_age" in df_meta.columns:
                    row["subject_age"] = str(df_meta["subject_age"].iloc[0])
                if "subject_gender" in df_meta.columns:
                    row["subject_gender"] = str(df_meta["subject_gender"].iloc[0])
                if "subject_weight" in df_meta.columns:
                    row["subject_weight_kg"] = str(df_meta["subject_weight"].iloc[0])
                if "treatment_ventilation" in df_meta.columns and not row["ventilation_mode"]:
                    row["ventilation_mode"] = str(df_meta["treatment_ventilation"].iloc[0]).strip('"')
            except Exception as e:
                logger.error(f"Error reading meta for {case_id}: {e}")

        # 3. Read Signals tab
        sig_path = data_dir / f"{case_id}_signal.tab"
        if sig_path.exists():
            try:
                df_sig = pd.read_csv(sig_path, sep="\t")
                row["has_signals"] = True
                row["total_samples"] = len(df_sig)
                fs = row["ppg_fs_hz"] if not np.isnan(row["ppg_fs_hz"]) else 300.0
                row["duration_sec"] = len(df_sig) / fs

                if "pleth_y" in df_sig.columns:
                    row["has_ppg"] = True
                    row["ppg_nan_count"] = int(df_sig["pleth_y"].isna().sum())

                if "ecg_y" in df_sig.columns:
                    row["has_ecg"] = True
                    row["ecg_nan_count"] = int(df_sig["ecg_y"].isna().sum())

                if "co2_y" in df_sig.columns:
                    row["has_co2"] = True
                    row["co2_nan_count"] = int(df_sig["co2_y"].isna().sum())

            except Exception as e:
                logger.error(f"Error reading signals for {case_id}: {e}")

        # 4. Read Labels tab (Expert reference annotations)
        labels_path = data_dir / f"{case_id}_labels.tab"
        if labels_path.exists():
            try:
                df_labels = pd.read_csv(labels_path, sep="\t")
                if "co2_startinsp_x" in df_labels.columns:
                    breaths = parse_space_separated_samples(df_labels["co2_startinsp_x"].iloc[0])
                    row["expert_breath_count"] = len(breaths)
                elif "co2_startexp_x" in df_labels.columns:
                    breaths = parse_space_separated_samples(df_labels["co2_startexp_x"].iloc[0])
                    row["expert_breath_count"] = len(breaths)

                if "pleth_peak_x" in df_labels.columns:
                    pulses = parse_space_separated_samples(df_labels["pleth_peak_x"].iloc[0])
                    row["expert_pulse_peaks_count"] = len(pulses)

                if "ecg_peak_x" in df_labels.columns:
                    r_peaks = parse_space_separated_samples(df_labels["ecg_peak_x"].iloc[0])
                    row["expert_ecg_r_peaks_count"] = len(r_peaks)

                if "co2_artif_x" in df_labels.columns:
                    art = parse_space_separated_samples(df_labels["co2_artif_x"].iloc[0])
                    row["has_co2_artifacts"] = (len(art) > 0)

                if "pleth_artif_x" in df_labels.columns:
                    art = parse_space_separated_samples(df_labels["pleth_artif_x"].iloc[0])
                    row["has_ppg_artifacts"] = (len(art) > 0)

                if "ecg_artif_x" in df_labels.columns:
                    art = parse_space_separated_samples(df_labels["ecg_artif_x"].iloc[0])
                    row["has_ecg_artifacts"] = (len(art) > 0)

            except Exception as e:
                logger.error(f"Error reading labels for {case_id}: {e}")

        # 5. Read Reference trends tab
        ref_path = data_dir / f"{case_id}_reference.tab"
        if ref_path.exists():
            try:
                df_ref = pd.read_csv(ref_path, sep="\t")
                if "rr_co2_y" in df_ref.columns:
                    rr_vals = parse_space_separated_floats(df_ref["rr_co2_y"].iloc[0])
                    if rr_vals:
                        row["reference_rr_mean"] = float(np.mean(rr_vals))
                if "hr_pleth_y" in df_ref.columns:
                    hr_p = parse_space_separated_floats(df_ref["hr_pleth_y"].iloc[0])
                    if hr_p:
                        row["reference_hr_pleth_mean"] = float(np.mean(hr_p))
                if "hr_ecg_y" in df_ref.columns:
                    hr_e = parse_space_separated_floats(df_ref["hr_ecg_y"].iloc[0])
                    if hr_e:
                        row["reference_hr_ecg_mean"] = float(np.mean(hr_e))
            except Exception as e:
                logger.error(f"Error reading reference trends for {case_id}: {e}")

        inventory_rows.append(row)

    df_inventory = pd.DataFrame(inventory_rows)
    df_inventory.to_csv(output_csv, index=False)
    logger.info(f"Saved CapnoBase inventory to {output_csv} ({len(df_inventory)} records).")
    return df_inventory


if __name__ == "__main__":
    df = inspect_capnobase_dataset()
    print("CapnoBase Benchmark Inspection Summary:")
    print(f"Total benchmark cases inspected:     {len(df)}")
    print(f"Cases with complete signals:         {df['has_signals'].sum()} / {len(df)}")
    print(f"Discovered sampling rate (all sigs): {df['ppg_fs_hz'].unique()} Hz")
    print(f"Duration range (seconds):            [{df['duration_sec'].min():.1f}s, {df['duration_sec'].max():.1f}s]")
    print(f"PPG present:                         {df['has_ppg'].sum()} / {len(df)}")
    print(f"ECG present:                         {df['has_ecg'].sum()} / {len(df)}")
    print(f"Capnography (CO2) present:           {df['has_co2'].sum()} / {len(df)}")
    print(f"Ventilation mode breakdown:          {df['ventilation_mode'].value_counts().to_dict()}")
    print(f"Expert breath annotations present:   {(df['expert_breath_count'] > 0).sum()} / {len(df)}")
    print(f"Expert PPG pulse annotations present:{(df['expert_pulse_peaks_count'] > 0).sum()} / {len(df)}")
    print(f"Expert ECG R-peak annotations:       {(df['expert_ecg_r_peaks_count'] > 0).sum()} / {len(df)}")
    print(f"Mean Reference RR (breaths/min):     {df['reference_rr_mean'].dropna().mean():.1f} bpm")
    print(f"Inventory saved to:                  {settings.PROCESSED_DATA_DIR / 'capnobase_dataset_inventory.csv'}")
