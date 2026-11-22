"""
Signal Visualization and Benchmark Plot Generator.
Generates publication-quality plots:
1. ECG waveform (raw vs filtered, QRS morphology)
2. PPG waveform (raw vs filtered, systolic/dicrotic peaks)
3. SpO2 numerical time series (1 Hz, thresholds and quality intervals)
4. Combined, synchronized multimodal time-aligned view
Saves to: data/benchmarks/bidmc/
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure local Matplotlib cache directory before importing matplotlib
mpl_dir = PROJECT_ROOT / "logs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import numpy as np
import matplotlib
# Use Agg backend for headless generation
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.logging_config import logger
from config.settings import settings
from src.acquisition.bidmc_loader import BIDMCLoader
from src.signal_processing.filtering import filter_ecg, filter_ppg
from src.signal_processing.sqi import compute_ecg_sqi, compute_ppg_sqi, compute_spo2_quality


def generate_benchmark_plots(
    rec_id: str = "bidmc01",
    output_dir: Optional[Path] = None,
    window_sec: float = 10.0
) -> Dict[str, str]:
    """
    Generates and saves the 4 required visualization plots for a given recording.
    """
    out_dir = output_dir or (settings.BENCHMARK_DATA_DIR / "bidmc")
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = BIDMCLoader()
    data = loader.load_recording(rec_id)
    std_id = data["recording_id"]
    logger.info(f"Generating benchmark plots for {std_id}...")

    # Filter signals
    filtered_ecg, raw_ecg = filter_ecg(data["raw_ecg"], fs=data["waveform_fs"])
    filtered_ppg, raw_ppg = filter_ppg(data["raw_ppg"], fs=data["waveform_fs"])
    raw_spo2 = data["raw_spo2"]

    ecg_sqi = compute_ecg_sqi(filtered_ecg, fs=data["waveform_fs"])
    ppg_sqi = compute_ppg_sqi(filtered_ppg, fs=data["waveform_fs"])
    spo2_sqi = compute_spo2_quality(raw_spo2, fs=data["numerics_fs"])

    time_wf = data["time_waveforms_s"]
    time_num = data["time_numerics_s"]

    # Sample segment indices for high-resolution waveform inspection (e.g. first 10 seconds)
    wf_samples_win = int(window_sec * data["waveform_fs"])
    t_win_wf = time_wf[:wf_samples_win]

    saved_files = {}

    # -------------------------------------------------------------------------
    # 1. ECG Waveform Plot
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(t_win_wf, raw_ecg[:wf_samples_win], color="#4a5568", linewidth=1.0, label="Raw ECG")
    ax1.set_title(f"ECG Signal Inspection - Lead {data['ecg_lead_name']} ({std_id}) - Raw vs Filtered", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Amplitude [mV]", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.plot(t_win_wf, filtered_ecg[:wf_samples_win], color="#2b6cb0", linewidth=1.2, label=f"Filtered ECG (0.5-40Hz, SQI={ecg_sqi['composite_sqi']:.2f})")
    ax2.set_xlabel("Time [seconds]", fontsize=10)
    ax2.set_ylabel("Amplitude [mV]", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    ecg_plot_path = out_dir / f"{std_id}_ecg_waveform.png"
    fig.savefig(ecg_plot_path, dpi=300)
    plt.close(fig)
    saved_files["ecg_plot"] = str(ecg_plot_path)

    # -------------------------------------------------------------------------
    # 2. PPG Waveform Plot
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1.plot(t_win_wf, raw_ppg[:wf_samples_win], color="#718096", linewidth=1.0, label="Raw PPG (PLETH)")
    ax1.set_title(f"PPG Waveform Inspection - {std_id} - Raw vs Filtered", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Amplitude [NU]", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.plot(t_win_wf, filtered_ppg[:wf_samples_win], color="#c53030", linewidth=1.2, label=f"Filtered PPG (0.5-8.0Hz, SQI={ppg_sqi['composite_sqi']:.2f})")
    ax2.set_xlabel("Time [seconds]", fontsize=10)
    ax2.set_ylabel("Amplitude [NU]", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    ppg_plot_path = out_dir / f"{std_id}_ppg_waveform.png"
    fig.savefig(ppg_plot_path, dpi=300)
    plt.close(fig)
    saved_files["ppg_plot"] = str(ppg_plot_path)

    # -------------------------------------------------------------------------
    # 3. SpO2 Numerical Time Series Plot (1 Hz)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.step(time_num, raw_spo2, where="post", color="#2c7a7b", linewidth=1.5, label=f"SpO2 (1 Hz Numeric, Tier: {spo2_sqi['quality_tier']})")
    ax.axhline(95.0, color="#38a169", linestyle="--", alpha=0.7, label="Normal Threshold (>= 95%)")
    ax.axhline(90.0, color="#e53e3e", linestyle="--", alpha=0.7, label="Hypoxemia Threshold (< 90%)")
    ax.set_ylim(min(70.0, np.nanmin(raw_spo2) - 5 if not np.isnan(np.nanmin(raw_spo2)) else 70), 105.0)
    ax.set_title(f"SpO2 Physiological Numerical Time Series (1 Hz) - {std_id}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time [seconds]", fontsize=10)
    ax.set_ylabel("SpO2 [%]", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")

    plt.tight_layout()
    spo2_plot_path = out_dir / f"{std_id}_spo2_timeseries.png"
    fig.savefig(spo2_plot_path, dpi=300)
    plt.close(fig)
    saved_files["spo2_plot"] = str(spo2_plot_path)

    # -------------------------------------------------------------------------
    # 4. Combined Synchronized Multimodal Time-Aligned View
    # -------------------------------------------------------------------------
    # Plot a focused 60-second window to clearly observe beat-to-beat ECG, PPG, and SpO2 step
    display_sec = 60.0
    wf_limit = int(display_sec * data["waveform_fs"])
    num_limit = int(display_sec * data["numerics_fs"])

    fig, (ax_ecg, ax_ppg, ax_spo2) = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.5, 1.0]})

    ax_ecg.plot(time_wf[:wf_limit], filtered_ecg[:wf_limit], color="#2b6cb0", linewidth=1.1, label=f"ECG Lead {data['ecg_lead_name']} (125 Hz)")
    ax_ecg.set_ylabel("ECG [mV]", fontsize=10)
    ax_ecg.set_title(f"Synchronized Multimodal Physiological Signal Alignment - {std_id} (Duration: 60s window)", fontsize=13, fontweight="bold")
    ax_ecg.grid(True, linestyle="--", alpha=0.5)
    ax_ecg.legend(loc="upper right")

    ax_ppg.plot(time_wf[:wf_limit], filtered_ppg[:wf_limit], color="#c53030", linewidth=1.1, label="PPG PLETH (125 Hz)")
    ax_ppg.set_ylabel("PPG [NU]", fontsize=10)
    ax_ppg.grid(True, linestyle="--", alpha=0.5)
    ax_ppg.legend(loc="upper right")

    ax_spo2.step(time_num[:num_limit], raw_spo2[:num_limit], where="post", color="#2c7a7b", linewidth=1.8, label="SpO2 (1 Hz)")
    ax_spo2.axhline(95.0, color="#38a169", linestyle=":", alpha=0.6)
    ax_spo2.axhline(90.0, color="#e53e3e", linestyle=":", alpha=0.6)
    ax_spo2.set_ylabel("SpO2 [%]", fontsize=10)
    ax_spo2.set_xlabel("Synchronized Time [seconds]", fontsize=11, fontweight="bold")
    ax_spo2.set_ylim(80.0, 102.0)
    ax_spo2.grid(True, linestyle="--", alpha=0.5)
    ax_spo2.legend(loc="lower left")

    plt.tight_layout()
    aligned_plot_path = out_dir / f"{std_id}_multimodal_aligned_view.png"
    fig.savefig(aligned_plot_path, dpi=300)
    plt.close(fig)
    saved_files["aligned_plot"] = str(aligned_plot_path)

    logger.info(f"All 4 benchmark plots successfully saved to {out_dir}")
    return saved_files


if __name__ == "__main__":
    plots = generate_benchmark_plots("bidmc01")
    print("Generated Plots for bidmc01:")
    for k, v in plots.items():
        print(f"  {k}: {v}")
