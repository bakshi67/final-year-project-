"""
PyTorch Dataset and DataLoader implementation for CardioRespNet.
Provides windowed multimodal physiological data for patient-partitioned training:
- Loads BIDMC recordings strictly according to the approved patient split
- Normalizes waveform inputs (ECG, PPG) per window
- Excludes invalid RR targets using explicit loss masks
- Preserves prolonged-pause flags and uncertainty metadata
- Derives standardized respiratory phase profile targets (length 118)
- Applies safe data augmentation to training data only
- Guarantees zero patient leakage between Train and Validation
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings
from src.signal_processing.segmentation import segment_bidmc_recording


class BIDMCWindowDataset(Dataset):
    """
    Dataset of synchronized 30-second physiological windows for CardioRespNet.
    
    Model Inputs:
        - ecg: Tensor of shape (1, 3750) @ 125 Hz
        - ppg: Tensor of shape (1, 3750) @ 125 Hz
    Supervisory Targets:
        - target_rr: Continuous RR in bpm (1,)
        - rr_mask: 1.0 if target is valid, 0.0 otherwise (1,)
        - target_phase: Surrogate respiratory phase profile (118,)
        - phase_mask: 1.0 if phase target is valid, 0.0 otherwise (1,)
    Metadata:
        - pause_flag: 1.0 if prolonged pause detected, 0.0 otherwise (1,)
        - record_id, window_idx, start_time_s, end_time_s
    """

    def __init__(
        self,
        recordings: List[str],
        processed_dir: Path = settings.PROCESSED_DATA_DIR / "bidmc",
        window_duration_sec: float = 30.0,
        overlap_ratio: float = 0.50,
        is_train: bool = False,
        augment: bool = False
    ):
        self.recordings = recordings
        self.processed_dir = processed_dir
        self.window_duration_sec = window_duration_sec
        self.overlap_ratio = overlap_ratio
        self.is_train = is_train
        self.augment = augment and is_train

        self.windows: List[Dict[str, Any]] = []
        self._load_and_segment_all()

    def _load_and_segment_all(self):
        """Loads and segments all assigned recordings into memory."""
        for rec_id in self.recordings:
            npz_file = self.processed_dir / f"{rec_id}_processed.npz"
            if not npz_file.exists():
                raise FileNotFoundError(f"Missing processed file: {npz_file}")

            wins = segment_bidmc_recording(
                npz_path=npz_file,
                window_duration_sec=self.window_duration_sec,
                overlap_ratio=self.overlap_ratio
            )
            self.windows.extend(wins)

        logger.info(
            f"BIDMCWindowDataset ({'TRAIN' if self.is_train else 'VALIDATION'}): "
            f"Loaded {len(self.windows)} windows across {len(self.recordings)} recordings."
        )

    def __len__(self) -> int:
        return len(self.windows)

    def _normalize_waveform(self, sig: np.ndarray) -> np.ndarray:
        """Applies robust per-window z-score normalization."""
        std = np.std(sig)
        mean = np.mean(sig)
        if std > 1e-6:
            return (sig - mean) / std
        return sig - mean

    def _apply_augmentation(self, ecg: np.ndarray, ppg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Safe domain-specific augmentation for 1D biomedical signals:
        1. Subtle amplitude scaling (0.95 - 1.05x)
        2. Subtle additive Gaussian noise (std = 0.01)
        """
        # 1. Subtle amplitude jitter
        scale_ecg = np.random.uniform(0.95, 1.05)
        scale_ppg = np.random.uniform(0.95, 1.05)
        ecg = ecg * scale_ecg
        ppg = ppg * scale_ppg

        # 2. Subtle Gaussian noise
        noise_ecg = np.random.normal(0.0, 0.01, size=ecg.shape)
        noise_ppg = np.random.normal(0.0, 0.01, size=ppg.shape)
        ecg = ecg + noise_ecg
        ppg = ppg + noise_ppg

        return ecg, ppg

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.windows[idx]

        # 1. Inputs (ECG, PPG ONLY)
        ecg = self._normalize_waveform(item["ecg_input"].copy())
        ppg = self._normalize_waveform(item["ppg_input"].copy())

        if self.augment:
            ecg, ppg = self._apply_augmentation(ecg, ppg)

        ecg_tensor = torch.from_numpy(ecg).float().unsqueeze(0)  # [1, 3750]
        ppg_tensor = torch.from_numpy(ppg).float().unsqueeze(0)  # [1, 3750]

        # 2. Continuous RR Target (Annotator 1)
        raw_rr = item["target_rr_ann1"]
        is_rr_valid = item["target_is_valid_ann1"] and np.isfinite(raw_rr)

        rr_val = float(raw_rr) if is_rr_valid else 0.0
        rr_target = torch.tensor([rr_val], dtype=torch.float32)
        rr_mask = torch.tensor([1.0 if is_rr_valid else 0.0], dtype=torch.float32)

        # 3. Auxiliary Respiratory Phase Profile Target (Length 118)
        phase_raw = item.get("resp_phase_target_118", np.zeros(118, dtype=np.float32))
        is_phase_valid = len(phase_raw) == 118 and np.all(np.isfinite(phase_raw))

        phase_val = phase_raw if is_phase_valid else np.zeros(118, dtype=np.float32)
        phase_target = torch.from_numpy(phase_val).float()  # [118]
        phase_mask = torch.tensor([1.0 if is_phase_valid else 0.0], dtype=torch.float32)

        # 4. Flags and Metadata
        pause_flag = torch.tensor([1.0 if item.get("has_prolonged_pause", False) else 0.0], dtype=torch.float32)

        return {
            "ecg": ecg_tensor,
            "ppg": ppg_tensor,
            "rr_target": rr_target,
            "rr_mask": rr_mask,
            "phase_target": phase_target,
            "phase_mask": phase_mask,
            "pause_flag": pause_flag,
            "record_id": item["recording_id"],
            "window_index": item["window_index"],
            "start_time_s": item["start_time_s"],
            "end_time_s": item["end_time_s"]
        }


def get_bidmc_dataloaders(
    manifest_path: Path = settings.PROCESSED_DATA_DIR / "bidmc_split_manifest.json",
    batch_size: int = 16,
    augment_train: bool = True,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """
    Constructs reproducible DataLoaders for BIDMC Train and Validation partitions.
    Guarantees strict patient-level separation.
    """
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    train_recs = manifest["train"]["recordings"]
    val_recs = manifest["validation"]["recordings"]

    # Verify no recording overlap
    assert len(set(train_recs).intersection(set(val_recs))) == 0, "Recording leakage in split manifest!"

    # Verify no patient overlap
    train_pts = set(manifest["train"]["patient_ids"])
    val_pts = set(manifest["validation"]["patient_ids"])
    assert len(train_pts.intersection(val_pts)) == 0, "Patient leakage in split manifest!"

    # Deterministic PyTorch generator
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_dataset = BIDMCWindowDataset(
        recordings=train_recs,
        is_train=True,
        augment=augment_train
    )
    val_dataset = BIDMCWindowDataset(
        recordings=val_recs,
        is_train=False,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    stats = {
        "train_recordings": len(train_recs),
        "train_patients": len(train_pts),
        "train_windows": len(train_dataset),
        "val_recordings": len(val_recs),
        "val_patients": len(val_pts),
        "val_windows": len(val_dataset),
        "batch_size": batch_size
    }

    return train_loader, val_loader, stats


if __name__ == "__main__":
    train_ld, val_ld, st = get_bidmc_dataloaders(batch_size=8)
    print("DataLoader Statistics:")
    print(json.dumps(st, indent=2))

    batch = next(iter(train_ld))
    print("\nBatch tensor shapes:")
    print("  ecg:         ", batch["ecg"].shape)
    print("  ppg:         ", batch["ppg"].shape)
    print("  rr_target:   ", batch["rr_target"].shape)
    print("  rr_mask:     ", batch["rr_mask"].shape)
    print("  phase_target:", batch["phase_target"].shape)
    print("  phase_mask:  ", batch["phase_mask"].shape)
