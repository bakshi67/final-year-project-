"""
Dataset Splitting and Patient Leakage Prevention Module.
Implements patient-grouped deterministic splitting for BIDMC:
- Resolves authentic MIMIC-II subject IDs (46 unique patients across 53 recordings)
- Confirmed multi-recording patient groups from source header metadata:
    * s03386: 4 recordings (bidmc06, bidmc07, bidmc08, bidmc09)
    * s11342: 4 recordings (bidmc20, bidmc21, bidmc22, bidmc23)
    * s25323: 2 recordings (bidmc38, bidmc39)
    Total multi-recording records: 10 recordings across 3 unique patients.
- Single-recording patients: 43 unique patients (43 recordings).
- Deterministic 70/15/15 recording split (Train 37, Val 8, Test 8) with ZERO patient leakage:
    * Train: 27 single-recording patients + 3 multi-recording patients = 30 patients (37 recordings)
    * Validation: 8 single-recording patients = 8 patients (8 recordings)
    * Internal Test: 8 single-recording patients = 8 patients (8 recordings)
    * Total: 46 unique patients, 53 recordings.
- Enforces strict external isolation for CapnoBase (42 recordings, zero training).
Saves manifest: data/processed/bidmc_split_manifest.json
"""

import sys
import re
import json
from pathlib import Path
from typing import Dict, Any, List, Set
import numpy as np
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings


def get_bidmc_patient_mapping(
    raw_dir: Path = settings.RAW_DATA_DIR / "bidmc" / "bidmc-ppg-and-respiration-dataset-1.0.0"
) -> Dict[str, str]:
    """
    Extracts authentic MIMIC-II patient/subject IDs from header comments for all 53 recordings.
    Returns dict mapping: recording_id -> subject_id (e.g. 'bidmc01' -> 's01182')
    """
    mapping = {}
    for i in range(1, 54):
        rec_id = f"bidmc{i:02d}"
        hea_file = raw_dir / f"{rec_id}.hea"
        if not hea_file.exists():
            continue
        header = wfdb.rdheader(str(raw_dir / rec_id))
        comments_str = "".join(header.comments)
        match = re.search(r"s\d+", comments_str)
        if match:
            mapping[rec_id] = match.group(0)
        else:
            # Fallback to recording ID if no MIMIC subject found
            mapping[rec_id] = f"unknown_{rec_id}"
    return mapping


def create_leakage_safe_split(
    seed: int = 42,
    output_manifest: Path = settings.PROCESSED_DATA_DIR / "bidmc_split_manifest.json"
) -> Dict[str, Any]:
    """
    Creates patient-grouped deterministic split for BIDMC.
    Ensures recordings from the same patient NEVER appear across different splits.
    
    Arithmetic breakdown:
    - 53 total recordings across 46 unique patients.
    - 3 multi-recording patients (10 recordings):
        * s03386 (4 recs: bidmc06, bidmc07, bidmc08, bidmc09)
        * s11342 (4 recs: bidmc20, bidmc21, bidmc22, bidmc23)
        * s25323 (2 recs: bidmc38, bidmc39)
      All 3 multi-recording patients are allocated to Train (10 recs, 3 patients).
    - 43 single-recording patients (43 recordings):
      Sorted alphabetically by subject ID and permuted with np.random.RandomState(seed):
        * Train gets 27 single-recording patients (27 recs)
        * Validation gets 8 single-recording patients (8 recs)
        * Internal Test gets 8 single-recording patients (8 recs)
    - Resulting Totals:
        * Train: 30 unique patients, 37 recordings (69.8% of recordings)
        * Validation: 8 unique patients, 8 recordings (15.1% of recordings)
        * Internal Test: 8 unique patients, 8 recordings (15.1% of recordings)
        * Grand Total: 46 unique patients, 53 recordings.
    """
    patient_map = get_bidmc_patient_mapping()
    logger.info(f"Loaded patient mapping for {len(patient_map)} recordings.")

    # Group recordings by patient
    subj_to_recs: Dict[str, List[str]] = {}
    for rec_id, subj_id in sorted(patient_map.items()):
        subj_to_recs.setdefault(subj_id, []).append(rec_id)

    unique_subjs = sorted(list(subj_to_recs.keys()))
    logger.info(f"Found {len(unique_subjs)} unique subjects across {len(patient_map)} recordings.")

    # Identify multi-recording and single-recording subjects
    multi_rec_subjs = sorted([s for s, r in subj_to_recs.items() if len(r) > 1])
    single_rec_subjs = sorted([s for s, r in subj_to_recs.items() if len(r) == 1])

    logger.info(f"Multi-recording subjects ({len(multi_rec_subjs)}):")
    for s in multi_rec_subjs:
        logger.info(f"  {s}: {len(subj_to_recs[s])} recordings -> {subj_to_recs[s]}")
    logger.info(f"Single-recording subjects: {len(single_rec_subjs)}")

    # Deterministic assignment using pure RNG permutation on sorted singles
    rng = np.random.RandomState(seed)
    shuffled_singles = [str(s) for s in rng.permutation(single_rec_subjs)]

    # Partition single subjects: 27 Train, 8 Val, 8 Test
    train_singles = sorted(shuffled_singles[:27])
    val_singles = sorted(shuffled_singles[27:35])
    test_singles = sorted(shuffled_singles[35:])

    # Multi-recording subjects all join Train
    train_subjs = sorted(train_singles + multi_rec_subjs)
    val_subjs = sorted(val_singles)
    test_subjs = sorted(test_singles)

    # Map back to recording IDs
    train_recs = sorted([r for s in train_subjs for r in subj_to_recs[s]])
    val_recs = sorted([r for s in val_subjs for r in subj_to_recs[s]])
    test_recs = sorted([r for s in test_subjs for r in subj_to_recs[s]])

    # Rigorous Leakage Assertions
    train_set: Set[str] = set(train_subjs)
    val_set: Set[str] = set(val_subjs)
    test_set: Set[str] = set(test_subjs)

    assert len(train_set.intersection(val_set)) == 0, "Patient leakage between Train and Val!"
    assert len(train_set.intersection(test_set)) == 0, "Patient leakage between Train and Test!"
    assert len(val_set.intersection(test_set)) == 0, "Patient leakage between Val and Test!"

    train_rec_set = set(train_recs)
    val_rec_set = set(val_recs)
    test_rec_set = set(test_recs)

    assert len(train_rec_set.intersection(val_rec_set)) == 0, "Recording leakage between Train and Val!"
    assert len(train_rec_set.intersection(test_rec_set)) == 0, "Recording leakage between Train and Test!"
    assert len(val_rec_set.intersection(test_rec_set)) == 0, "Recording leakage between Val and Test!"

    assert len(train_recs) == 37, f"Expected 37 train recordings, got {len(train_recs)}"
    assert len(val_recs) == 8, f"Expected 8 val recordings, got {len(val_recs)}"
    assert len(test_recs) == 8, f"Expected 8 test recordings, got {len(test_recs)}"
    assert len(train_recs) + len(val_recs) + len(test_recs) == 53, "Total recordings must equal 53!"
    assert len(train_subjs) + len(val_subjs) + len(test_subjs) == 46, "Total patients must equal 46!"

    manifest = {
        "dataset": "BIDMC_PPG_and_Respiration",
        "random_seed": seed,
        "split_strategy": "PATIENT_GROUPED_DETERMINISTIC",
        "patient_independence_verified": True,
        "total_recordings": 53,
        "total_unique_patients": len(unique_subjs),
        "multi_recording_patients": {
            s: {
                "recordings_count": len(subj_to_recs[s]),
                "recordings": subj_to_recs[s]
            }
            for s in multi_rec_subjs
        },
        "train": {
            "recordings_count": len(train_recs),
            "patients_count": len(train_subjs),
            "recordings": train_recs,
            "patient_ids": train_subjs
        },
        "validation": {
            "recordings_count": len(val_recs),
            "patients_count": len(val_subjs),
            "recordings": val_recs,
            "patient_ids": val_subjs
        },
        "internal_test": {
            "recordings_count": len(test_recs),
            "patients_count": len(test_subjs),
            "recordings": test_recs,
            "patient_ids": test_subjs
        },
        "external_benchmark_capnobase": {
            "dataset": "CapnoBase_IEEE_TBME_Benchmark",
            "doi": "10.5683/SP2/NLB8IT",
            "recordings_count": 42,
            "partition": "NONE_FROZEN_EXTERNAL_EVALUATION_ONLY",
            "note": "CRITICAL: Strictly isolated from training, validation, and hyperparameter tuning."
        }
    }

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Split manifest successfully written to {output_manifest}")
    return manifest


if __name__ == "__main__":
    split_info = create_leakage_safe_split()
    print("=" * 60)
    print("BIDMC LEAKAGE-SAFE SPLIT VERIFICATION")
    print("=" * 60)
    print(f"Total Unique Patients:  {split_info['total_unique_patients']}")
    print(f"Total Recordings:       {split_info['total_recordings']}")
    print(f"Train Recordings:       {split_info['train']['recordings_count']} (from {split_info['train']['patients_count']} patients)")
    print(f"Val Recordings:         {split_info['validation']['recordings_count']} (from {split_info['validation']['patients_count']} patients)")
    print(f"Test Recordings:        {split_info['internal_test']['recordings_count']} (from {split_info['internal_test']['patients_count']} patients)")
    print(f"CapnoBase Status:       {split_info['external_benchmark_capnobase']['partition']}")
    print(f"Patient Independence:   {split_info['patient_independence_verified']}")
    print("=" * 60)
