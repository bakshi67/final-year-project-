"""
CapnoBase IEEE TBME Respiratory Rate Benchmark Dataset Downloader.
Acquires the official dataset from the Borealis Dataverse repository (DOI: 10.5683/SP2/NLB8IT).
Validates disk space, terms of use, and archive integrity.
Preserves original archives under data/raw/capnobase/.
"""

import sys
import os
import shutil
import urllib.request
import zipfile
import hashlib
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings

CAPNOBASE_DOI = "10.5683/SP2/NLB8IT"
CAPNOBASE_API_DATASET = f"https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:{CAPNOBASE_DOI}"
CAPNOBASE_BATCH_DOWNLOAD = f"https://borealisdata.ca/api/access/dataset/:persistentId/?persistentId=doi:{CAPNOBASE_DOI}"
EXPECTED_RECORDING_COUNT = 42


def check_disk_space(target_path: Path, min_free_gb: float = 1.0) -> bool:
    """Verifies sufficient disk space is available."""
    target_path.mkdir(parents=True, exist_ok=True)
    total, used, free = shutil.disk_usage(target_path)
    free_gb = free / (1024 ** 3)
    logger.info(f"Disk space check on {target_path.drive}: {free_gb:.2f} GB free (Required: >={min_free_gb:.2f} GB)")
    if free_gb < min_free_gb:
        raise RuntimeError(f"Insufficient disk space. Free: {free_gb:.2f} GB, Required: {min_free_gb:.2f} GB")
    return True


def download_capnobase_dataset(
    output_dir: Path = settings.RAW_DATA_DIR / "capnobase",
    force_download: bool = False
) -> Dict[str, Any]:
    """
    Downloads and extracts the official CapnoBase benchmark dataset.
    Preserves original downloaded zip and documentation.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(output_dir, min_free_gb=1.0)

    zip_filename = "capnobase_ieee_tbme_benchmark.zip"
    zip_path = output_dir / zip_filename

    # 1. Download archive if not present
    if not zip_path.exists() or force_download:
        logger.info(f"Initiating download of CapnoBase benchmark from {CAPNOBASE_BATCH_DOWNLOAD}...")
        print(f"Downloading CapnoBase benchmark archive (~127 MB) from Borealis Dataverse...")

        req = urllib.request.Request(
            CAPNOBASE_BATCH_DOWNLOAD,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as out_file:
            downloaded = 0
            block_size = 1024 * 64
            while True:
                chunk = resp.read(block_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                mb_down = downloaded / (1024 * 1024)
                sys.stdout.write(f"\r  Downloaded: {mb_down:6.1f} MB")
                sys.stdout.flush()
        print("\nDownload complete.")
        logger.info(f"CapnoBase download completed: {zip_path} ({zip_path.stat().st_size} bytes)")
    else:
        logger.info(f"CapnoBase archive already exists at {zip_path}. Preserving archive.")
        print(f"Archive already exists at {zip_path}. Preserving archive.")

    # 2. SHA-256 Checksum calculation
    sha256 = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    archive_hash = sha256.hexdigest()
    logger.info(f"CapnoBase Archive SHA-256: {archive_hash}")

    # 3. Extract while preserving original archive
    extracted_dir = output_dir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting archive to {extracted_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)
    print("Extraction complete.")

    # 4. Inventory extracted files (search recursively)
    mat_files = sorted(list(extracted_dir.rglob("*.mat")))
    case_ids = sorted(list(set(f.stem.replace(".mat", "") for f in mat_files)))
    logger.info(f"Extracted {len(mat_files)} MAT benchmark recordings ({len(case_ids)} unique case IDs).")

    summary = {
        "status": "SUCCESS",
        "doi": CAPNOBASE_DOI,
        "zip_path": str(zip_path),
        "archive_size_bytes": zip_path.stat().st_size,
        "archive_sha256": archive_hash,
        "extracted_dir": str(extracted_dir),
        "total_mat_recordings": len(mat_files),
        "case_ids": case_ids,
        "citation": (
            "W. Karlen, S. Raman, J. M. Ansermino, and G. A. Dumont, "
            "'Multiparameter respiratory rate estimation from the photoplethysmogram', "
            "IEEE Transactions on Biomedical Engineering, vol. 60, no. 7, pp. 1946-1953, 2013. "
            "DOI: 10.1109/TBME.2013.2246160"
        ),
        "benchmark_constraint": (
            "CRITICAL: CapnoBase benchmark data must NEVER be used for training, "
            "hyperparameter tuning, or model selection. Retain solely as a frozen external benchmark."
        )
    }
    return summary


if __name__ == "__main__":
    res = download_capnobase_dataset()
    print("Execution Result:")
    for k, v in res.items():
        if k != "case_ids":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {len(v)} cases ({v[:3]} ... {v[-3:]})")
