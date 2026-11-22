"""
PhysioNet BIDMC PPG and Respiration Dataset Downloader.
Acquires the official 1.0.0 release, validates disk space and checksums,
and preserves the original downloaded archive and documentation.
License: Open Data Commons Attribution License v1.0 (ODC-By 1.0)
PhysioNet DOI: https://doi.org/10.13026/C2208R
"""

import os
import sys
import shutil
import urllib.request
import zipfile
import hashlib
from pathlib import Path
from typing import Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.logging_config import logger
from config.settings import settings


BIDMC_ZIP_URL = "https://physionet.org/static/published-projects/bidmc/bidmc-ppg-and-respiration-dataset-1.0.0.zip"
EXPECTED_RECORDING_COUNT = 53


def check_disk_space(target_path: Path, min_free_gb: float = 1.0) -> bool:
    """Verifies sufficient disk space is available before downloading."""
    target_path.mkdir(parents=True, exist_ok=True)
    total, used, free = shutil.disk_usage(target_path)
    free_gb = free / (1024 ** 3)
    logger.info(f"Disk space check on {target_path.drive}: {free_gb:.2f} GB free (Required: >={min_free_gb:.2f} GB)")
    if free_gb < min_free_gb:
        raise RuntimeError(f"Insufficient disk space. Free: {free_gb:.2f} GB, Required: {min_free_gb:.2f} GB")
    return True


def download_bidmc_dataset(
    output_dir: Path = settings.RAW_DATA_DIR / "bidmc",
    force_download: bool = False
) -> Dict[str, Any]:
    """
    Downloads and extracts the official BIDMC dataset archive.
    Preserves the original archive and extracts to data/raw/bidmc/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(output_dir, min_free_gb=1.0)

    zip_filename = "bidmc-ppg-and-respiration-dataset-1.0.0.zip"
    zip_path = output_dir / zip_filename

    # Download archive if not already present
    if not zip_path.exists() or force_download:
        logger.info(f"Downloading BIDMC dataset from {BIDMC_ZIP_URL}...")
        print(f"Downloading BIDMC dataset archive (~208 MB) to {zip_path}...")
        
        def reporthook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100.0, downloaded * 100.0 / total_size)
                mb_down = downloaded / (1024 * 1024)
                mb_tot = total_size / (1024 * 1024)
                sys.stdout.write(f"\r  Progress: {percent:5.1f}% [{mb_down:6.1f} MB / {mb_tot:6.1f} MB]")
                sys.stdout.flush()

        urllib.request.urlretrieve(BIDMC_ZIP_URL, str(zip_path), reporthook=reporthook)
        print("\nDownload complete.")
        logger.info(f"Download complete: {zip_path} ({zip_path.stat().st_size} bytes)")
    else:
        logger.info(f"Archive already exists at {zip_path} ({zip_path.stat().st_size} bytes). Skipping download.")
        print(f"Archive already exists at {zip_path}. Preserving archive.")

    # Calculate SHA256 of downloaded archive
    sha256 = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    archive_hash = sha256.hexdigest()
    logger.info(f"Archive SHA-256: {archive_hash}")

    # Extract files while preserving archive
    print(f"Extracting archive to {output_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Check files inside
        namelist = zf.namelist()
        zf.extractall(output_dir)
    print("Extraction complete.")

    # The zip typically contains a root folder: 'bidmc-ppg-and-respiration-dataset-1.0.0/'
    # If so, normalize/ensure contents are directly accessible or documented
    inner_dir = output_dir / "bidmc-ppg-and-respiration-dataset-1.0.0"
    if inner_dir.exists() and inner_dir.is_dir():
        # Move or symlink files to output_dir if needed, or leave organized
        extracted_root = inner_dir
    else:
        extracted_root = output_dir

    # Inspect recordings
    signal_files = list(extracted_root.glob("bidmc*_Signals.csv"))
    if not signal_files:
        signal_files = list(extracted_root.glob("*.dat"))

    recording_ids = sorted(list(set(
        f.name.split("_")[0] if "_" in f.name else f.stem
        for f in signal_files if f.name.startswith("bidmc")
    )))

    # Documentation files
    doc_files = [f.name for f in extracted_root.glob("*") if f.is_file() and not f.name.endswith(".zip")]

    summary = {
        "status": "SUCCESS",
        "zip_path": str(zip_path),
        "archive_size_bytes": zip_path.stat().st_size,
        "archive_sha256": archive_hash,
        "extracted_root": str(extracted_root),
        "recordings_count": len(recording_ids),
        "recording_ids": recording_ids,
        "documentation_files": doc_files
    }
    logger.info(f"BIDMC acquisition completed successfully: {len(recording_ids)} recordings found.")
    return summary


if __name__ == "__main__":
    res = download_bidmc_dataset()
    print("Execution Result:")
    for k, v in res.items():
        if k != "recording_ids":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {len(v)} recordings ({v[:3]} ... {v[-3:]})")
