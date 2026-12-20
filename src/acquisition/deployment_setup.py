"""Prepare required public research data for hosted dashboard startup."""

from pathlib import Path
from typing import Optional

from config.settings import settings
from src.acquisition.bidmc_downloader import download_bidmc_dataset


def ensure_bidmc_dataset_available(dataset_dir: Optional[Path] = None) -> Path:
    """Download and verify the complete BIDMC release when it is not present."""
    data_path = dataset_dir or (
        settings.RAW_DATA_DIR
        / "bidmc"
        / "bidmc-ppg-and-respiration-dataset-1.0.0"
    )

    def missing_headers() -> list[str]:
        missing = []
        for recording_number in range(1, 54):
            recording_id = f"bidmc{recording_number:02d}"
            for suffix in (".hea", "n.hea"):
                if not (data_path / f"{recording_id}{suffix}").is_file():
                    missing.append(f"{recording_id}{suffix}")
        return missing

    missing = missing_headers()
    if not missing:
        return data_path

    download_bidmc_dataset(output_dir=data_path.parent)
    missing = missing_headers()
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            "The BIDMC archive download/extraction did not produce all 53 recordings. "
            f"Missing headers include: {preview}"
        )

    return data_path
