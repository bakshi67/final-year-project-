"""Tests for preparing the public BIDMC dataset for hosted startup."""

from pathlib import Path

import pytest

from src.acquisition import deployment_setup
from src.acquisition.deployment_setup import ensure_bidmc_dataset_available


def create_recording_headers(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for recording_number in range(1, 54):
        recording_id = f"bidmc{recording_number:02d}"
        (dataset_dir / f"{recording_id}.hea").touch()
        (dataset_dir / f"{recording_id}n.hea").touch()


def test_existing_complete_dataset_skips_download(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "dataset"
    create_recording_headers(dataset_dir)

    def unexpected_download(**kwargs):
        raise AssertionError("A complete dataset should not be downloaded again")

    monkeypatch.setattr(deployment_setup, "download_bidmc_dataset", unexpected_download)

    assert ensure_bidmc_dataset_available(dataset_dir) == dataset_dir


def test_missing_dataset_downloads_and_verifies_release(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "dataset"
    calls = []

    def download(output_dir):
        calls.append(output_dir)
        create_recording_headers(dataset_dir)

    monkeypatch.setattr(deployment_setup, "download_bidmc_dataset", download)

    assert ensure_bidmc_dataset_available(dataset_dir) == dataset_dir
    assert calls == [tmp_path]


def test_incomplete_download_fails_explicitly(tmp_path, monkeypatch):
    def incomplete_download(output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(deployment_setup, "download_bidmc_dataset", incomplete_download)

    with pytest.raises(RuntimeError, match="did not produce all 53 recordings"):
        ensure_bidmc_dataset_available(tmp_path / "dataset")
