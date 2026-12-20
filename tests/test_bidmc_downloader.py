from pathlib import Path

import pytest

from src.acquisition import bidmc_downloader


class FakeResponse:
    headers = {"Content-Length": "5"}

    def __init__(self):
        self.chunks = iter((b"hello", b""))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, size):
        return next(self.chunks)


def test_download_archive_streams_complete_file_with_timeout(tmp_path, monkeypatch):
    destination = tmp_path / "archive.zip"
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        return FakeResponse()

    monkeypatch.setattr(bidmc_downloader.urllib.request, "urlopen", fake_urlopen)

    bidmc_downloader._download_archive("https://example.test/archive.zip", destination)

    assert destination.read_bytes() == b"hello"
    assert calls == [
        ("https://example.test/archive.zip", bidmc_downloader.DOWNLOAD_TIMEOUT_SECONDS)
    ]
    assert not Path(f"{destination}.part").exists()


def test_download_archive_removes_partial_file_on_timeout(tmp_path, monkeypatch):
    destination = tmp_path / "archive.zip"

    def timeout(*args, **kwargs):
        raise TimeoutError("connection timed out")

    monkeypatch.setattr(bidmc_downloader.urllib.request, "urlopen", timeout)

    with pytest.raises(RuntimeError, match="within 60 seconds per network read"):
        bidmc_downloader._download_archive("https://example.test/archive.zip", destination)

    assert not destination.exists()
    assert not Path(f"{destination}.part").exists()
