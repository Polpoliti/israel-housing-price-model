import hashlib
import json

import pytest

from housing_price.model_store import POINTER_NAME, resolve_bundle_path, write_pointer


@pytest.fixture
def models_dir(tmp_path):
    (tmp_path / "model.joblib").write_bytes(b"committed model")
    return tmp_path


def fake_download(content: bytes, calls: list):
    def download(url, dest):
        calls.append(url)
        dest.write_bytes(content)

    return download


def pointer(models_dir, content: bytes, version="v2"):
    data = {
        "version": version,
        "url": f"https://example.org/{version}/model.joblib",
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    (models_dir / POINTER_NAME).write_text(json.dumps(data))


def test_without_pointer_the_committed_model_is_used(models_dir):
    calls = []
    assert (
        resolve_bundle_path(models_dir, fake_download(b"x", calls)) == models_dir / "model.joblib"
    )
    assert calls == []


def test_pointer_downloads_once_and_caches(models_dir):
    calls = []
    pointer(models_dir, b"new model")
    path = resolve_bundle_path(models_dir, fake_download(b"new model", calls))
    assert path == models_dir / "cache" / "v2.joblib" and path.read_bytes() == b"new model"
    assert resolve_bundle_path(models_dir, fake_download(b"new model", calls)) == path
    assert len(calls) == 1


def test_checksum_mismatch_falls_back_to_the_committed_model(models_dir, caplog):
    pointer(models_dir, b"new model")
    path = resolve_bundle_path(models_dir, fake_download(b"tampered", []))
    assert path == models_dir / "model.joblib"
    assert not (models_dir / "cache" / "v2.joblib").exists()
    assert "checksum" in caplog.text


def test_download_error_falls_back_to_the_committed_model(models_dir, caplog):
    pointer(models_dir, b"new model")

    def broken(url, dest):
        raise OSError("network is down")

    assert resolve_bundle_path(models_dir, broken) == models_dir / "model.joblib"
    assert "network is down" in caplog.text


def test_write_pointer_records_url_and_checksum(models_dir):
    model = models_dir / "model.joblib"
    data = write_pointer(models_dir, model, "test_2026-01-01_2026-06-30", "Polpoliti/repo")
    assert data["url"] == (
        "https://github.com/Polpoliti/repo/releases/download/"
        "model-test_2026-01-01_2026-06-30/model.joblib"
    )
    assert data["sha256"] == hashlib.sha256(b"committed model").hexdigest()
    assert json.loads((models_dir / POINTER_NAME).read_text()) == data
