import hashlib
import json
import threading
import time
from pathlib import Path

import joblib
import pytest

from housing_price.model_store import (
    POINTER_NAME,
    deployed_evaluation_file,
    previous_model_in_use,
    resolve_bundle_path,
    write_pointer,
)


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


def test_malformed_pointer_falls_back_to_the_committed_model(models_dir, caplog):
    (models_dir / POINTER_NAME).write_text("{not json")
    assert resolve_bundle_path(models_dir, fake_download(b"x", [])) == models_dir / "model.joblib"
    assert "pointer" in caplog.text


def test_read_only_models_dir_uses_a_temporary_cache(models_dir, monkeypatch, tmp_path_factory):
    pointer(models_dir, b"new model")
    spare = tmp_path_factory.mktemp("spare")
    monkeypatch.setattr("housing_price.model_store.tempfile.gettempdir", lambda: str(spare))
    real_mkdir = Path.mkdir

    def read_only_mkdir(self, *args, **kwargs):
        if self == models_dir / "cache":
            raise OSError(30, "Read-only file system")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", read_only_mkdir)
    path = resolve_bundle_path(models_dir, fake_download(b"new model", []))
    assert path.read_bytes() == b"new model" and spare in path.parents


def test_concurrent_first_requests_download_once(models_dir):
    pointer(models_dir, b"new model")
    calls, results = [], []

    def slow(url, dest):
        calls.append(url)
        time.sleep(0.2)
        dest.write_bytes(b"new model")

    threads = [
        threading.Thread(target=lambda: results.append(resolve_bundle_path(models_dir, slow)))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert set(results) == {models_dir / "cache" / "v2.joblib"}


def test_deployed_evaluation_file_reads_the_pointer_without_downloading(models_dir):
    pointer(models_dir, b"new model", version="test_2026-01-01_2026-06-30")
    assert deployed_evaluation_file(models_dir) == "test_2026-01-01_2026-06-30.json"


def test_deployed_evaluation_file_without_pointer_reads_the_committed_bundle(models_dir):
    joblib.dump({"evaluation_file": "test_a_b.json"}, models_dir / "model.joblib")
    assert deployed_evaluation_file(models_dir) == "test_a_b.json"


def test_cli_prints_the_deployed_evaluation_file(models_dir, monkeypatch, capsys):
    from housing_price import model_store

    pointer(models_dir, b"new model", version="test_2026-01-01_2026-06-30")
    monkeypatch.setattr("housing_price.config.settings.models_dir", models_dir)
    monkeypatch.setattr("sys.argv", ["model_store", "--evaluation-file"])
    model_store.main()
    assert capsys.readouterr().out.strip() == "test_2026-01-01_2026-06-30.json"


def test_previous_model_is_reported_when_the_bundle_is_not_the_pointed_release(models_dir):
    pointer(models_dir, b"new model", version="test_new")
    assert previous_model_in_use({"evaluation_file": "test_old.json"}, models_dir) == "test_new"
    assert previous_model_in_use({"evaluation_file": "test_new.json"}, models_dir) is None


def test_no_previous_model_without_a_pointer(models_dir):
    assert previous_model_in_use({"evaluation_file": "test_old.json"}, models_dir) is None
