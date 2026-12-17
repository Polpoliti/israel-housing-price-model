import json

import joblib

from housing_price import predict


def setup_models(tmp_path, monkeypatch):
    joblib.dump({"name": "committed"}, tmp_path / "model.joblib")
    joblib.dump({"name": "release"}, tmp_path / "release.joblib")
    (tmp_path / "model_pointer.json").write_text(
        json.dumps({"version": "v2", "url": "https://x", "sha256": "0"})
    )
    monkeypatch.setattr(predict.settings, "models_dir", tmp_path)
    predict.load_bundle.cache_clear()


def test_a_fallback_is_retried_after_the_retry_interval(tmp_path, monkeypatch):
    setup_models(tmp_path, monkeypatch)
    answers = [tmp_path / "model.joblib", tmp_path / "release.joblib"]
    monkeypatch.setattr(predict, "resolve_bundle_path", lambda models_dir: answers.pop(0))
    monkeypatch.setattr(predict, "FALLBACK_RETRY_SECONDS", 0)
    assert predict.load_bundle()["name"] == "committed"
    assert predict.load_bundle()["name"] == "release"
    predict.load_bundle.cache_clear()


def test_a_downloaded_release_stays_cached(tmp_path, monkeypatch):
    setup_models(tmp_path, monkeypatch)
    calls = []

    def resolve(models_dir):
        calls.append(1)
        return tmp_path / "release.joblib"

    monkeypatch.setattr(predict, "resolve_bundle_path", resolve)
    monkeypatch.setattr(predict, "FALLBACK_RETRY_SECONDS", 0)
    assert predict.load_bundle()["name"] == predict.load_bundle()["name"] == "release"
    assert len(calls) == 1
    predict.load_bundle.cache_clear()
