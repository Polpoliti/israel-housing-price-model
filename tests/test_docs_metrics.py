import copy
import json

import pytest

from housing_price.docs_metrics import DOCS, load_inputs, render_blocks, update_text


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_committed_docs_match_the_evaluation_files(inputs):
    blocks = render_blocks(*inputs)
    for path in DOCS:
        text = path.read_text()
        assert update_text(text, blocks) == text, f"run `make docs`: {path.name} is out of date"


def test_a_changed_metric_only_changes_its_marker_region(inputs):
    evaluation, backtest, details = inputs
    changed = copy.deepcopy(evaluation)
    changed["results"]["with_gush"]["lightgbm"]["median_ape"] = 9.87
    text = "intro 7.3%\n<!-- metrics:readme-gap:start -->old<!-- metrics:readme-gap:end -->\nend"
    out = update_text(text, render_blocks(changed, backtest, details))
    assert out.startswith("intro 7.3%\n") and out.endswith("\nend")
    assert "instead of 9.9%" in out and "old" not in out


def test_missing_end_marker_is_an_error(inputs):
    with pytest.raises(ValueError, match="no end marker"):
        update_text("<!-- metrics:readme-gap:start -->x", render_blocks(*inputs))


def test_unknown_block_is_an_error(inputs):
    text = "<!-- metrics:nope:start -->x<!-- metrics:nope:end -->"
    with pytest.raises(ValueError, match="no rendered block"):
        update_text(text, render_blocks(*inputs))


def test_rendering_is_idempotent(inputs):
    blocks = render_blocks(*inputs)
    for path in DOCS:
        once = update_text(path.read_text(), blocks)
        assert update_text(once, blocks) == once


def test_inputs_follow_the_release_pointer_without_downloading(tmp_path, monkeypatch):
    (tmp_path / "evaluation").mkdir()
    evaluation = {"version": "test_2026-01-01_2026-06-30"}
    (tmp_path / "evaluation" / "test_2026-01-01_2026-06-30.json").write_text(json.dumps(evaluation))
    (tmp_path / "model_pointer.json").write_text(
        json.dumps({"version": "test_2026-01-01_2026-06-30", "url": "https://x", "sha256": "0"})
    )

    def no_network(*args, **kwargs):
        raise AssertionError("docs inputs must not download the model")

    monkeypatch.setattr("housing_price.model_store.http_download", no_network)
    assert load_inputs(tmp_path) == (evaluation, None, None)
