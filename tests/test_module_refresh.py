import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from module_refresh import drop_stale_modules, mark_imported


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    """A tiny package ``fakepkg`` whose ``mod`` first has only ``old``."""
    pkg = tmp_path / "fakepkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text("old = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path, pkg
    for name in [m for m in sys.modules if m.startswith("fakepkg")]:
        del sys.modules[name]


def redeploy(pkg: Path) -> None:
    (pkg / "mod.py").write_text("old = 1\nnew = 2\n")
    future = time.time() + 10
    os.utime(pkg / "mod.py", (future, future))


def test_new_name_fails_without_the_guard(fake_package):
    _, pkg = fake_package
    import fakepkg.mod  # noqa: F401

    redeploy(pkg)
    with pytest.raises(ImportError):
        from fakepkg.mod import new  # noqa: F401


def test_guard_reimports_changed_source(fake_package):
    src, pkg = fake_package
    import fakepkg.mod  # noqa: F401

    mark_imported("fakepkg")
    assert drop_stale_modules("fakepkg", src) is False  # unchanged: keep cache
    redeploy(pkg)
    assert drop_stale_modules("fakepkg", src) is True
    from fakepkg.mod import new

    assert new == 2


def test_package_imported_before_the_guard_counts_as_stale(fake_package):
    src, _ = fake_package
    import fakepkg.mod  # noqa: F401

    assert drop_stale_modules("fakepkg", src) is True
    assert "fakepkg.mod" not in sys.modules


def test_guard_handles_a_single_module(tmp_path, monkeypatch):
    (tmp_path / "fakemod.py").write_text("text = 'old'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import fakemod

    mark_imported("fakemod")
    assert drop_stale_modules("fakemod", tmp_path) is False
    (tmp_path / "fakemod.py").write_text("text = 'new'\n")
    future = time.time() + 10
    os.utime(tmp_path / "fakemod.py", (future, future))
    assert drop_stale_modules("fakemod", tmp_path) is True
    import fakemod as reloaded

    assert reloaded.text == "new"
    del sys.modules["fakemod"]
    assert fakemod.text == "old"
