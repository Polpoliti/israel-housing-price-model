"""Re-import a local package when its source changed under a running process.

Streamlit Community Cloud applies a redeploy by re-running the app script in the
same Python process. Modules imported by the previous version stay in
``sys.modules``, so ``from pkg.module import new_name`` fails with an ImportError
until someone reboots the app. This module drops the stale modules instead.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

STAMP = "_imported_at"


def newest_source_mtime(src_dir: Path, package: str) -> float:
    """Latest modification time of a package's ``.py`` files, or of a single module."""
    path = src_dir / package
    if path.is_dir():
        return max(p.stat().st_mtime for p in path.rglob("*.py"))
    return (src_dir / f"{package}.py").stat().st_mtime


def drop_stale_modules(package: str, src_dir: Path) -> bool:
    """Drop a package or single module from ``sys.modules`` if its source is newer.

    A package imported before this guard existed has no stamp and is treated as
    stale. Returns True when modules were dropped, so callers can clear caches.
    """
    loaded = sys.modules.get(package)
    if loaded is None:
        return False
    stamp = getattr(loaded, STAMP, None)
    if stamp is not None and newest_source_mtime(src_dir, package) <= stamp:
        return False
    for name in [m for m in sys.modules if m == package or m.startswith(f"{package}.")]:
        del sys.modules[name]
    return True


def mark_imported(package: str) -> None:
    """Record when ``package`` was imported (call right after importing it)."""
    module = sys.modules[package]
    if getattr(module, STAMP, None) is None:
        setattr(module, STAMP, time.time())
