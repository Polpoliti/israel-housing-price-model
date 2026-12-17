"""Where the deployed model bundle lives: in git, or as a GitHub release asset.

The model trained for the frozen evaluation is committed (``models/model.joblib``)
so a fresh clone runs offline. The monthly refresh does not commit a new 31 MB file
each time (that would grow the repository forever); it publishes the bundle as a
release asset and commits a small pointer, ``models/model_pointer.json``, with the
asset's URL and SHA-256. The app downloads the asset once into ``models/cache``.
If the pointer is unreadable, the download fails or the checksum does not match, it
falls back to the committed model and logs a warning, so the app still starts. When
``models/`` is read-only (e.g. mounted ``:ro`` in docker-compose), the cache goes to the
system temp directory instead. The release URL needs no token only while the repository
is public; a private repository would always fall back.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import httpx
import joblib

from housing_price.config import BUNDLE_NAME

logger = logging.getLogger(__name__)

POINTER_NAME = "model_pointer.json"
_DOWNLOAD_LOCK = threading.Lock()  # one download per process, even with many sessions


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` (follows GitHub's redirect to its file storage)."""
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)


def read_pointer(models_dir: Path) -> dict | None:
    """Return the release pointer, or None if there is none or it cannot be read."""
    path = models_dir / POINTER_NAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return {key: str(data[key]) for key in ("version", "url", "sha256")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("ignoring unreadable model pointer %s: %s", path, exc)
        return None


def deployed_evaluation_file(models_dir: Path) -> str:
    """Name of the deployed model's evaluation file, without downloading anything.

    With a pointer, the release version names it; otherwise the committed bundle does.
    """
    pointer = read_pointer(models_dir)
    if pointer is not None:
        return f"{pointer['version']}.json"
    return joblib.load(models_dir / BUNDLE_NAME)["evaluation_file"]


def previous_model_in_use(bundle: dict, models_dir: Path) -> str | None:
    """Return the pointed release version if ``bundle`` is not it (a fallback), else None.

    The app uses this to say openly that the previous model is serving, so the figures
    it shows are never mistaken for those of the documented (newer) model.
    """
    pointer = read_pointer(models_dir)
    if pointer is None or bundle["evaluation_file"] == f"{pointer['version']}.json":
        return None
    return pointer["version"]


def _cache_dir(models_dir: Path) -> Path | None:
    """Return a writable cache dir: ``models/cache``, else one in the system temp dir."""
    for candidate in (
        models_dir / "cache",
        Path(tempfile.gettempdir()) / "housing_price_models",
    ):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(candidate, os.W_OK):
            return candidate
    return None


def resolve_bundle_path(
    models_dir: Path, download: Callable[[str, Path], None] = http_download
) -> Path:
    """Return the path of the bundle to load, downloading the pointed-to one if needed."""
    committed = models_dir / BUNDLE_NAME
    pointer = read_pointer(models_dir)
    if pointer is None:
        return committed
    with _DOWNLOAD_LOCK:
        try:
            cache = _cache_dir(models_dir)
            if cache is None:
                raise OSError("no writable cache directory")
            cached = cache / f"{pointer['version']}.joblib"
            if cached.exists() and sha256(cached) == pointer["sha256"]:
                return cached
            partial = cached.with_suffix(f".{os.getpid()}.part")
            try:
                download(pointer["url"], partial)
                if sha256(partial) != pointer["sha256"]:
                    raise ValueError(f"checksum mismatch for {pointer['url']}")
                partial.replace(cached)
            finally:
                partial.unlink(missing_ok=True)
        except Exception as exc:  # keep serving the committed model
            logger.warning("using the committed model; could not fetch %s: %s", pointer["url"], exc)
            return committed
    logger.info("downloaded model %s", pointer["version"])
    return cached


def write_pointer(models_dir: Path, bundle: Path, version: str, repository: str) -> dict:
    """Write the pointer for a bundle published as release ``model-<version>``."""
    data = {
        "version": version,
        "url": f"https://github.com/{repository}/releases/download/model-{version}/{BUNDLE_NAME}",
        "sha256": sha256(bundle),
    }
    (models_dir / POINTER_NAME).write_text(json.dumps(data, indent=2) + "\n")
    return data


def main() -> None:
    """CLI for the monthly workflow.

    ``python -m housing_price.model_store VERSION OWNER/REPO`` writes the pointer;
    ``python -m housing_price.model_store --evaluation-file`` prints the deployed
    model's evaluation file without downloading the model.
    """
    import argparse

    from housing_price.config import settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-file", action="store_true")
    parser.add_argument("version", nargs="?")
    parser.add_argument("repository", nargs="?")
    args = parser.parse_args()
    if args.evaluation_file:
        sys.stdout.write(deployed_evaluation_file(settings.models_dir) + "\n")
        return
    if not (args.version and args.repository):
        parser.error("VERSION and OWNER/REPO are required")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = write_pointer(
        settings.models_dir, settings.models_dir / BUNDLE_NAME, args.version, args.repository
    )
    logger.info("pointer: %s", data)


if __name__ == "__main__":
    main()
