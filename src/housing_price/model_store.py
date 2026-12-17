"""Where the deployed model bundle lives: in git, or as a GitHub release asset.

The model trained for the frozen evaluation is committed (``models/model.joblib``)
so a fresh clone runs offline. The monthly refresh does not commit a new 31 MB file
each time (that would grow the repository forever); it publishes the bundle as a
release asset and commits a small pointer, ``models/model_pointer.json``, with the
asset's URL and SHA-256. The app downloads the asset once into ``models/cache``.
If the download fails or the checksum does not match, it falls back to the committed
model and logs a warning, so the app still starts.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path

import httpx

from housing_price.config import BUNDLE_NAME

logger = logging.getLogger(__name__)

POINTER_NAME = "model_pointer.json"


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


def resolve_bundle_path(
    models_dir: Path, download: Callable[[str, Path], None] = http_download
) -> Path:
    """Return the path of the bundle to load, downloading the pointed-to one if needed."""
    committed = models_dir / BUNDLE_NAME
    pointer_path = models_dir / POINTER_NAME
    if not pointer_path.exists():
        return committed
    pointer = json.loads(pointer_path.read_text())
    cached = models_dir / "cache" / f"{pointer['version']}.joblib"
    if cached.exists() and sha256(cached) == pointer["sha256"]:
        return cached
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(".part")
    try:
        download(pointer["url"], partial)
        if sha256(partial) != pointer["sha256"]:
            raise ValueError(f"checksum mismatch for {pointer['url']}")
    except Exception as exc:  # keep serving the committed model
        partial.unlink(missing_ok=True)
        logger.warning("using the committed model; could not fetch %s: %s", pointer["url"], exc)
        return committed
    partial.replace(cached)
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
    """CLI: ``python -m housing_price.model_store VERSION OWNER/REPO`` writes the pointer."""
    import argparse

    from housing_price.config import settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("repository")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = write_pointer(
        settings.models_dir, settings.models_dir / BUNDLE_NAME, args.version, args.repository
    )
    logger.info("pointer: %s", data)


if __name__ == "__main__":
    main()
