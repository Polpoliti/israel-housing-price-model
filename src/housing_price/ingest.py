"""Download raw deal records from the open Tax Authority register.

Each city is fetched as one CSV, cached under ``data/raw`` and never re-downloaded
unless ``--force`` is passed. Requests are sequential with a fixed delay so the
source is not overloaded.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import httpx

from housing_price.config import CITIES, settings

logger = logging.getLogger(__name__)


def raw_path(city_code: int, raw_dir: Path | None = None) -> Path:
    """Return the cache path of a city's raw CSV."""
    return (raw_dir or settings.raw_dir) / f"deals_{city_code}.csv"


def download_city(client: httpx.Client, city_code: int, dest: Path) -> int:
    """Stream one city's deals to ``dest`` and return the number of bytes written."""
    params = {"settlement_code": str(city_code), "current": "true"}
    tmp = dest.with_suffix(".part")
    written = 0
    with client.stream("GET", settings.source_url, params=params) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
                written += len(chunk)
    tmp.replace(dest)  # atomic: a half-written file never looks like a cache hit
    return written


def ingest(cities: dict[int, str] | None = None, force: bool = False) -> list[Path]:
    """Download every configured city that is not cached yet."""
    cities = cities or CITIES
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    headers = {"User-Agent": "housing-price-portfolio-project (educational, non-commercial)"}
    with httpx.Client(timeout=settings.request_timeout_s, headers=headers) as client:
        for i, (code, name) in enumerate(cities.items()):
            dest = raw_path(code)
            paths.append(dest)
            if dest.exists() and not force:
                logger.info("cache hit: %s (%s)", name, dest.name)
                continue
            if i > 0:
                time.sleep(settings.request_delay_s)
            size = download_city(client, code, dest)
            logger.info("downloaded %s: %.1f MB", name, size / 1e6)
    return paths


def main() -> None:
    """CLI entry point: ``python -m housing_price.ingest [--force]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download cached files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest(force=args.force)


if __name__ == "__main__":
    main()
