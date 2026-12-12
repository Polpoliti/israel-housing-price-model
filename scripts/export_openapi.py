"""Write the API's OpenAPI schema and a static ReDoc page to ``docs/api``.

The page is published with GitHub Pages, so the API reference can be read without
running the service. ``tests/test_api.py`` checks the committed schema is current.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from housing_price.api import app

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs" / "api"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Israeli Apartment Price Estimator: API reference</title>
  <style>body { margin: 0; }</style>
</head>
<body>
  <redoc spec-url="openapi.json" hide-download-button></redoc>
  <!-- ReDoc 2.1.5 (MIT, see REDOC_LICENSE), served from this site rather than a CDN -->
  <script src="redoc.standalone.js"></script>
</body>
</html>
"""


def schema_text() -> str:
    """Return the OpenAPI schema as stable, pretty-printed JSON."""
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main() -> None:
    """Write ``openapi.json`` and ``index.html``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "openapi.json").write_text(schema_text())
    (DOCS_DIR / "index.html").write_text(PAGE)
    logging.getLogger(__name__).info("wrote the API reference to %s", DOCS_DIR)


if __name__ == "__main__":
    main()
