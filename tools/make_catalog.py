#!/usr/bin/env python3
"""Generate public/catalog.json from public/models/manifest.json.

The viewer on a static host (GitHub Pages) has no /api/models endpoint, so the
catalogue is frozen into catalog.json at build time. Re-run this whenever
manifest.json or the model files change.

Usage:  python3 tools/make_catalog.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "public" / "models"
MANIFEST = MODELS / "manifest.json"
OUT = ROOT / "public" / "catalog.json"


def main() -> int:
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"manifest.json unreadable: {exc}", file=sys.stderr)
        return 1

    models = [e for e in data.get("models", []) if isinstance(e, dict)]
    missing = [e.get("id", "?") for e in models if not (MODELS / e.get("file", "").removeprefix("models/")).is_file()]
    if missing:
        print(f"manifest entries reference missing files: {', '.join(missing)}", file=sys.stderr)
        return 1

    OUT.write_text(json.dumps({"models": models, "discovered": [], "supported": []}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} with {len(models)} model(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())