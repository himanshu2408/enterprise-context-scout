#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

try:
    from context_scout.db.rls_catalog_audit import main
except ModuleNotFoundError:
    repo_src = Path(__file__).resolve().parents[4] / "src"
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from context_scout.db.rls_catalog_audit import main


if __name__ == "__main__":
    sys.exit(main())
