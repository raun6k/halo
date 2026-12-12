"""Add competition/policy_verdict/ and tests/ to sys.path for pytest runs from any working directory."""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PKG_DIR = TESTS_DIR.parent

for path in (str(PKG_DIR), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)
