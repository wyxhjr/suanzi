#!/usr/bin/env python3
"""Suanzi eBPF closed-loop entrypoint."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suanzi.closed_loop import main


if __name__ == "__main__":
    raise SystemExit(main())
