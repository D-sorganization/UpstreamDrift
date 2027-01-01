"""CLI: ``python -m src.shared.python.eom_report --outdir DIR``."""

from __future__ import annotations

from .report import main

if __name__ == "__main__":
    raise SystemExit(main())
