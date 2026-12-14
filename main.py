"""Convenience wrapper so ``python main.py`` works without installing."""

from __future__ import annotations

from ticket_eda.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
