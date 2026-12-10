"""Allow ``python -m orthobinder`` as well as the console script."""

from __future__ import annotations

from orthobinder.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
