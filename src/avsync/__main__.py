"""Allow ``python -m avsync`` in addition to the installed ``avsync`` script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
