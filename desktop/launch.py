"""Launch this checkout without changing the environment's editable core install."""
from pathlib import Path
import sys


if __name__ == "__main__":
    desktop = Path(__file__).resolve().parent
    sys.path[:0] = [str(desktop / "src"), str(desktop.parent)]
    from trufact_desktop.__main__ import main

    raise SystemExit(main())
