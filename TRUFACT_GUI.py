"""Start the TRU-FACT paper GUI directly from the extracted source folder."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "desktop" / "launch.py"),
                   run_name="__main__")
