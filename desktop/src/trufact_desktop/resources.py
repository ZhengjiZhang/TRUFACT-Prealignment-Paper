"""User-facing resources in source installs and the relocatable desktop bundle."""
from pathlib import Path
import sys


def example_directory():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "example_data"
    return Path(__file__).resolve().parent / "example_data"
