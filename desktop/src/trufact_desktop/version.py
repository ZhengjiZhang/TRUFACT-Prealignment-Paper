"""Desktop release identifier and the version displayed by this build."""
from pathlib import Path
import sys

RELEASE_VERSION = "0.1.0"
PRODUCT_NAME = "TRU-FACT Pre-alignment"
if getattr(sys, "frozen", False):
    VERSION = (Path(__file__).with_name("build-version.txt")).read_text(encoding="utf-8").strip()
else:
    VERSION = RELEASE_VERSION
DISPLAY_NAME = f"{PRODUCT_NAME} v{VERSION}"
