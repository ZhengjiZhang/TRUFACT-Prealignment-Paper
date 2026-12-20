"""The desktop's single Classic Refined appearance; computation is independent."""
from pathlib import Path

from PyQt6.QtWidgets import QApplication


def apply_theme(window):
    """Keep native light controls and apply the approved visual hierarchy."""
    window.setPalette(QApplication.style().standardPalette())
    window.setStyleSheet(
        (Path(__file__).parent / "styles" / "classic.qss").read_text(encoding="utf-8")
    )
