"""Locate bundled resources both from source and inside a PyInstaller bundle."""
import sys
from pathlib import Path


def resource_path(*parts) -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        root = Path(base) / "nit_toolbox" / "resources"
    else:
        root = Path(__file__).resolve().parent
    return root.joinpath(*parts)
