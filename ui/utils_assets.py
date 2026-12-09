"""Local asset discovery, base64 encoding, and stylesheet utilities for BioSynth Her."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict

UI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = UI_DIR.parent
ASSETS_DIR = UI_DIR / "assets"

_MIME_TYPES: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def get_asset_base64(filename: str | Path) -> str:
    """Reads a file under ui/assets/ (or an explicit path) and returns base64 text."""
    path = Path(filename)
    if not path.is_absolute():
        path = ASSETS_DIR / path
    if not path.exists():
        return ""
    try:
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    except Exception:
        return ""


def get_asset_data_uri(filename: str | Path) -> str:
    """Returns a full data URI for embedding local images or SVGs into HTML/CSS."""
    path = Path(filename)
    if not path.is_absolute():
        path = ASSETS_DIR / path
    b64 = get_asset_base64(path)
    if not b64:
        return ""
    mime = _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return f"data:{mime};base64,{b64}"


def load_stylesheet(filename: str = "styles.css") -> str:
    """Loads CSS text from ui/ (falling back to ui/assets/style.css if needed)."""
    css_path = UI_DIR / filename
    if not css_path.exists():
        css_path = ASSETS_DIR / "style.css"
    if not css_path.exists():
        return ""
    try:
        return css_path.read_text(encoding="utf-8")
    except Exception:
        return ""
