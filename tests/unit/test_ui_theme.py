"""Phase 6 Task 10 (D-066, D-067): the Streamlit config keeps the UI local, sends no usage
statistics, and its theme colors are readable (WCAG contrast at least 4.5:1)."""

from __future__ import annotations

import tomllib
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / ".streamlit" / "config.toml"


def luminance(hex_color: str) -> float:
    rgb = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_contrast_helper_matches_known_values() -> None:
    assert round(contrast("#000000", "#FFFFFF"), 1) == 21.0
    assert round(contrast("#FFFFFF", "#FFFFFF"), 1) == 1.0


def config() -> dict:
    return tomllib.loads(CONFIG.read_text())


def test_the_ui_listens_only_on_this_machine_and_sends_no_statistics() -> None:
    c = config()
    assert c["server"]["address"] == "127.0.0.1"
    assert c["browser"]["gatherUsageStats"] is False


def test_theme_text_is_readable_on_every_background() -> None:
    theme = config()["theme"]
    for background in (theme["backgroundColor"], theme["secondaryBackgroundColor"]):
        assert contrast(theme["textColor"], background) >= 4.5
    assert contrast("#FFFFFF", theme["primaryColor"]) >= 4.5  # button text on primary
    assert contrast(theme["primaryColor"], theme["backgroundColor"]) >= 4.5  # links


def test_the_theme_loads_no_web_font() -> None:
    theme = config()["theme"]
    assert theme.get("font", "sans serif") in ("sans serif", "serif", "monospace")
    assert "http" not in CONFIG.read_text()
