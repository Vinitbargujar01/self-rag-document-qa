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


# ------------------------------------------------- D-070: the Clean Pro look

import re  # noqa: E402

STYLE = Path(__file__).resolve().parents[2] / "app" / "ui" / "style.css"
APP = Path(__file__).resolve().parents[2] / "app" / "ui" / "streamlit_app.py"


def test_theme_is_clean_pro() -> None:
    theme = config()["theme"]
    assert (theme["primaryColor"], theme["backgroundColor"], theme["secondaryBackgroundColor"],
            theme["textColor"]) == ("#4F46E5", "#FFFFFF", "#F8FAFC", "#0F172A")  # fmt: skip


def test_primary_is_readable_on_both_backgrounds() -> None:
    theme = config()["theme"]
    for background in (theme["backgroundColor"], theme["secondaryBackgroundColor"]):
        assert contrast(theme["primaryColor"], background) >= 4.5


def test_the_stylesheet_loads_nothing_from_the_web() -> None:
    css = STYLE.read_text("utf-8")
    assert "@import" not in css and "http" not in css.lower()
    assert "url(" not in css


def test_the_stylesheet_respects_reduced_motion_and_shows_focus() -> None:
    css = STYLE.read_text("utf-8")
    assert "prefers-reduced-motion" in css and ":focus-visible" in css


def test_unsafe_html_is_used_only_for_the_stylesheet() -> None:
    source = APP.read_text("utf-8")
    assert len(re.findall(r"unsafe_allow_html\s*=\s*True", source)) == 1
    body = source[source.index("def inject_style") :]
    body = body[: body.index("\ndef ", 1)]
    assert "unsafe_allow_html=True" in body


def test_the_title_has_a_gradient_and_the_stat_cards_are_compact() -> None:
    css = STYLE.read_text("utf-8")
    assert "linear-gradient" in css and "background-clip" in css
    metric = css[css.index('div[data-testid="stMetric"] {') :]
    assert "padding: 10px 14px" in metric.split("}")[0]
    from tests.unit.test_ui_theme import contrast as c

    assert c("#0F172A", "#FFFFFF") >= 4.5 and c("#4F46E5", "#FFFFFF") >= 4.5  # both ends readable


def test_the_title_stays_visible_when_text_clipping_is_unsupported() -> None:
    """Transparent text is only set inside @supports; otherwise the h1 keeps a solid colour."""
    css = STYLE.read_text("utf-8")
    start = css.index("h1 {")
    h1 = css[start : css.index("}", start)]
    assert "transparent" not in h1.split("@supports")[0]
    supports = css[css.index("@supports") :]
    assert "-webkit-background-clip: text" in supports.split("{")[0]
    assert "transparent" in supports


def test_the_sidebar_brand_is_not_styled_as_a_small_section_label() -> None:
    """The sidebar h3 rule makes headings small and grey; the brand line must not be an h3."""
    source = (STYLE.parent / "streamlit_app.py").read_text("utf-8")
    assert '"### :material/auto_awesome: Self-RAG"' not in source


def test_streamlit_upload_limit_matches_the_server() -> None:
    """Phase 8 Task 7 (D-075): the upload box shows the limit the server enforces, so a user
    is never told 200 MB and then refused at 50 MB."""
    from app.config import get_settings

    assert config()["server"]["maxUploadSize"] * 1024 * 1024 == get_settings().max_file_bytes


def test_the_logo_is_local_and_loads_nothing() -> None:
    """D-081: a drawing in the repository; the SVG namespace is its only address."""
    for name in ("logo.svg", "logo_icon.svg"):
        svg = (STYLE.parent / name).read_text("utf-8")
        assert svg.count("http") == 1 and 'xmlns="http://www.w3.org/2000/svg"' in svg
        assert "href" not in svg and "<script" not in svg
    assert "st.logo(" in APP.read_text("utf-8")
