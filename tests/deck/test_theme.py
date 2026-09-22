import pytest
from PIL import Image
from pptx.util import Inches

from deck import theme


def _texts(slide):
    return [s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text]


def test_content_slide_has_the_reference_furniture():
    prs = theme.new_deck()
    assert (prs.slide_width, prs.slide_height) == (Inches(13.333), Inches(7.5))
    s = theme.content_slide(prs, "data · corpora", "Five corpora, four languages", theme.BLUE)
    texts = _texts(s)
    assert texts[0] == "DATA · CORPORA" and texts[1] == "Five corpora, four languages"
    assert "1" in texts and any("García Cárdenas" in t for t in texts)
    bar = s.shapes[1]
    assert bar.height == Inches(0.16) and bar.fill.fore_color.rgb == theme.BLUE
    fonts = {r.font.name for sh in s.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs for r in p.runs}
    assert fonts == {"Verdana"}


def test_slide_numbers_increment_and_skip_nothing():
    prs = theme.new_deck()
    theme.title_slide(prs, "T", "S", "A", "L")
    theme.section_slide(prs, 1, "Sec", "sub", theme.BLUE)
    s = theme.content_slide(prs, "x", "y", theme.BLUE)
    assert "3" in _texts(s)


def test_bullets_and_cards_render_text():
    prs = theme.new_deck()
    s = theme.content_slide(prs, "x", "y", theme.RED)
    theme.bullets(s, ["plain", ("Lead", " rest")], theme.RED)
    theme.cards(s, ["one", "two"], theme.RED)
    joined = " ".join(_texts(s))
    assert "▸ plain" in joined and "Lead rest" in joined and "one" in joined and "✓" in joined


def test_picture_raises_when_it_would_cover_the_footer(tmp_path):
    """A tall/narrow image placed low on the slide would extend past FOOTER_SAFE_Y (7.05) and
    hide the footer rule/text beneath it -- this must be caught before add_picture runs."""
    prs = theme.new_deck()
    s = theme.content_slide(prs, "x", "y", theme.RED)
    tall = tmp_path / "tall.png"
    Image.new("RGB", (200, 400), "white").save(tall)  # aspect (w/h) = 0.5
    with pytest.raises(ValueError, match="tall.png"):
        theme.picture(s, tall, 0.55, 4.3, 5.8)  # height = 5.8/0.5 = 11.6in -> bottom way past 7.05


def test_picture_does_not_raise_when_it_fits(tmp_path):
    prs = theme.new_deck()
    s = theme.content_slide(prs, "x", "y", theme.RED)
    fits = tmp_path / "fits.png"
    Image.new("RGB", (400, 200), "white").save(fits)  # aspect (w/h) = 2.0
    pic = theme.picture(s, fits, 0.55, 4.05, 4.4)  # height = 4.4/2.0 = 2.2in -> bottom = 6.25 < 7.05
    assert pic is not None
