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
