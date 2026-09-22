from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

FOOTER_SAFE_Y = 7.05  # leave 0.07 in above the footer rule at y=7.12

ORANGE, BLUE, RED, LIGHT_BLUE = (RGBColor.from_string(c) for c in ("E9500E", "008BD2", "E4003B", "32BEF0"))
TEXT, MUTED, WHITE, BLACK = (RGBColor.from_string(c) for c in ("222222", "595959", "FFFFFF", "000000"))
FOOTER = "Juan José García Cárdenas · Voice Emotion Recognition · Course project"
FONT = "Verdana"


def tint(color: RGBColor, amount: float) -> RGBColor:
    return RGBColor(*(round(c + (255 - c) * amount) for c in color))


def new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    return prs


def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, alpha=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    if alpha is not None:
        fill = s.fill._xPr.find(qn("a:solidFill"))[0]
        node = fill.makeelement(qn("a:alpha"), {"val": str(int(alpha * 100000))})
        fill.append(node)
    return s


def _text(slide, text, x, y, w, h, size, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _run(p, line, size, color, bold)
    return box


def _run(paragraph, text, size, color, bold=False):
    r = paragraph.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
    r.font.color.rgb = color
    return r


def _cover(prs, color):
    s = _blank(prs)
    _rect(s, 0, 0, 13.333, 7.5, color)
    _rect(s, -6.4, -6.2, 10, 10, WHITE, MSO_SHAPE.OVAL, alpha=0.12)
    _rect(s, 7.3, 2.1, 11.2, 11.2, BLACK, MSO_SHAPE.OVAL, alpha=0.10)
    return s


def title_slide(prs, title, subtitle, author, line, color=ORANGE):
    s = _cover(prs, color)
    _text(s, title, 0.9, 1.3, 11.7, 1.7, 34, WHITE, bold=True)
    _rect(s, 0.92, 3.15, 2.2, 0.03, WHITE)
    _text(s, subtitle, 0.9, 3.35, 11.6, 0.6, 16, WHITE)
    _text(s, author, 0.9, 4.4, 11.6, 1.4, 21, WHITE, bold=True)
    _text(s, line, 0.9, 5.75, 11.6, 0.4, 13, WHITE, bold=True)
    return s


def section_slide(prs, number, title, subtitle, color):
    s = _cover(prs, color)
    _text(s, str(number), 0.9, 1.35, 6.0, 1.9, 110, tint(color, 0.58), bold=True)
    _text(s, title, 0.95, 3.25, 11.7, 1.7, 38, WHITE, bold=True)
    _rect(s, 1.0, 5.6, 2.3, 0.03, WHITE)
    _text(s, subtitle, 1.0, 5.82, 11.3, 1.1, 15, tint(color, 0.86))
    return s


def content_slide(prs, tag, title, color):
    s = _blank(prs)
    _rect(s, 0, 0, 13.333, 7.5, WHITE)
    _rect(s, 0, 0, 13.333, 0.16, color)
    _text(s, tag.upper(), 0.55, 0.34, 12.0, 0.3, 12, color, bold=True)
    _text(s, title, 0.55, 0.64, 12.2, 0.7, 25, TEXT, bold=True)
    _rect(s, 0.55, 7.12, 12.23, 0.01, tint(MUTED, 0.6))
    _text(s, FOOTER, 0.55, 7.16, 11.15, 0.28, 8.5, TEXT)
    _text(s, str(len(prs.slides)), 11.8, 7.16, 0.98, 0.28, 9, MUTED, align=PP_ALIGN.RIGHT)
    return s


def bullets(slide, items, color, x=0.55, y=1.65, w=6.3, h=4.6, size=14):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(size * 0.7)
        _run(p, "▸ ", size, color, bold=True)
        if isinstance(item, tuple):
            _run(p, item[0], size, TEXT, bold=True)
            _run(p, item[1], size, TEXT)
        else:
            _run(p, item, size, TEXT)
    return box


def attribution(slide, text):
    """Small muted source-attribution line, placed low enough to clear the footer rule."""
    bottom = 6.75 + 0.3
    assert bottom <= FOOTER_SAFE_Y, f"attribution would extend to y={bottom:.2f} > {FOOTER_SAFE_Y}"
    return _text(slide, text, 0.55, 6.75, 8, 0.3, 8, MUTED)


def picture(slide, path, x, y, w, caption=None):
    path = Path(path)
    with Image.open(path) as img:
        img_w, img_h = img.size
    h = w * img_h / img_w
    bottom = y + h
    if bottom > FOOTER_SAFE_Y:
        raise ValueError(f"picture {path.name} would end at y={bottom:.2f} > {FOOTER_SAFE_Y}")
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    if caption:
        _text(slide, caption, x, y + h + 0.08, w, 0.4, 10, MUTED)
    return pic


def cards(slide, texts, color, y0=1.8):
    h = min(1.49, (5.0 - 0.26 * (len(texts) - 1)) / len(texts))
    for i, t in enumerate(texts):
        y = y0 + i * (h + 0.26)
        _rect(slide, 0.9, y, 11.5, h, tint(color, 0.92), MSO_SHAPE.ROUNDED_RECTANGLE)
        _rect(slide, 0.9, y, 0.11, h, color)
        _rect(slide, 1.3, y + (h - 0.68) / 2, 0.68, 0.68, color, MSO_SHAPE.ROUNDED_RECTANGLE)
        _text(slide, "✓", 1.3, y + (h - 0.68) / 2, 0.68, 0.68, 24, WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        _text(slide, t, 2.25, y, 9.8, h, 18, TEXT, anchor=MSO_ANCHOR.MIDDLE)


def callout(slide, text, color, x, y, w, h, size=16):
    _rect(slide, x, y, w, h, color, MSO_SHAPE.ROUNDED_RECTANGLE)
    _text(slide, text, x + 0.25, y, w - 0.5, h, size, WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, rows, x, y, w, col_widths, color, size=12):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows)))
    tbl = shape.table
    total = sum(col_widths)
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(w * cw / total)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color if i == 0 else (tint(color, 0.92) if i % 2 else WHITE)
            p = cell.text_frame.paragraphs[0]
            _run(p, value, size, WHITE if i == 0 else TEXT, bold=i == 0)
    return tbl
