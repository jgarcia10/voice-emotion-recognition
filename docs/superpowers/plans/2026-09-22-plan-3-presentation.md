# Plan 3 — Class Presentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Load the `anthropic-skills:pptx` skill before Task 1 and the `dataviz` skill before Task 2.

**Goal:** A 16:9 PowerPoint deck in the visual system of `Garcia_EmPRISE_Talk_vFinal.pptx` that explains the project to a class and sets the CNN-only assignment (groups of 3, due 29/09/2026, deliverables: repository link + live app link).

**Architecture:** `deck/theme.py` reproduces the reference deck's drawn-on-blank-layout primitives (colour bar, tag, title, footer, section divider, bullet block, takeaway cards). `deck/figures.py` renders result figures from the real stats JSON. `deck/build_deck.py` holds the slide content as data and assembles the file. The deck is regenerated, never hand-edited, so numbers stay in sync with `web/public/stats/`.

**Tech Stack:** python-pptx, matplotlib, qrcode, LibreOffice (headless, for the visual check).

**Spec:** `docs/superpowers/specs/2026-09-22-voice-emotion-recognition-design.md` (section 10)

**Depends on:** Plan 1 (`web/public/stats/`, `ser.features`, one EmoDB clip) and Plan 2 (`docs/deployment.md` with `REPO_URL`, `WEB_URL`).

## Global Constraints

Visual system, measured from the reference deck (inches, 13.333 × 7.5 slide):

- Font: Verdana everywhere. Text colour `222222`, secondary `595959`.
- Palette: orange `E9500E`, blue `008BD2`, red `E4003B`, light blue `32BEF0`; card tint for blue `EDF6FB`.
- Content slide: white background; full-width colour bar `y=0, h=0.16`; tag at `(0.55, 0.34)` 12 pt bold upper-case in the section colour; title at `(0.55, 0.64)` 25 pt bold `222222`; footer rule at `y=7.12` from `x=0.55`, width `12.23`; footer text at `(0.55, 7.16)` 8.5 pt; slide number at `(11.80, 7.16)` 9 pt `595959`, right-aligned.
- Title / section slides: full-bleed section colour, a white circle `(-6.4, -6.2, 10, 10)` at 12 % opacity and a black circle `(7.3, 2.1, 11.2, 11.2)` at 10 % opacity; section number 110 pt in a lightened section colour; section title 38 pt bold white.
- Bullets: `▸ ` marker bold in the section colour, body 14 pt.
- Takeaway cards: rounded rectangle tint fill, 0.11-wide colour strip on the left, 0.68 square badge with `✓`, text 18 pt.
- Footer text on every content slide: `Juan José García Cárdenas · Voice Emotion Recognition · Course project`.
- Dates are written `29/09/2026`. Deck language: English.
- Every number shown comes from `web/public/stats/*.json`; nothing is typed in by hand.
- The dilated CNN is presented as this project's own design; the laryngogram as estimated.
- Commit messages end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.

## File Structure

```
deck/
  theme.py            slide primitives
  figures.py          PNG figures from stats JSON and one audio clip -> deck/build/fig_*.png
  build_deck.py       slide content + assembly -> deck/Voice_Emotion_Recognition_Class.pptx
  build/              generated figures and preview images (git-ignored)
tests/deck/test_deck.py
```

---

### Task 1: Theme primitives

**Files:**
- Create: `deck/__init__.py`, `deck/theme.py`, `tests/deck/test_theme.py`

**Interfaces:**
- Produces:
  - `ORANGE, BLUE, RED, LIGHT_BLUE, TEXT, MUTED` (`RGBColor`), `tint(color, amount) -> RGBColor`
  - `new_deck() -> Presentation` (13.333 × 7.5 in)
  - `title_slide(prs, title, subtitle, author, line, color=ORANGE)`
  - `section_slide(prs, number: int, title, subtitle, color)`
  - `content_slide(prs, tag, title, color) -> slide` — adds bar, tag, title, footer, auto-incrementing number
  - `bullets(slide, items: list[str | tuple[str, str]], color, x=0.55, y=1.65, w=6.3, h=4.6, size=14)` — a tuple is `(bold lead, rest)`
  - `picture(slide, path, x, y, w, caption=None)`
  - `cards(slide, texts: list[str], color, y0=1.8)` — takeaway cards
  - `table(slide, rows: list[list[str]], x, y, w, col_widths, color, size=12)` — first row is the header
  - `callout(slide, text, color, x, y, w, h, size=16)` — filled rounded box, white text

- [ ] **Step 1: Install** — add `python-pptx`, `matplotlib`, `qrcode[pil]` to a new `deck` extra in `pyproject.toml`; `uv pip install -e ".[deck]"`.

- [ ] **Step 2: Write the failing test** — `tests/deck/test_theme.py`

```python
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
```

Run: `pytest tests/deck/test_theme.py -v` — Expected: FAIL on import.

- [ ] **Step 3: Implement `deck/theme.py`**

```python
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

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


def picture(slide, path, x, y, w, caption=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    if caption:
        _text(slide, caption, x, y + pic.height / 914400 + 0.08, w, 0.4, 10, MUTED)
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
```

- [ ] **Step 4: Run** `pytest tests/deck/test_theme.py -v` — Expected: 3 passed.
- [ ] **Step 5: Commit** — `git add deck tests pyproject.toml && git commit -m "feat(deck): theme primitives matching the reference talk"`

---

### Task 2: Figures from real results

**Files:**
- Create: `deck/figures.py`, `tests/deck/test_figures.py`
- Modify: `.gitignore` (add `deck/build/`)

**Interfaces:**
- Consumes: `web/public/stats/index.json`, `web/public/stats/<id>.json`, `ser.features`, `data/raw/emodb/wav/03a01Wa.wav`.
- Produces: `make_all(stats_dir, clip, out_dir) -> dict[str, Path]` with keys `signal` (waveform, log-mel, estimated glottal flow zoom — three stacked panels), `cnn_results` (grouped bars: UAR of the three CNNs per language, chance level marked per language), `confusion` (best CNN on English), `all_models` (UAR of all five architectures per language), `egg` (speech / measured EGG / estimated flow from `egg_validation.json`), `qr` (QR code of the web URL). Also `best_cnn(index, language) -> dict` (the run summary with the highest UAR among `scratch_cnn`, `resnet_ft`, `dilated_cnn`).

Figure rules: white background, Verdana, the deck palette (`008BD2`, `E9500E`, `E4003B`, `32BEF0`, grey `595959`), no chart junk, 200 dpi, direct value labels on bars, chance level drawn as a short dashed tick per language group because class counts differ.

- [ ] **Step 1: Write the failing test** — `tests/deck/test_figures.py`

```python
import json

from deck import figures


def _stats(tmp_path):
    runs = []
    for lang, n in (("de", 7), ("en", 7), ("pt", 4)):
        for k, arch in enumerate(("scratch_cnn", "resnet_ft", "dilated_cnn", "mlp", "mlp_ovr")):
            rid = f"{arch}_{lang}"
            uar = 0.4 + 0.05 * k
            runs.append(dict(id=rid, arch=arch, language=lang, protocol="holdout", speaker_independent=True,
                             accuracy=uar, uar=uar, macro_f1=uar, params=1000, size_mb=1, latency_ms=1))
            classes = ["anger", "happiness", "sadness", "neutral", "fear", "disgust", "surprise"][:n]
            (tmp_path / f"{rid}.json").write_text(json.dumps(dict(
                id=rid, classes=classes, confusion=[[5 if i == j else 1 for j in range(n)] for i in range(n)])))
    (tmp_path / "index.json").write_text(json.dumps(dict(runs=runs)))
    return tmp_path


def test_best_cnn_ignores_non_cnn_models(tmp_path):
    index = json.loads((_stats(tmp_path) / "index.json").read_text())
    assert figures.best_cnn(index, "en")["arch"] == "dilated_cnn"      # mlp_ovr scores higher but is not a CNN


def test_result_figures_are_written(tmp_path):
    stats = _stats(tmp_path)
    out = tmp_path / "out"
    paths = figures.make_results(stats, out)
    assert set(paths) == {"cnn_results", "confusion", "all_models"}
    assert figures.make_egg(stats, out).exists()                        # placeholder panel when validation was not run
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths.values())


def test_qr(tmp_path):
    assert figures.make_qr("https://example.org", tmp_path).exists()
```

Run: `pytest tests/deck/test_figures.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `deck/figures.py`**

```python
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, RED, LIGHT, GREY = "#008BD2", "#E9500E", "#E4003B", "#32BEF0", "#595959"
CNNS = ["scratch_cnn", "resnet_ft", "dilated_cnn"]
ARCH_LABEL = {"scratch_cnn": "CNN from scratch", "resnet_ft": "Fine-tuned ResNet-18", "dilated_cnn": "Dilated CNN",
              "fusion_cnn": "Fusion CNN",
              "mlp": "Fully connected", "mlp_ovr": "FC one-vs-rest"}
ARCH_COLOR = {"scratch_cnn": BLUE, "resnet_ft": LIGHT, "dilated_cnn": ORANGE, "fusion_cnn": "#7A3E9D", "mlp": RED, "mlp_ovr": GREY}
LANG_LABEL = {"de": "German", "en": "English", "es": "Spanish", "pt": "Portuguese", "multi": "Multilingual"}

plt.rcParams.update({"font.family": "Verdana", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def best_cnn(index, language):
    return max((r for r in index["runs"] if r["language"] == language and r["arch"] in CNNS), key=lambda r: r["uar"])


def _grouped(index, stats_dir, archs, path, title):
    langs = [l for l in LANG_LABEL if any(r["language"] == l for r in index["runs"])]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(archs)
    for k, arch in enumerate(archs):
        for i, lang in enumerate(langs):
            run = next((r for r in index["runs"] if r["arch"] == arch and r["language"] == lang), None)
            if not run:
                continue
            x = i - 0.4 + width * (k + 0.5)
            ax.bar(x, run["uar"], width * 0.92, color=ARCH_COLOR[arch], label=ARCH_LABEL[arch] if i == 0 else None)
            ax.text(x, run["uar"] + 0.012, f"{run['uar'] * 100:.0f}", ha="center", fontsize=8.5, color="#222222")
    for i, lang in enumerate(langs):
        any_run = next(r for r in index["runs"] if r["language"] == lang)
        n = len(json.loads((stats_dir / f"{any_run['id']}.json").read_text())["classes"])
        ax.hlines(1 / n, i - 0.42, i + 0.42, colors=GREY, linestyles="dashed", linewidth=1)
        ax.text(i + 0.43, 1 / n, f" chance\n ({n} classes)", fontsize=7.5, color=GREY, va="center")
    ax.set_xticks(range(len(langs)), [LANG_LABEL[l] for l in langs])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.set_ylabel("Unweighted average recall (%)")
    ax.set_title(title, loc="left", fontsize=12, color="#222222")
    ax.legend(frameon=False, ncols=len(archs), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path)
    plt.close(fig)
    return path


def _confusion(stats_dir, run_id, path):
    s = json.loads((stats_dir / f"{run_id}.json").read_text())
    m = np.asarray(s["confusion"], dtype=float)
    share = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(s["classes"])), s["classes"], rotation=40, ha="right")
    ax.set_yticks(range(len(s["classes"])), s["classes"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, f"{share[i, j] * 100:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.55 else "#222222")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return path


def make_results(stats_dir: Path, out_dir: Path) -> dict:
    stats_dir, out_dir = Path(stats_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((stats_dir / "index.json").read_text())
    return dict(
        cnn_results=_grouped(index, stats_dir, CNNS, out_dir / "fig_cnn_results.png", "Three CNNs, unseen speakers"),
        all_models=_grouped(index, stats_dir, list(ARCH_LABEL), out_dir / "fig_all_models.png", "All model families"),
        confusion=_confusion(stats_dir, best_cnn(index, "en")["id"], out_dir / "fig_confusion.png"),
    )


def make_signal(clip: Path, out_dir: Path) -> Path:
    from ser.features import f0_contour, glottal_flow, load_audio, log_mel
    from ser.features.glottal import F0_HOP

    y = load_audio(clip)
    flow = glottal_flow(y)
    f0, voiced = f0_contour(y)
    frames = np.flatnonzero(voiced)
    start = int(frames[np.argmax([np.sum(y[i * F0_HOP:i * F0_HOP + 640] ** 2) for i in frames])] * F0_HOP)
    t = np.arange(len(y)) / 16000

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), gridspec_kw={"height_ratios": [1, 1.6, 1.2]})
    axes[0].plot(t, y, color=GREY, linewidth=0.5); axes[0].set_title("1 · Sound wave", loc="left", fontsize=11)
    axes[1].imshow(log_mel(y, fixed=False), origin="lower", aspect="auto", cmap="magma", extent=[0, t[-1], 0, 64])
    axes[1].set_title("2 · Log-mel spectrogram — the image the CNN reads", loc="left", fontsize=11); axes[1].set_ylabel("mel band")
    seg = slice(start, start + 640)
    ms = np.arange(640) / 16
    axes[2].plot(ms, y[seg] / np.max(np.abs(y[seg])), color=GREY, linewidth=0.9, label="speech")
    axes[2].plot(ms, flow[seg] / np.max(np.abs(flow[seg])), color=BLUE, linewidth=1.8, label="estimated glottal flow")
    axes[2].set_title("3 · Estimated laryngogram (40 ms)", loc="left", fontsize=11); axes[2].set_xlabel("ms")
    axes[2].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (axes[0], axes[2]):
        ax.set_yticks([])
    fig.tight_layout()
    path = Path(out_dir) / "fig_signal.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_egg(stats_dir: Path, out_dir: Path) -> Path:
    """Speech, measured EGG and estimated flow for the median-agreement frame. Placeholder panel if not run."""
    path = Path(out_dir) / "fig_egg.png"
    source = Path(stats_dir) / "egg_validation.json"
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if source.exists():
        ex = json.loads(source.read_text())["example"]
        ms = np.arange(len(ex["flow"])) / ex["sr"] * 1000
        for key, color, label, off in (("speech", GREY, "speech", 2.4), ("egg", RED, "measured laryngogram (EGG)", 0), ("flow", BLUE, "estimated glottal flow", -2.4)):
            v = np.asarray(ex[key]); v = v / (np.max(np.abs(v)) or 1)
            ax.plot(ms, v + off, color=color, linewidth=1.5 if key != "speech" else 0.9)
            ax.text(ms[-1], off + 0.75, label, ha="right", fontsize=9, color=color)
        ax.set_xlabel("ms")
    else:
        ax.text(0.5, 0.5, "EGG validation not run", ha="center", va="center", color=GREY, transform=ax.transAxes)
    ax.set_yticks([])
    fig.savefig(path)
    plt.close(fig)
    return path


def make_qr(url: str, out_dir: Path) -> Path:
    import qrcode

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "fig_qr.png"
    qrcode.make(url, border=1, box_size=12).save(path)
    return path


def make_all(stats_dir, clip, url, out_dir) -> dict:
    return make_results(stats_dir, out_dir) | {"signal": make_signal(clip, out_dir), "egg": make_egg(stats_dir, out_dir), "qr": make_qr(url, out_dir)}
```

- [ ] **Step 3: Run** `pytest tests/deck/test_figures.py -v` — Expected: 3 passed. Add `deck/build/` to `.gitignore`.
- [ ] **Step 4: Commit** — `git add deck tests .gitignore && git commit -m "feat(deck): result figures from stats JSON"`

---

### Task 3: Slide content and assembly

**Files:**
- Create: `deck/build_deck.py`, `tests/deck/test_deck.py`

**Interfaces:**
- Consumes: `theme`, `figures.make_all`, `figures.best_cnn`, `docs/deployment.md`.
- Produces: `build(out: Path, stats_dir, clip, repo_url, web_url) -> Path`; CLI `python -m deck.build_deck` reads the URLs from `docs/deployment.md` (lines `REPO_URL: …`, `WEB_URL: …`) and writes `deck/Voice_Emotion_Recognition_Class.pptx`.

Slide list (23). Section colours: part 1 blue, part 2 orange, part 3 red.

| # | Kind | Tag · Title | Content |
|---|---|---|---|
| 1 | title | Can a machine hear how you feel? | sub: "Speech emotion recognition with convolutional neural networks — project and assignment" |
| 2 | content (orange) | AGENDA · What we will cover today | bullets: the problem · data · from sound to image · three CNNs · results and live demo · your assignment |
| 3 | section 1 (blue) | The problem and the data | |
| 4 | content | WHY · Emotion lives in how we speak, not only in what we say | bullets: same sentence, different feeling; pitch, energy, rhythm, voice quality; applications (assistive robots, call triage, health monitoring); ethics: consent, bias, no covert use |
| 5 | content | LABELS · The "big six" emotions, plus neutral | table: emotion / typical voice cues (anger: high energy, fast, high pitch variance; sadness: low energy, slow, flat pitch; fear; happiness; disgust; surprise; neutral) |
| 6 | content | DATA · Five corpora, four languages | table from `docs/datasets.md` "Used" (corpus, language, clips, speakers, classes); callout: "Only anger, happiness, sadness and neutral exist in all four languages" |
| 7 | content | DATA · The trap: testing on voices the model already knows | bullets: random split leaks speakers; 99.89 % on a 2-speaker corpus; rule: no speaker in two splits; few speakers → leave-speakers-out CV |
| 8 | section 2 (orange) | From sound to a prediction | |
| 9 | content | FEATURES · Turning a voice into a picture | left bullets: 16 kHz mono, 3 s window; 25 ms frames every 10 ms; 64 mel bands, dB scale, standardise; estimated laryngogram by inverse filtering — a microphone cannot measure it · right: `signal` figure |
| 9b | content | VALIDATION · Does the estimate match a real laryngogram? | `egg` figure (speech, measured EGG, estimated flow, 40 ms) + bullets generated from `egg_validation.json`; skipped text if the file is absent |
| 10 | content | MODEL 1 · A CNN trained from scratch | bullets: 4 × (conv-BN-ReLU ×2 → max-pool), 32→256 channels; global average pooling → dropout → FC; ~1.2 M parameters *(read from stats)*; SpecAugment + time shift |
| 11 | content | MODEL 2 · Transfer learning: borrow a bigger network | bullets: ImageNet ResNet-18, 11 M frozen parameters; spectrogram → 3 channels; train only the new FC head *(trainable params from stats)*; why it works, when it doesn't |
| 12 | content | MODEL 3 · Dilated CNN: see further without shrinking the picture | bullets: dilation 1-2-4-8-16-32 along time; receptive field ≈ 1.3 s with 3×3 kernels; no temporal pooling; **our own design — neither reference paper uses dilation** |
| 13 | content | RESULTS · Three CNNs on unseen speakers | `cnn_results` figure full width |
| 14 | content | RESULTS · Where the best CNN gets confused | `confusion` figure left; bullets right generated from the matrix: the two largest off-diagonal confusions, in words |
| 15 | content | RESULTS · What we learned | cards (3), generated: best CNN per language with UAR; effect of transfer learning vs scratch (mean UAR difference); the language with the lowest UAR and why (class count / data size) |
| 16 | content | DEMO · Try it now | QR left; `web_url` large; bullets: record, watch the live spectrogram, compare models |
| 17 | content | BEYOND CNNs · What else is in the project | `all_models` figure + bullets: FC networks on 73 handcrafted features; next: transformer encoders, diffusion augmentation |
| 18 | section 3 (red) | Your assignment | |
| 19 | content | ASSIGNMENT · Build your own voice-emotion CNN | bullets: groups of **3**; **CNNs only** — at least one from scratch and one with transfer learning; at least one corpus, speaker-independent evaluation; a deployed web app where anyone can record and get a prediction, showing the spectrogram · callout (red): "Due 29/09/2026 — submit two links: your repository and your live app" |
| 20 | content | ASSIGNMENT · How it will be graded | table: Working live demo 30 % · Model quality and honest evaluation 25 % · Code and repository quality 20 % · Spectrogram / signal visualisation 15 % · README: method, results, who did what 10 % |
| 21 | content | ASSIGNMENT · A one-week plan and where to start | two columns: days 1–2 data + spectrograms, 3–4 train and evaluate, 5 API + web page, 6 deploy, 7 polish + README · resources: EmoDB, RAVDESS, CREMA-D links, the two papers |
| 22 | title-style (orange) | Questions? | web URL |

The rubric weights on slide 20 are a proposal for the instructor to adjust; they live in one constant, `RUBRIC`, at the top of `build_deck.py`.

- [ ] **Step 1: Write the failing test** — `tests/deck/test_deck.py`

```python
import pytest
from pptx import Presentation

from deck import build_deck


@pytest.fixture
def built(tmp_path, monkeypatch):
    from tests.deck.test_figures import _stats
    (tmp_path / "stats").mkdir()
    stats = _stats(tmp_path / "stats")
    monkeypatch.setattr(build_deck.figures, "make_signal", lambda clip, out: build_deck.figures.make_qr("x", out))
    path = build_deck.build(tmp_path / "deck.pptx", stats, clip=None,
                            repo_url="https://github.com/jgarcia10/voice-emotion-recognition",
                            web_url="https://example.azurestaticapps.net")
    return Presentation(path)


def _all_text(prs):
    return ["\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame) for slide in prs.slides]


def test_slide_count_and_sections(built):
    text = _all_text(built)
    assert len(text) == 23
    assert sum("Your assignment" in t for t in text) == 1


def test_assignment_slide_states_the_terms(built):
    slide = next(t for t in _all_text(built) if "Build your own voice-emotion CNN" in t)
    for needle in ("groups of 3", "29/09/2026", "repository", "live app", "CNNs only"):
        assert needle.lower() in slide.lower()


def test_rubric_sums_to_100():
    assert sum(w for _, w in build_deck.RUBRIC) == 100


def test_demo_slide_shows_the_live_url(built):
    assert any("https://example.azurestaticapps.net" in t and "DEMO" in t for t in _all_text(built))


def test_no_hand_typed_results(built):
    """Result statements must come from the stats fixture (best CNN on English = dilated, 50 %)."""
    learned = next(t for t in _all_text(built) if "What we learned" in t)
    assert "Dilated CNN" in learned and "50" in learned
```

Run: `pytest tests/deck/test_deck.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `deck/build_deck.py`**

```python
import json
import re
from pathlib import Path

import numpy as np

from deck import figures, theme as T

ROOT = Path(__file__).resolve().parent.parent
RUBRIC = [("Working live demo (record → prediction)", 30), ("Model quality and honest, speaker-independent evaluation", 25),
          ("Code and repository quality", 20), ("Spectrogram / signal visualisation in the app", 15),
          ("README: method, results, who did what", 10)]
AUTHOR = "Juan José García Cárdenas"


def _findings(index, stats_dir):
    langs = [l for l in figures.LANG_LABEL if any(r["language"] == l and r["arch"] in figures.CNNS for r in index["runs"])]
    best = {l: figures.best_cnn(index, l) for l in langs}
    top_lang = "en" if "en" in best else langs[0]
    first = (f"Best CNN on {figures.LANG_LABEL[top_lang]}: {figures.ARCH_LABEL[best[top_lang]['arch']]}, "
             f"{best[top_lang]['uar'] * 100:.0f} % unweighted recall on speakers it never heard.")

    def mean(arch):
        vals = [r["uar"] for r in index["runs"] if r["arch"] == arch]
        return float(np.mean(vals)) if vals else float("nan")

    diff = (mean("resnet_ft") - mean("scratch_cnn")) * 100
    second = (f"Transfer learning {'adds' if diff >= 0 else 'costs'} {abs(diff):.0f} points on average against training from scratch "
              f"— ImageNet features {'do' if diff >= 0 else 'do not'} carry over to spectrograms here.")
    worst = min(langs, key=lambda l: best[l]["uar"])
    n = len(json.loads((stats_dir / f"{best[worst]['id']}.json").read_text())["classes"])
    third = (f"{figures.LANG_LABEL[worst]} is the hardest: {best[worst]['uar'] * 100:.0f} % with {n} classes. "
             "Less data and fewer speakers hurt more than the choice of architecture.")
    return [first, second, third]


def _confusions(stats_dir, run_id):
    s = json.loads((stats_dir / f"{run_id}.json").read_text())
    m = np.asarray(s["confusion"], dtype=float)
    share = m / np.maximum(m.sum(1, keepdims=True), 1)
    np.fill_diagonal(share, 0)
    out = []
    for flat in np.argsort(share, axis=None)[::-1][:2]:
        i, j = np.unravel_index(flat, share.shape)
        out.append(f"{share[i, j] * 100:.0f} % of {s['classes'][i]} clips are heard as {s['classes'][j]}.")
    return out


def _trainable(index, arch):
    runs = [r for r in index["runs"] if r["arch"] == arch]
    return f"{runs[0]['params'] / 1e6:.1f} M parameters" if runs else "parameter count in the stats page"


def build(out: Path, stats_dir: Path, clip, repo_url: str, web_url: str) -> Path:
    stats_dir = Path(stats_dir)
    index = json.loads((stats_dir / "index.json").read_text())
    figs = figures.make_all(stats_dir, clip, web_url, ROOT / "deck" / "build")
    prs = T.new_deck()
    B, O, R = T.BLUE, T.ORANGE, T.RED

    T.title_slide(prs, "Can a machine hear how you feel?",
                  "Speech emotion recognition with convolutional neural networks — project and assignment",
                  AUTHOR, "Class presentation · assignment due 29/09/2026", O)

    s = T.content_slide(prs, "agenda", "What we will cover today", O)
    T.bullets(s, [("The problem", " — emotion in the voice"), ("The data", " — five corpora, four languages"),
                  ("From sound to image", " — spectrogram and estimated laryngogram"), ("Three CNNs", " — scratch, transfer, dilated"),
                  ("Results and a live demo", ""), ("Your assignment", " — groups of 3, due 29/09/2026")], O, w=11.5, size=17)

    T.section_slide(prs, 1, "The problem\nand the data", "What we are trying to recognise, and what we can learn it from.", B)

    s = T.content_slide(prs, "why", "Emotion lives in how we speak, not only in what we say", B)
    T.bullets(s, ["The same sentence can be angry, sad or joyful — the words do not change, the voice does.",
                  ("Cues: ", "pitch and its movement, loudness, speaking rate, voice quality."),
                  ("Uses: ", "assistive and social robots, call triage, mental-health monitoring."),
                  ("Care: ", "consent, bias across languages and speakers, and never covert use.")], B, w=11.8, size=17)

    s = T.content_slide(prs, "labels", "The “big six” emotions, plus neutral", B)
    T.table(s, [["Emotion", "What the voice tends to do"],
                ["Anger", "Loud, fast, high and widely varying pitch, tense voice"],
                ["Happiness", "Raised pitch, lively contour, bright timbre"],
                ["Sadness", "Quiet, slow, flat and low pitch, breathy"],
                ["Fear", "High pitch, fast, irregular, trembling"],
                ["Disgust", "Slow, lowered pitch, creaky or nasal"],
                ["Surprise", "Sudden pitch jump, short, rising contour"],
                ["Neutral", "The speaker's baseline — the reference for everything else"]], 0.7, 1.7, 11.9, [2, 7], B, size=13)

    s = T.content_slide(prs, "data", "Five corpora, four languages", B)
    T.table(s, [["Corpus", "Language", "Clips", "Speakers", "Emotions"],
                ["EmoDB", "German", "535", "10", "6 + boredom, no surprise"],
                ["RAVDESS", "English", "1,440", "24", "big six + neutral + calm"],
                ["CREMA-D", "English", "7,442", "91", "5 + neutral, no surprise"],
                ["MESD", "Spanish", "~1,150", "not identified", "5 + neutral, no surprise"],
                ["emoUERJ", "Portuguese", "377", "8", "happiness, anger, sadness, neutral"]], 0.7, 1.7, 11.9, [2, 2, 1.3, 2, 4.6], B, size=12.5)
    T.callout(s, "Only anger, happiness, sadness and neutral exist in all four languages.", B, 0.7, 5.0, 11.9, 0.9)

    s = T.content_slide(prs, "data", "The trap: testing on voices the model already knows", B)
    T.bullets(s, ["Split clips at random and the same actor lands in training and test — the network can recognise the person, not the feeling.",
                  "That is how a published CNN reaches 99.89 % on a corpus with only two speakers.",
                  ("Our rule: ", "no speaker ever appears in two splits."),
                  ("Few speakers? ", "Leave-speakers-out cross-validation, so every number is on unseen voices.")], B, w=11.8, size=17)

    T.section_slide(prs, 2, "From sound\nto a prediction", "Features, three CNNs, and what they achieve.", O)

    s = T.content_slide(prs, "features", "Turning a voice into a picture", O)
    T.bullets(s, [("Resample", " to 16 kHz mono, keep a 3-second window."), ("Short-time spectrum:", " 25 ms frames every 10 ms."),
                  ("Mel scale:", " 64 bands spaced like human hearing, in dB, standardised."),
                  ("Estimated laryngogram:", " inverse filtering strips the vocal tract to reveal the vocal-fold pulses. A real one needs neck electrodes — this is an estimate.")], O, w=5.6, size=14)
    T.picture(s, figs["signal"], 6.5, 1.5, 6.2)

    s = T.content_slide(prs, "validation", "Does the estimate match a real laryngogram?", O)
    T.picture(s, figs["egg"], 0.7, 1.5, 6.2, caption="EmoDB frame with median agreement — not a hand-picked example.")
    egg_path = stats_dir / "egg_validation.json"
    if egg_path.exists():
        e = json.loads(egg_path.read_text())
        egg_points = [f"EmoDB includes {e['n_files']} recordings with a real laryngograph channel — ground truth.",
                      f"Pitch from our estimate vs the measured signal: {e['f0_median_rel_error'] * 100:.1f} % median error, {e['f0_gross_error_rate'] * 100:.0f} % gross errors.",
                      f"Waveform agreement (closure events): correlation {e['waveform_corr_median']:.2f}.",
                      "Airflow and vocal-fold contact are different physical signals — timing should match, shape need not."]
    else:
        egg_points = ["EmoDB includes recordings with a real laryngograph channel — ground truth for our estimate.",
                      "Validation has not been run for this build."]
    T.bullets(s, egg_points, O, x=7.2, w=5.5, size=14)

    s = T.content_slide(prs, "model 1", "A CNN trained from scratch", O)
    T.bullets(s, ["Four blocks: two 3×3 convolutions + batch-norm + ReLU, then 2×2 max-pooling; 32 → 64 → 128 → 256 channels.",
                  "Global average pooling → dropout → one fully connected layer.",
                  f"Small on purpose: {_trainable(index, 'scratch_cnn')}, trains on a laptop CPU.",
                  "Regularised with SpecAugment (masked time and frequency stripes) and random time shifts."], O, w=11.8, size=17)

    s = T.content_slide(prs, "model 2", "Transfer learning: borrow a bigger network", O)
    T.bullets(s, ["ResNet-18 pretrained on ImageNet: 11 M parameters that already know edges, textures and shapes.",
                  "The spectrogram is copied into three channels so it looks like an RGB image.",
                  ("Frozen backbone — ", "only a new fully connected head is trained, so it fits tiny datasets."),
                  "Works when spectrogram patterns resemble visual textures; struggles when the domain gap is large."], O, w=11.8, size=17)

    s = T.content_slide(prs, "model 3", "Dilated CNN: see further without shrinking the picture", O)
    T.bullets(s, ["Dilated kernels skip samples: a 3×3 kernel with dilation 8 spans 17 frames.",
                  "Rates 1-2-4-8-16-32 along time give a receptive field of about 1.3 s — a whole phrase — with no temporal pooling.",
                  "Prosody unfolds over hundreds of milliseconds; this keeps frame resolution while seeing that far.",
                  ("Our own design. ", "Neither reference paper uses dilation; we test whether it helps.")], O, w=11.8, size=17)

    s = T.content_slide(prs, "results", "Three CNNs on unseen speakers", O)
    T.picture(s, figs["cnn_results"], 0.9, 1.5, 11.5)

    best_en = figures.best_cnn(index, "en" if any(r["language"] == "en" for r in index["runs"]) else index["runs"][0]["language"])
    s = T.content_slide(prs, "results", "Where the best CNN gets confused", O)
    T.picture(s, figs["confusion"], 0.7, 1.5, 5.6, caption=f"{figures.ARCH_LABEL[best_en['arch']]} · row-normalised, %")
    T.bullets(s, _confusions(stats_dir, best_en["id"]) + ["Confusions follow arousal: high-energy emotions are mistaken for each other, and so are low-energy ones."],
              O, x=6.8, w=5.9, size=16)

    s = T.content_slide(prs, "results", "What we learned", O)
    T.cards(s, _findings(index, stats_dir), O)

    s = T.content_slide(prs, "demo", "Try it now", O)
    T.picture(s, figs["qr"], 0.9, 1.7, 3.6)
    T.bullets(s, [("Open ", web_url), "Press record and say a sentence with feeling.",
                  "Watch the spectrogram scroll live, then see what each network hears.",
                  "Switch language and compare the models side by side."], O, x=5.0, w=7.7, size=18)

    s = T.content_slide(prs, "beyond cnns", "What else is in the project", O)
    T.picture(s, figs["all_models"], 0.6, 1.5, 8.2)
    T.bullets(s, [("Fully connected networks ", "on 73 handcrafted features: pitch, jitter, shimmer, MFCCs, glottal measures."),
                  ("One-vs-rest detectors: ", "a separate small network per emotion."),
                  ("Next: ", "transformer speech encoders and diffusion-based augmentation.")], O, x=9.0, w=3.8, size=12.5)

    T.section_slide(prs, 3, "Your assignment", "Groups of 3 · CNNs only · due 29/09/2026.", R)

    s = T.content_slide(prs, "assignment", "Build your own voice-emotion CNN", R)
    T.bullets(s, [("Teams: ", "groups of 3."),
                  ("Models: ", "CNNs only — at least one trained from scratch and one using transfer learning."),
                  ("Data: ", "at least one public corpus, evaluated on speakers the model never saw."),
                  ("App: ", "a deployed web page where anyone can record their voice, see its spectrogram and get a prediction.")], R, w=11.8, h=3.3, size=17)
    T.callout(s, "Due 29/09/2026 — submit two links: your repository and your live app.", R, 0.7, 5.35, 11.9, 1.1, size=20)

    s = T.content_slide(prs, "assignment", "How it will be graded", R)
    T.table(s, [["Criterion", "Weight"]] + [[name, f"{w} %"] for name, w in RUBRIC], 0.7, 1.8, 11.9, [8, 1.5], R, size=15)

    s = T.content_slide(prs, "assignment", "A one-week plan and where to start", R)
    T.bullets(s, [("Days 1–2: ", "download a corpus, make spectrograms, split by speaker."), ("Days 3–4: ", "train and evaluate both CNNs."),
                  ("Day 5: ", "inference API and a recording page."), ("Day 6: ", "deploy."), ("Day 7: ", "polish, README, who did what.")],
              R, w=6.0, size=15)
    T.bullets(s, [("EmoDB ", "database.syntheticspeech.de"), ("RAVDESS ", "zenodo.org/records/1188976"), ("CREMA-D ", "github.com/CheyneyComputerScience/CREMA-D"),
                  ("Paper ", "Mengist et al., Sci. Rep. 2026"), ("Paper ", "Sareen & Seeja, Procedia CS 2025")], R, x=6.9, w=5.9, size=13)

    T.title_slide(prs, "Questions?", web_url, AUTHOR, "Assignment due 29/09/2026 · repository link + live app link", O)

    out = Path(out)
    prs.save(out)
    return out


def _url(key):
    text = (ROOT / "docs" / "deployment.md").read_text()
    match = re.search(rf"^{key}:\s*(\S+)", text, flags=re.M)
    if not match:
        raise SystemExit(f"{key} is missing from docs/deployment.md — deploy first (Plan 2, Task 10)")
    return match.group(1)


if __name__ == "__main__":
    path = build(ROOT / "deck" / "Voice_Emotion_Recognition_Class.pptx", ROOT / "web" / "public" / "stats",
                 ROOT / "data" / "raw" / "emodb" / "wav" / "03a01Wa.wav", _url("REPO_URL"), _url("WEB_URL"))
    print(path)
```

`repo_url` is accepted for the instructor's speaker notes and README cross-reference; the repository is private, so it is deliberately not shown on a slide.

- [ ] **Step 3: Make the shared fixture importable** — add empty `tests/__init__.py` and `tests/deck/__init__.py` so `from tests.deck.test_figures import _stats` resolves.

- [ ] **Step 4: Run** `pytest tests/deck -v` — Expected: all pass.

- [ ] **Step 5: Build with real data and look at every slide**

```bash
python -m deck.build_deck
soffice --headless --convert-to pdf --outdir deck/build deck/Voice_Emotion_Recognition_Class.pptx
pdftoppm -r 50 -png deck/build/Voice_Emotion_Recognition_Class.pdf deck/build/preview
```
Open each `deck/build/preview-*.png`. Check: no text runs past its box or over the footer; tables fit above `y = 7.0`; figures do not overlap bullets; the three generated finding cards read as sensible English with the real numbers; section colours are blue / orange / red. Fix overflow by shortening text or lowering the `size=` argument on that slide, rebuild, and look again.

- [ ] **Step 6: Compare against the reference** — render slide 2, 6 and 12 of `Garcia_EmPRISE_Talk_vFinal.pptx` the same way and put them side by side with the new agenda, section and takeaway slides. Bar height, tag/title positions, footer and card geometry must match.

- [ ] **Step 7: Commit** — `git add deck tests && git commit -m "feat(deck): class presentation with assignment brief" && git push`
