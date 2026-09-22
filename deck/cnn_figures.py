"""Drawn figures for the "How a CNN sees" deck section, plus a few data-driven
illustrations reused on existing slides. Every figure is produced with matplotlib
patches directly (no source images pasted in), 200 dpi, white background, deck palette.

Reuses `deck.figures` for the palette constants, rcParams (Verdana/DejaVu fallback,
scoped font-manager logger) and label dictionaries.
"""
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle, Wedge

from deck.figures import ARCH_LABEL, BLUE, GREY, LANG_LABEL, LIGHT, ORANGE, RED  # noqa: F401  (rcParams side effect)

ROOT = Path(__file__).resolve().parent.parent

CELL_GREY = "#EEEEEE"
DUMOULIN_NOTE = "Redrawn after Dumoulin & Visin 2016 (arXiv:1603.07285)"
EMODB_WAV = ROOT / "data" / "raw" / "emodb" / "wav"
MANIFEST = ROOT / "data" / "manifest.csv"

EMOTION_COLORS = {
    "anger": "#f43f5e", "disgust": "#84cc16", "fear": "#a855f7", "happiness": "#fbbf24",
    "sadness": "#3b82f6", "surprise": "#22d3ee", "neutral": "#cbd5e1",
}
EMOTION_GLYPHS = {
    "anger": "!", "disgust": "~", "fear": "?", "happiness": "☺",
    "sadness": "↓", "surprise": "★", "neutral": "—",
}


def _save(fig, path):
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _footnote(fig, text=DUMOULIN_NOTE):
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=9, color=GREY, style="italic")


def _text_color(hex_color):
    """White text on dark chips, dark grey text on light chips (contrast by luminance)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return "#2A2A2A" if luma > 165 else "white"


# ---------------------------------------------------------------------------
# 1. conv
# ---------------------------------------------------------------------------

def _draw_grid(ax, x0, y0, n, values=None, cell=1.0, fill=CELL_GREY, edge=GREY, fontsize=9, text_color="#333333"):
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((x0 + c * cell, y0 + (n - 1 - r) * cell), cell, cell,
                                    facecolor=fill, edgecolor=edge, linewidth=0.7))
            if values is not None:
                ax.text(x0 + c * cell + cell / 2, y0 + (n - 1 - r) * cell + cell / 2, str(values[r, c]),
                        ha="center", va="center", fontsize=fontsize, color=text_color)


def fig_conv(out_dir) -> Path:
    out_dir = Path(out_dir)
    rng = np.random.default_rng(7)
    inp = rng.integers(0, 10, size=(7, 7))

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(-0.5, 17); ax.set_ylim(-1.6, 7.5); ax.axis("off")

    _draw_grid(ax, 0, 0, 7, values=inp)
    # 3x3 filter highlighted in ORANGE over the top-left patch
    ax.add_patch(Rectangle((0, 4), 3, 3, facecolor="none", edgecolor=ORANGE, linewidth=3.2))
    ax.text(1.5, 7.35, "3×3 filter", ha="center", fontsize=10.5, color=ORANGE, fontweight="bold")

    # arrow from input to output
    ax.annotate("", xy=(10.6, 3.5), xytext=(7.5, 3.5),
                arrowprops=dict(arrowstyle="-|>", color=GREY, linewidth=2))
    ax.text(9.05, 4.0, "conv", ha="center", fontsize=10.5, color=GREY)

    out = rng.integers(0, 10, size=(5, 5))
    _draw_grid(ax, 11, 1, 5, values=out)
    ax.add_patch(Rectangle((11, 5), 1, 1, facecolor="none", edgecolor=BLUE, linewidth=3.2))
    ax.text(11.5, 6.9, "output", ha="center", fontsize=10.5, color=BLUE, fontweight="bold")

    ax.text(8.25, -1.2, "output = Σ (patch × filter) + bias — the same 9 weights everywhere",
            ha="center", va="center", fontsize=12, color="#222222")

    path = out_dir / "fig_conv.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 2. padding_stride
# ---------------------------------------------------------------------------

def _padding_panel(ax, w, f, s, p, title):
    rng = np.random.default_rng(3)
    n = w + 2 * p
    vals = rng.integers(0, 10, size=(n, n))
    for r in range(n):
        for c in range(n):
            is_pad = r < p or r >= p + w or c < p or c >= p + w
            if is_pad:
                ax.add_patch(Rectangle((c, n - 1 - r), 1, 1, facecolor="white", edgecolor=GREY,
                                        linewidth=1.0, linestyle=(0, (3, 2))))
            else:
                ax.add_patch(Rectangle((c, n - 1 - r), 1, 1, facecolor=CELL_GREY, edgecolor=GREY, linewidth=0.7))
                ax.text(c + 0.5, n - 1 - r + 0.5, str(vals[r, c]), ha="center", va="center",
                        fontsize=9, color="#333333")
    # two filter footprints stride S apart, to show the hop
    ax.add_patch(Rectangle((p, n - 1 - p - f + 1), f, f, facecolor="none", edgecolor=ORANGE, linewidth=2.6))
    if p + s + f <= n:
        ax.add_patch(Rectangle((p + s, n - 1 - p - f + 1), f, f, facecolor="none", edgecolor=BLUE,
                                linewidth=2.2, linestyle=(0, (2, 2))))
    o = (w - f + 2 * p) // s + 1
    ax.set_title(f"{title}\n(W − F + 2P)/S + 1 = ({w} − {f} + 2·{p})/{s} + 1 = {o}",
                 fontsize=11, color="#222222")
    ax.set_xlim(-0.4, n + 0.4); ax.set_ylim(-0.4, n + 0.4); ax.set_aspect("equal"); ax.axis("off")


def fig_padding_stride(out_dir) -> Path:
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2))
    _padding_panel(axes[0], w=7, f=3, s=1, p=0, title="No padding, stride 1: 7×7 → 5×5")
    _padding_panel(axes[1], w=7, f=3, s=2, p=1, title="Same padding, stride 2: 7×7 → 4×4")
    fig.text(0.5, 0.075, "dashed border = zero padding · orange/blue boxes = filter footprint, one stride apart",
              ha="center", fontsize=9.5, color=GREY)
    _footnote(fig)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    path = out_dir / "fig_padding_stride.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 3. depth
# ---------------------------------------------------------------------------

def _de_scratch_cnn_n_classes(default=7):
    """Read the German scratch_cnn run's class count from the generated stats index, so the
    figure's final block stays in sync with the deployed model. Falls back to 7 (the full
    EmoDB label set) if the stats haven't been generated yet."""
    index_path = ROOT / "web" / "public" / "stats" / "index.json"
    if not index_path.exists():
        return default
    data = json.loads(index_path.read_text())
    for run in data.get("runs", []):
        if run.get("language") == "de" and run.get("arch") == "scratch_cnn":
            return run["n_classes"]
    return default


def fig_depth(out_dir) -> Path:
    from ser.models.scratch_cnn import ScratchCNN

    width = inspect.signature(ScratchCNN).parameters["width"].default
    n_classes = _de_scratch_cnn_n_classes()
    channels = [width, width * 2, width * 4, width * 8]
    spatial = [(64, 301), (32, 150), (16, 75), (8, 37), (4, 18)]

    out_dir = Path(out_dir)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")

    cmin, cmax = min(channels), max(channels)
    x = 0.0
    centers = []

    def block(x, w, h, label, color, text_color="white"):
        ax.add_patch(FancyBboxPatch((x, 2.4 - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                     facecolor=color, edgecolor="none"))
        ax.text(x + w / 2, 2.4, label, ha="center", va="center", fontsize=9.5, color=text_color, linespacing=1.4)
        return x + w

    def _arrow(x, gap=0.9):
        ax.annotate("", xy=(x + gap, 2.4), xytext=(x, 2.4),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, linewidth=1.6))
        return x + gap

    x = block(x, 1.6, 1.6, "input\n1×64×301", GREY)
    centers.append(x)
    for c, (h_sp, w_sp) in zip(channels, spatial[1:]):
        x = _arrow(x)
        h = 1.0 + 2.6 * (c - cmin) / (cmax - cmin)
        x = block(x, 1.7, h, f"{c}×{h_sp}×{w_sp}", BLUE)
        centers.append(x)

    x = _arrow(x)
    x = block(x, 1.2, 1.2, "GAP", ORANGE)
    x = _arrow(x)
    x = block(x, 1.3, 1.2, "FC", ORANGE)
    x = _arrow(x)
    x = block(x, 1.6, 1.2, f"{n_classes} classes", RED)

    mid = (centers[0] + centers[-1]) / 2
    ax.text(mid, 4.3, "conv-BN-ReLU ×2 + max-pool", ha="center", fontsize=11, color="#222222",
            fontweight="bold")
    ax.set_xlim(-0.3, x + 0.3); ax.set_ylim(0, 4.8)

    path = out_dir / "fig_depth.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 4. receptive_field
# ---------------------------------------------------------------------------

def receptive_fields(rates):
    """Cumulative receptive field (in frames) after stacking dilated 3x3-style blocks
    with the given dilation rates: rf_0 = 1, rf_i = rf_{i-1} + 2*rate_i."""
    rf = 1
    out = []
    for d in rates:
        rf = rf + 2 * d
        out.append(rf)
    return out


def _dilation_taps(ax, dilation, color):
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 4.5); ax.set_aspect("equal"); ax.axis("off")
    span = 2 * dilation
    for gx in range(0, span + 1):
        for gy in range(0, span + 1):
            ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, facecolor="none", edgecolor="#DDDDDD",
                                    linewidth=0.6, linestyle=(0, (2, 2))))
    for tx in (0, dilation, span):
        for ty in (0, dilation, span):
            ax.add_patch(Circle((tx, ty), 0.22, facecolor=color, edgecolor="none"))
    ax.set_xlim(-0.7, span + 0.7); ax.set_ylim(-0.7, span + 0.7)
    ax.set_title(f"dilation = {dilation}", fontsize=10.5, color="#222222")


def fig_receptive_field(out_dir) -> Path:
    out_dir = Path(out_dir)
    fig = plt.figure(figsize=(12.5, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.4], wspace=0.28)

    left = gs[0].subgridspec(1, 3, wspace=0.15)
    for i, d in enumerate((1, 2, 4)):
        ax = fig.add_subplot(left[0, i])
        _dilation_taps(ax, d, BLUE if i < 2 else ORANGE)
    fig.text(0.24, 0.94, "3×3 kernel taps at increasing dilation", ha="center", fontsize=10.5, color="#222222")

    ax2 = fig.add_subplot(gs[1])
    rates = [1, 2, 4, 8, 16, 32]
    rf = receptive_fields(rates)
    x = np.arange(len(rates))
    ax2.bar(x, rf, color=BLUE, width=0.6)
    for xi, r in zip(x, rf):
        ax2.text(xi, r + 2, str(r), ha="center", fontsize=10, color="#222222")
    ax2.set_xticks(x, [f"d={d}" for d in rates])
    ax2.set_ylabel("receptive field (frames)")
    ax2.set_title("Receptive field after each dilated block", fontsize=11, loc="left", color="#222222")
    seconds = rf[-1] * 0.01
    ax2.annotate(f"{rf[-1]} frames ≈ {seconds:.2f} s", xy=(x[-1] - 0.15, rf[-1] - 4),
                 xytext=(x[-1] - 2.7, rf[-1] - 28), fontsize=10.5, color=ORANGE,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, shrinkA=2, shrinkB=4))
    ax2.set_ylim(0, max(rf) * 1.2)

    _footnote(fig)
    path = out_dir / "fig_receptive_field.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 5 & 6: EmoDB clip helpers
# ---------------------------------------------------------------------------

def find_emotion_pair(wav_dir=EMODB_WAV):
    """Return (anger_path, sadness_path) for the same EmoDB speaker+sentence.

    Filename layout: chars 0-1 speaker, 2-4 sentence, 5 emotion letter
    (W = anger/Wut, T = sadness/Traurigkeit). Prefers 03a01 if both letters exist
    for it, otherwise the first matching pair in sorted order.
    """
    wav_dir = Path(wav_dir)
    by_key = {}
    for p in sorted(wav_dir.glob("*.wav")):
        name = p.name
        speaker, sentence, emo = name[0:2], name[2:5], name[5]
        by_key.setdefault((speaker, sentence), {})[emo] = p

    preferred = ("03", "a01")
    if preferred in by_key and {"W", "T"} <= by_key[preferred].keys():
        pair = by_key[preferred]
        return pair["W"], pair["T"]
    for key in sorted(by_key):
        pair = by_key[key]
        if {"W", "T"} <= pair.keys():
            return pair["W"], pair["T"]
    raise FileNotFoundError(f"no anger/sadness pair found under {wav_dir}")


def fig_spectrogram_patches(out_dir) -> Path:
    from ser.features import load_audio, log_mel

    out_dir = Path(out_dir)
    anger_path, _ = find_emotion_pair()
    y = load_audio(anger_path)
    mel = log_mel(y, fixed=False)
    dur = len(y) / 16000
    n_frames = mel.shape[1]

    # data-driven onset: frame of maximum short-time energy, searched only in the last
    # quarter of the clip (t >= 0.75*dur) -- strictly after the formant box's right edge
    # (0.7*dur), so the two boxes cannot overlap in x however the box is nudged
    hop = len(y) / n_frames
    energy = np.array([np.sum(y[int(i * hop):int(i * hop) + int(hop) + 1] ** 2) for i in range(n_frames)])
    late = np.flatnonzero(np.arange(n_frames) / n_frames * dur >= 0.75 * dur)
    search = late if len(late) else np.arange(n_frames)
    onset_frame = int(search[np.argmax(energy[search])])
    onset_t = onset_frame / n_frames * dur

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", extent=[0, dur, 0, 64])
    ax.set_xlabel("time (s)"); ax.set_ylabel("mel band")

    onset_x0 = min(max(onset_t - 0.02 * dur, 0.75 * dur), dur - 0.15 * dur)
    boxes = [
        (dict(x=0.05 * dur, y=2, w=0.35 * dur, h=14), ORANGE, "harmonics (horizontal stripes)", (0.02, 20)),
        (dict(x=0.4 * dur, y=24, w=0.3 * dur, h=18), BLUE, "formant movement", (0.42 * dur, 46)),
        (dict(x=onset_x0, y=48, w=0.15 * dur, h=15), RED, "energy burst / onset", (onset_x0, 67)),
    ]
    for rect, color, label, (tx, ty) in boxes:
        box_top_center = (rect["x"] + rect["w"] / 2, rect["y"] + rect["h"])
        ax.plot([tx, box_top_center[0]], [ty, box_top_center[1]], color=color, linewidth=1.1, zorder=2)
        ax.add_patch(Rectangle((rect["x"], rect["y"]), rect["w"], rect["h"], facecolor="none",
                                edgecolor=color, linewidth=2.4, zorder=3))
        ax.text(tx, ty, label, fontsize=10.5, color=color, fontweight="bold", zorder=4,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5))

    ax.set_title("the same filters respond wherever the pattern occurs in time", loc="left", fontsize=10.5,
                 color="#222222")
    fig.tight_layout()
    path = out_dir / "fig_spectrogram_patches.png"
    return _save(fig, path)


def fig_emotion_pair(out_dir) -> Path:
    from ser.features import f0_contour, load_audio

    out_dir = Path(out_dir)
    anger_path, sad_path = find_emotion_pair()

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True)
    rows = [("Anger", anger_path, EMOTION_COLORS["anger"]), ("Sadness", sad_path, EMOTION_COLORS["sadness"])]
    for ax, (label, path, color) in zip(axes, rows):
        y = load_audio(path)
        t = np.arange(len(y)) / 16000
        f0, voiced = f0_contour(y)
        tf = np.arange(len(f0)) * (320 / 16000)
        f0v = np.where(voiced, f0, np.nan)

        ax.plot(t, y, color=GREY, linewidth=0.5)
        ax.set_yticks([]); ax.set_ylabel("waveform", fontsize=9.5, color=GREY)
        twin = ax.twinx()
        twin.plot(tf, f0v, color=color, linewidth=2.0)
        twin.set_ylabel("F0 (Hz)", fontsize=9.5, color=color)
        twin.set_ylim(50, 400)

        mean_f0 = float(np.nanmean(f0v)) if np.any(voiced) else float("nan")
        duration = len(y) / 16000
        ax.set_title(f"{label} — F0 mean {mean_f0:.0f} Hz · {duration:.1f} s", loc="left",
                     fontsize=11.5, color=color)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Same speaker, same sentence — anger vs. sadness", fontsize=11, color="#222222")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / "fig_emotion_pair.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 7. leakage
# ---------------------------------------------------------------------------

_SPEAKER_COLORS = ["#008BD2", "#E9500E", "#E4003B", "#32BEF0", "#595959", "#7A3E9D",
                   "#2E8B57", "#B8860B", "#C71585", "#4682B4"]


def _speaker_icon(ax, x, y, color, number, r=0.32):
    ax.add_patch(Circle((x, y + 0.05), r, facecolor=color, edgecolor="white", linewidth=0.8))
    ax.add_patch(Wedge((x, y - r * 1.05), r * 1.05, 0, 180, facecolor=color, edgecolor="white", linewidth=0.8))
    ax.text(x, y + 0.05, str(number), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")


def _speaker_row(ax, y, indices, x0=0.6, dx=0.95):
    for i, idx in enumerate(indices):
        _speaker_icon(ax, x0 + i * dx, y, _SPEAKER_COLORS[idx], idx + 1)


def fig_leakage(out_dir) -> Path:
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))

    # Panel A: random split -- same speakers show up in both train and test
    ax = axes[0]
    order = list(range(10))
    _speaker_row(ax, 3.0, order)
    _speaker_row(ax, 1.6, order[::-1])
    ax.text(0.0, 3.5, "train", ha="left", fontsize=10.5, color="#222222")
    ax.text(0.0, 2.1, "test", ha="left", fontsize=10.5, color="#222222")
    ax.annotate("", xy=(5.0, 0.5), xytext=(5.0, 1.1), arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=2.4))
    ax.text(5.0, 0.05, "the model recognises the voice → 99.9%", ha="center", fontsize=10.5,
            color=RED, fontweight="bold")
    ax.set_title("Random split", fontsize=12, color="#222222")
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.6, 4.0); ax.axis("off")

    # Panel B: speaker split -- test speakers are absent from train
    ax = axes[1]
    _speaker_row(ax, 3.0, list(range(7)))
    _speaker_row(ax, 1.6, list(range(7, 10)), x0=2.45)
    ax.text(0.0, 3.5, "train", ha="left", fontsize=10.5, color="#222222")
    ax.text(0.0, 2.1, "test", ha="left", fontsize=10.5, color="#222222")
    ax.annotate("", xy=(5.0, 0.5), xytext=(5.0, 1.1), arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=2.4))
    ax.text(5.0, 0.05, "unseen voices → ~60%", ha="center", fontsize=10.5, color=BLUE, fontweight="bold")
    ax.set_title("Speaker split", fontsize=12, color="#222222")
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.6, 4.0); ax.axis("off")

    fig.tight_layout()
    path = out_dir / "fig_leakage.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 8. language_chips
# ---------------------------------------------------------------------------

def fig_language_chips(out_dir) -> Path:
    from ser.data.manifest import classes_for, load_manifest, select

    out_dir = Path(out_dir)
    df = load_manifest()
    langs = ["de", "en", "es", "pt"]
    counts = [int((df["language"] == l).sum()) for l in langs]
    classes = [len(classes_for(select(df, l))) for l in langs]
    counts.append(int(len(df)))
    classes.append(len(classes_for(select(df, "multi"))))
    names = [LANG_LABEL[l] for l in langs] + [LANG_LABEL["multi"]]

    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.axis("off")
    w, gap = 2.1, 0.35
    for i, (name, n, k) in enumerate(zip(names, counts, classes)):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.9), w, 1.7, boxstyle="round,pad=0.02,rounding_size=0.22",
                                     facecolor=BLUE, edgecolor="none"))
        ax.text(x + w / 2, 2.05, name, ha="center", va="center", fontsize=11.5, color="white", fontweight="bold")
        ax.text(x + w / 2, 1.4, f"{n:,} clips", ha="center", va="center", fontsize=10.5, color="white")
        ax.text(x + w / 2, 0.55, f"{k} classes", ha="center", va="center", fontsize=9.5, color=GREY)
    ax.set_xlim(-0.3, len(names) * (w + gap)); ax.set_ylim(0, 2.9)
    path = out_dir / "fig_language_chips.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 9. emotion_icons
# ---------------------------------------------------------------------------

def fig_emotion_icons(out_dir) -> Path:
    out_dir = Path(out_dir)
    labels = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]

    fig, ax = plt.subplots(figsize=(12.5, 2.4))
    ax.axis("off")
    w, gap = 1.35, 0.3
    for i, label in enumerate(labels):
        x = i * (w + gap)
        color = EMOTION_COLORS[label]
        ax.add_patch(FancyBboxPatch((x, 0.6), w, w, boxstyle="round,pad=0.02,rounding_size=0.22",
                                     facecolor=color, edgecolor="none"))
        ax.text(x + w / 2, 0.6 + w / 2, EMOTION_GLYPHS[label], ha="center", va="center", fontsize=20,
                color=_text_color(color))
        ax.text(x + w / 2, 0.42, label, ha="center", va="top", fontsize=10.5, color="#222222")
    ax.set_xlim(-0.3, len(labels) * (w + gap)); ax.set_ylim(0, 2.2)
    path = out_dir / "fig_emotion_icons.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 10. speaker_wave
# ---------------------------------------------------------------------------

def _person_pictogram(ax, cx, head_y, scale, color):
    """Flat person glyph -- same style as the `_person_glyph` icons in `fig_team_laptop`:
    a filled circle head above rounded-top shoulders (a wide capsule cut flat at the
    frame bottom), no facial features at all. The capsule is drawn well below y=0 and
    relies on axes clipping to give a flat bottom edge exactly at the frame edge.
    Returns the point at mouth height (head centre) just past the right edge of the head,
    where the sound arcs / wave should start."""
    head_r = 0.9 * scale
    ax.add_patch(Circle((cx, head_y), head_r, facecolor=color, edgecolor="none"))
    shoulder_w = 2.7 * scale
    shoulder_top = head_y - head_r * 0.7
    ax.add_patch(FancyBboxPatch((cx - shoulder_w / 2, -1.2 * scale), shoulder_w, shoulder_top + 1.2 * scale,
                                 boxstyle=f"round,pad=0,rounding_size={0.65 * scale}",
                                 facecolor=color, edgecolor="none"))
    return cx + head_r, head_y


def _sound_arcs(ax, cx, cy, color):
    """Three concentric short arcs (a speaker/volume icon) spanning +-35 degrees,
    increasing radius, opening to the right. Returns the x just past the outer arc."""
    radii = [0.30, 0.58, 0.86]
    for i, r in enumerate(radii):
        ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, angle=0, theta1=-35, theta2=35,
                          color=color, linewidth=4.5 + i * 0.5))
    return cx + radii[-1]


def fig_speaker_wave(out_dir) -> Path:
    out_dir = Path(out_dir)
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

    head_x, mouth_y = _person_pictogram(ax, 2.4, 5.2, 1.6, GREY)
    arc_x = _sound_arcs(ax, head_x + 0.5, mouth_y, ORANGE)
    wave_start = arc_x + 0.4

    x = np.linspace(wave_start, 11.5, 500)
    t = (x - wave_start) / (11.5 - wave_start)  # 0 -> 1 morph parameter
    amp = 1.1 * (1 - t) ** 1.3 + 0.15
    freq = 14 * (1 - t) ** 1.6 + 1.5
    jitter = (np.random.default_rng(4).uniform(-1, 1, size=x.size)) * 0.18 * (1 - t) ** 2
    y = mouth_y + amp * np.sin(freq * t * 2 * np.pi) + jitter

    n = len(x) - 1
    for i in range(n):
        frac = i / n
        color = tuple(o + (b - o) * frac for o, b in zip(
            (0xE9 / 255, 0x50 / 255, 0x0E / 255), (0x00 / 255, 0x8B / 255, 0xD2 / 255)))
        ax.plot(x[i:i + 2], y[i:i + 2], color=color, linewidth=2.4, solid_capstyle="round")

    # small stacked "spectrogram" band on the right
    magma_tones = ["#2A0A3A", "#7A1B5A", "#C1403A", "#F08A24", "#FCE640"]
    rng = np.random.default_rng(11)
    band_x0, band_y0, band_w, n_rows = 12.2, 3.1, 2.7, 10
    row_h = 3.0 / n_rows
    for r in range(n_rows):
        for c in range(6):
            tone = magma_tones[rng.integers(0, len(magma_tones))]
            ax.add_patch(FancyBboxPatch((band_x0 + c * band_w / 6, band_y0 + r * row_h),
                                         band_w / 6 * 0.85, row_h * 0.75,
                                         boxstyle="round,pad=0.01,rounding_size=0.03",
                                         facecolor=tone, edgecolor="none"))

    ax.text(15.8, 0.25, "illustration", ha="right", va="bottom", fontsize=9, color=GREY, style="italic")

    path = out_dir / "fig_speaker_wave.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------
# 11. team_laptop
# ---------------------------------------------------------------------------

def _person_glyph(ax, x, y, color, scale=1.0):
    ax.add_patch(Circle((x, y + 0.55 * scale), 0.32 * scale, facecolor=color, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((x - 0.42 * scale, y - 0.55 * scale), 0.84 * scale, 1.0 * scale,
                                 boxstyle="round,pad=0.02,rounding_size=0.35", facecolor=color, edgecolor="none"))


def fig_team_laptop(out_dir) -> Path:
    out_dir = Path(out_dir)
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(RED)
    ax.set_facecolor(RED)
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

    # laptop: base (keyboard deck) + upright screen
    base_cx, base_y = 4.6, 2.4
    ax.add_patch(FancyBboxPatch((base_cx - 2.6, base_y - 0.35), 5.2, 0.5,
                                 boxstyle="round,pad=0.01,rounding_size=0.12", facecolor="white", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((base_cx - 2.3, base_y + 0.15), 4.6, 3.1,
                                 boxstyle="round,pad=0.02,rounding_size=0.15", facecolor="#B5B5B5", edgecolor="none"))
    ax.add_patch(FancyBboxPatch((base_cx - 2.05, base_y + 0.4), 4.1, 2.6,
                                 boxstyle="round,pad=0.01,rounding_size=0.1", facecolor="white", edgecolor="none"))
    # waveform inside the screen
    wx = np.linspace(base_cx - 1.8, base_cx + 1.8, 200)
    wy = base_y + 2.2 + 0.35 * np.sin((wx - wx[0]) * 3.2) * np.exp(-((wx - wx.mean()) ** 2) / 3)
    ax.plot(wx, wy, color=RED, linewidth=2.0)
    # three bars under the waveform
    for i, h in enumerate((0.5, 0.9, 0.65)):
        ax.add_patch(Rectangle((base_cx - 1.2 + i * 0.9, base_y + 0.6), 0.55, h, facecolor=RED, edgecolor="none"))

    # three person glyphs around the laptop
    _person_glyph(ax, 1.2, 2.3, "white", 1.1)
    _person_glyph(ax, 7.6, 1.9, "#F9C7D3", 1.0)
    _person_glyph(ax, 4.4, 6.4, "white", 0.9)

    ax.text(15.8, 0.25, "illustration", ha="right", va="bottom", fontsize=9, color="#F9C7D3", style="italic")

    path = out_dir / "fig_team_laptop.png"
    return _save(fig, path)


# ---------------------------------------------------------------------------

def make_all(out_dir) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "conv": fig_conv(out_dir),
        "padding_stride": fig_padding_stride(out_dir),
        "depth": fig_depth(out_dir),
        "receptive_field": fig_receptive_field(out_dir),
        "spectrogram_patches": fig_spectrogram_patches(out_dir),
        "emotion_pair": fig_emotion_pair(out_dir),
        "leakage": fig_leakage(out_dir),
        "language_chips": fig_language_chips(out_dir),
        "emotion_icons": fig_emotion_icons(out_dir),
        "speaker_wave": fig_speaker_wave(out_dir),
        "team_laptop": fig_team_laptop(out_dir),
    }
