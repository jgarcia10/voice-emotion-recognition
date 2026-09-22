import json
import logging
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

# Verdana is not installed on every machine (e.g. this dev box); matplotlib falls back to
# DejaVu Sans and logs a "findfont: Font family 'Verdana' not found" message via the
# matplotlib.font_manager logger (not the warnings module). Silence just that logger,
# scoped to it rather than raising the global logging level.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

plt.rcParams.update({"font.family": ["Verdana", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "figure.facecolor": "white"})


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
