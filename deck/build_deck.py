import json
import re
from pathlib import Path

import numpy as np

from deck import cnn_figures, figures, theme as T

ROOT = Path(__file__).resolve().parent.parent
RUBRIC = [("Working live demo (record → prediction)", 30), ("Model quality and honest, speaker-independent evaluation", 25),
          ("Code and repository quality", 20), ("Spectrogram / signal visualisation in the app", 15),
          ("README: method, results, who did what", 10)]
AUTHOR = "Juan José García Cárdenas"
EGG_CORR_BASELINE = 0.36  # median waveform correlation on unrelated smooth signals; see docs/results.md
CNN_SECTION_TITLE = "How a CNN\nsees"
CS231N_ATTR = 'Source: Stanford CS231n, "Convolutional Neural Networks (CNNs / ConvNets)" notes, cs231n.github.io/convolutional-networks/'
DUMOULIN_ATTR = 'Dumoulin & Visin, "A guide to convolution arithmetic for deep learning," arXiv:1603.07285, 2016'


def _attribution(slide, text):
    T._text(slide, text, 0.55, 6.75, 8, 0.3, 8, T.MUTED)


def _findings(index, stats_dir):
    langs = [l for l in figures.LANG_LABEL if any(r["language"] == l and r["arch"] in figures.CNNS for r in index["runs"])]
    best = {l: figures.best_cnn(index, l) for l in langs}
    top_lang = "en" if "en" in best else langs[0]
    first = (f"Best CNN on {figures.LANG_LABEL[top_lang]}: {figures.ARCH_LABEL[best[top_lang]['arch']]}, "
             f"{best[top_lang]['uar'] * 100:.0f} % unweighted recall on speakers it never heard.")

    def mean(arch):
        vals = [r["uar"] for r in index["runs"] if r["arch"] == arch]
        return float(np.mean(vals)) if vals else None

    resnet_mean, scratch_mean = mean("resnet_ft"), mean("scratch_cnn")
    if resnet_mean is None or scratch_mean is None:
        second = "Transfer-learning results are being completed on GPU."
    else:
        diff = (resnet_mean - scratch_mean) * 100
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
    cf = cnn_figures.make_all(ROOT / "deck" / "build" / "cnn")
    prs = T.new_deck()
    B, O, R = T.BLUE, T.ORANGE, T.RED

    T.title_slide(prs, "Can a machine hear how you feel?",
                  "Speech emotion recognition with convolutional neural networks — project and assignment",
                  AUTHOR, "Class presentation · assignment due 29/09/2026", O)

    s = T.content_slide(prs, "agenda", "What we will cover today", O)
    T.bullets(s, [("The problem", " — emotion in the voice"), ("The data", " — five corpora, four languages"),
                  ("From sound to image", " — spectrogram and estimated laryngogram"), ("Three CNNs", " — scratch, transfer, dilated"),
                  ("Results and a live demo", ""), ("The assignment", " — groups of 3, due 29/09/2026")], O, w=11.5, size=17)

    T.section_slide(prs, 1, "The problem\nand the data", "What we are trying to recognise, and what we can learn it from.", B)

    s = T.content_slide(prs, "why", "Emotion lives in how we speak, not only in what we say", B)
    T.bullets(s, ["The same sentence can be angry, sad or joyful — the words do not change, the voice does.",
                  ("Cues: ", "pitch and its movement, loudness, speaking rate, voice quality."),
                  ("Uses: ", "assistive and social robots, call triage, mental-health monitoring."),
                  ("Care: ", "consent, bias across languages and speakers, and never covert use.")], B, x=0.55, y=1.5, w=5.6, h=2.4, size=14)
    T.picture(s, cf["speaker_wave"], 6.5, 1.45, 6.2, caption="illustration")
    T.picture(s, cf["emotion_pair"], 0.55, 4.05, 4.4)

    s = T.content_slide(prs, "labels", "The “big six” emotions, plus neutral", B)
    T.picture(s, cf["emotion_icons"], 0.7, 1.4, 11.9)
    T.table(s, [["Emotion", "What the voice tends to do"],
                ["Anger", "Loud, fast, high and widely varying pitch, tense voice"],
                ["Happiness", "Raised pitch, lively contour, bright timbre"],
                ["Sadness", "Quiet, slow, flat and low pitch, breathy"],
                ["Fear", "High pitch, fast, irregular, trembling"],
                ["Disgust", "Slow, lowered pitch, creaky or nasal"],
                ["Surprise", "Sudden pitch jump, short, rising contour"],
                ["Neutral", "The speaker's baseline — the reference for everything else"]], 0.7, 2.7, 11.9, [2, 7], B, size=12)

    s = T.content_slide(prs, "data", "Five corpora, four languages", B)
    T.picture(s, cf["language_chips"], 0.7, 1.4, 11.9)
    T.table(s, [["Corpus", "Language", "Clips", "Speakers", "Emotions"],
                ["EmoDB", "German", "535", "10", "6 + boredom, no surprise"],
                ["RAVDESS", "English", "1,440", "24", "big six + neutral + calm"],
                ["CREMA-D", "English", "7,442", "91", "5 + neutral, no surprise"],
                ["MESD", "Spanish", "~1,150", "not identified", "5 + neutral, no surprise"],
                ["emoUERJ", "Portuguese", "377", "8", "happiness, anger, sadness, neutral"]], 0.7, 2.6, 11.9, [2, 2, 1.3, 2, 4.6], B, size=11.5)
    T.callout(s, "Only anger, happiness, sadness and neutral exist in all four languages.", B, 0.7, 5.6, 11.9, 0.9)

    s = T.content_slide(prs, "data", "The trap: testing on voices the model already knows", B)
    T.bullets(s, ["Split clips at random and the same actor lands in training and test — the network can recognise the person, not the feeling.",
                  "That is how a published CNN reaches 99.89 % on a corpus with only two speakers.",
                  ("Our rule: ", "no speaker ever appears in two splits."),
                  ("Few speakers? ", "Leave-speakers-out cross-validation, so every number is on unseen voices.")], B, w=5.6, size=15)
    T.picture(s, cf["leakage"], 6.4, 1.5, 6.4)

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
                      "Airflow and vocal-fold contact are different physical signals — timing should match, shape need not.",
                      (f"For reference, this correlation measure scores about {EGG_CORR_BASELINE:.2f} on unrelated smooth "
                       f"signals, so {e['waveform_corr_median']:.2f} indicates genuine but moderate alignment.")]
    else:
        egg_points = ["EmoDB includes recordings with a real laryngograph channel — ground truth for our estimate.",
                      "Validation has not been run for this build."]
    T.bullets(s, egg_points, O, x=7.2, w=5.5, size=14)

    T.section_slide(prs, 3, CNN_SECTION_TITLE, "Five ideas that make convolutional networks work on spectrograms.", O)

    s = T.content_slide(prs, "cnn", "Convolution: a small filter that slides", O)
    T.bullets(s, ["A 3×3 filter is dotted with every 3×3 patch of the input; the result is one number per position.",
                  ("Local connectivity: ", "each output looks at a small neighbourhood, not the whole image."),
                  ("Parameter sharing: ", "the same 9 weights are reused at every position — few parameters, translation-equivariant."),
                  ("Depth: ", "32 filters → 32 feature maps; each learns a different pattern.")], O, w=5.6, size=15)
    T.picture(s, cf["conv"], 6.5, 1.5, 6.2)
    _attribution(s, CS231N_ATTR)

    s = T.content_slide(prs, "cnn", "Padding, stride and the size of the output", O)
    T.bullets(s, ["Output size = (W − F + 2P) / S + 1",
                  "64 × 301 mel image, 3×3 filter, padding 1, stride 1 → 64 × 301: 'same' padding keeps the size",
                  ("Stride 2 ", "halves the map — a cheap way to zoom out")], O, w=5.6, size=15)
    T.picture(s, cf["padding_stride"], 6.5, 1.5, 6.2)
    _attribution(s, DUMOULIN_ATTR)

    s = T.content_slide(prs, "cnn", "Pooling and depth: from edges to emotion", O)
    T.bullets(s, [("Max-pooling ", "keeps the strongest response in each 2×2 window: half the size, more robust to small shifts."),
                  ("Stacking ", "conv → ReLU → pool four times builds a hierarchy: edges → harmonic stripes → syllable-scale patterns."),
                  ("Global average pooling ", "turns the last maps into one vector, then a fully connected layer votes for the emotion."),
                  "This is exactly our Model 1."], O, w=11.8, h=2.2, size=14)
    T.picture(s, cf["depth"], 2.5, 3.9, 8.3)

    rf = cnn_figures.receptive_fields([1, 2, 4, 8, 16, 32])[-1]
    s = T.content_slide(prs, "cnn", "Receptive field and dilation: seeing a whole phrase", O)
    T.bullets(s, [("Receptive field: ", "how much of the input one output value can see; it grows with every layer."),
                  ("Dilated kernels ", "skip samples: effective size k + (k−1)(d−1); a 3×3 kernel with dilation 8 spans 17 frames."),
                  (f"Rates 1–2–4–8–16–32 → {rf} frames ≈ {rf / 100:.2f} s ",
                   "of context at 10 ms per frame — a phrase, not a syllable — without pooling away resolution."),
                  ("Our design: ", "neither reference paper uses dilation; Model 3 tests whether it helps.")], O, w=5.6, size=15)
    T.picture(s, cf["receptive_field"], 6.5, 1.5, 6.2)
    _attribution(s, DUMOULIN_ATTR)

    s = T.content_slide(prs, "cnn", "Why it works on a spectrogram", O)
    T.bullets(s, ["A spectrogram is an image whose axes are time and frequency.",
                  ("Harmonics ", "are horizontal stripes; formant movement bends them; onsets are vertical edges — all local patterns."),
                  ("Translation in time ", "is the invariance we want: the same filter fires wherever the pattern occurs."),
                  ("Frequency is different: ", "shifting a pattern up changes the pitch, so the network keeps frequency position (we pool it less).")], O, w=5.6, size=15)
    T.picture(s, cf["spectrogram_patches"], 6.5, 1.5, 6.2)
    _attribution(s, CS231N_ATTR)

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
    T.picture(s, figs["cnn_results"], 1.5, 1.5, 10.3)

    best_conf = figures._confusion_run(index)
    s = T.content_slide(prs, "results", "Where the best CNN gets confused", O)
    T.picture(s, figs["confusion"], 0.7, 1.45, 5.3,
              caption=f"{figures.ARCH_LABEL[best_conf['arch']]} · {figures.LANG_LABEL[best_conf['language']]} · row-normalised, %")
    T.bullets(s, _confusions(stats_dir, best_conf["id"]) + ["Confusions follow arousal: high-energy emotions are mistaken for each other, and so are low-energy ones."],
              O, x=6.8, w=5.9, size=16)

    s = T.content_slide(prs, "results", "What we learned", O)
    T.cards(s, _findings(index, stats_dir), O)

    s = T.content_slide(prs, "demo", "Try it now", O)
    T.picture(s, figs["qr"], 0.7, 1.7, 3.0)
    T.picture(s, ROOT / "deck" / "illustrations" / "demo_screenshot.png", 4.6, 1.45, 7.0,
              caption="the live demo — record, watch the spectrogram, compare models")
    T.bullets(s, [("Open ", web_url), "Press record and say a sentence with feeling.",
                  "Watch the spectrogram scroll live, then see what each network hears.",
                  "Switch language and compare the models side by side."], O, x=0.55, y=4.9, w=4.0, size=12)

    s = T.content_slide(prs, "beyond cnns", "What else is in the project", O)
    T.picture(s, figs["all_models"], 0.6, 1.5, 8.2)
    T.bullets(s, [("Fully connected networks ", "on 73 handcrafted features: pitch, jitter, shimmer, MFCCs, glottal measures."),
                  ("One-vs-rest detectors: ", "a separate small network per emotion."),
                  ("Next: ", "transformer speech encoders and diffusion-based augmentation.")], O, x=9.0, w=3.8, size=12.5)

    T.section_slide(prs, 4, "Your assignment", "Groups of 3 · CNNs only · due 29/09/2026.", R)

    s = T.content_slide(prs, "assignment", "Build your own voice-emotion CNN", R)
    T.bullets(s, [("Teams: ", "groups of 3."),
                  ("Models: ", "CNNs only — at least one trained from scratch and one using transfer learning."),
                  ("Data: ", "at least one public corpus, evaluated on speakers the model never saw."),
                  ("App: ", "a deployed web page where anyone can record their voice, see its spectrogram and get a prediction.")], R, w=6.4, h=3.3, size=16)
    T.picture(s, cf["team_laptop"], 7.2, 1.5, 5.6)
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
