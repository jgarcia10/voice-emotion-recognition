import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score

from ser.config import LABELS, LANGUAGES, RUNS_DIR, STATS_DIR
from ser.models import ARCHS, INPUT_KIND, build_model


def load_run(run_dir: Path):
    card = json.loads((run_dir / "card.json").read_text())
    model = build_model(card["arch"], len(card["classes"]))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval(), card


def _latency_ms(model, arch, repeats=20):
    kind = INPUT_KIND[arch]
    mel, feat = torch.randn(1, 1, 64, 301), torch.randn(1, 73)
    x = mel if kind == "mel" else feat if kind == "feat" else [mel, feat]
    with torch.no_grad():
        for _ in range(3):
            model(x)
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
    return round((time.perf_counter() - start) / repeats * 1000, 2)


def run_stats(run_dir: Path) -> dict:
    model, card = load_run(run_dir)
    preds = np.load(run_dir / "test_predictions.npz")
    y, yhat = preds["y_true"], preds["probs"].argmax(1)
    idx = list(range(len(card["classes"])))
    p, r, f, sup = precision_recall_fscore_support(y, yhat, labels=idx, zero_division=0)
    return dict(
        id=card["id"], arch=card["arch"], language=card["language"], classes=card["classes"],
        protocol=card["protocol"], n_train=card["n_train"], n_test=card["n_test"],
        train_seconds=card["train_seconds"],
        speaker_independent=card.get("speaker_independent", True),
        metrics=dict(
            accuracy=float(accuracy_score(y, yhat)),
            uar=float(recall_score(y, yhat, labels=idx, average="macro", zero_division=0)),
            macro_f1=float(f1_score(y, yhat, labels=idx, average="macro", zero_division=0)),
        ),
        per_class=[dict(label=c, precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(sup[i]))
                   for i, c in enumerate(card["classes"])],
        confusion=confusion_matrix(y, yhat, labels=idx).tolist(),
        params=int(sum(t.numel() for t in model.parameters())),
        size_mb=round((run_dir / "model.pt").stat().st_size / 1e6, 2),
        latency_ms=_latency_ms(model, card["arch"]),
        history=json.loads((run_dir / "history.json").read_text()),
    )


def cross_lingual(arch: str) -> dict:
    from ser.data.manifest import load_manifest
    from ser.train import predict

    langs = [l for l in LANGUAGES if (RUNS_DIR / f"{arch}_{l}" / "card.json").exists()]
    if not langs:
        return dict(languages=[], uar=[])

    manifest = load_manifest()
    matrix = []
    for src in langs:
        model, card = load_run(RUNS_DIR / f"{arch}_{src}")
        row = []
        for tgt in langs:
            test = manifest[(manifest["language"] == tgt) & (manifest["split"] == "test")
                            & manifest["label"].isin(card["classes"])].reset_index(drop=True)
            if test.empty:
                row.append(None)
                continue
            y, probs = predict(model, arch, test, card["classes"], card["scaler"])
            present = sorted(set(y))
            row.append(float(recall_score(y, probs.argmax(1), labels=present, average="macro", zero_division=0)))
        matrix.append(row)
    return dict(languages=langs, uar=matrix)


if __name__ == "__main__":
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for run_dir in sorted(p for p in RUNS_DIR.iterdir() if (p / "card.json").exists()):
        s = run_stats(run_dir)
        (STATS_DIR / f"{s['id']}.json").write_text(json.dumps(s))
        runs.append({k: s[k] for k in ("id", "arch", "language", "protocol", "speaker_independent", "params", "size_mb", "latency_ms")}
                    | {"n_classes": len(s["classes"])} | s["metrics"])
        print(f"{s['id']:28s} acc {s['metrics']['accuracy']:.3f}  UAR {s['metrics']['uar']:.3f}")
    index = dict(generated=datetime.now(timezone.utc).isoformat(), labels=LABELS, runs=runs,
                 cross_lingual={a: cross_lingual(a) for a in ARCHS})
    (STATS_DIR / "index.json").write_text(json.dumps(index))
