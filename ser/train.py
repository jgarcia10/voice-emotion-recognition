import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import recall_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ser.config import RUNS_DIR, SEED
from ser.data.manifest import classes_for, load_manifest, select
from ser.data.splits import SMALL_SPEAKER_THRESHOLD, cv_folds
from ser.models import ARCHS, INPUT_KIND, build_model
from ser.torch_data import FeatDataset, FusionDataset, MelDataset, feature_scaler

DEFAULT_EPOCHS = {"scratch_cnn": 40, "dilated_cnn": 40, "resnet_ft": 15, "mlp": 80, "mlp_ovr": 80,
                  "fusion_cnn": 40}
PATIENCE = 8


def default_device() -> str:
    """CUDA when available, else CPU; SER_DEVICE=cpu|cuda forces one."""
    forced = os.environ.get("SER_DEVICE")
    if forced:
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


def _worker_init(worker_id):
    """Give each loader worker its own (deterministic) augmentation stream."""
    ds = torch.utils.data.get_worker_info().dataset
    mel = ds if isinstance(ds, MelDataset) else getattr(ds, "mel", None)
    if mel is not None:
        mel.rng = np.random.default_rng(SEED + worker_id)


def _dataset(arch, df, classes, scaler, augment):
    kind = INPUT_KIND[arch]
    if kind == "mel":
        return MelDataset(df, classes, augment=augment, seed=SEED)
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])
    if kind == "both":
        return FusionDataset(df, classes, mean, std, augment=augment, seed=SEED)
    return FeatDataset(df, classes, mean, std)


def _loss_fn(arch, train_labels, n_classes, device="cpu"):
    counts = np.bincount(train_labels, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1))).to(device)
    if arch == "mlp_ovr":
        pos = torch.tensor((counts.sum() - counts) / np.maximum(counts, 1)).to(device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos)
        return lambda logits, y: bce(logits, nn.functional.one_hot(y, n_classes).float())
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)


def _probs(arch, logits):
    if arch == "mlp_ovr":
        p = torch.sigmoid(logits)
        return p / p.sum(1, keepdim=True)
    return torch.softmax(logits, 1)


def _to_device(x, device):
    """x is a tensor for every arch except fusion_cnn, where it is [mel, feat]."""
    if isinstance(x, (list, tuple)):
        return [t.to(device) for t in x]
    return x.to(device)


def predict(model, arch, df, classes, scaler, device=None):
    device = device or next(model.parameters()).device
    loader = DataLoader(_dataset(arch, df, classes, scaler, augment=False), batch_size=64)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            x = _to_device(x, device)
            ps.append(_probs(arch, model(x)).cpu().numpy())
            ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def fit(arch, train_df, val_df, classes, epochs, device=None):
    device = device or default_device()
    torch.manual_seed(SEED)
    scaler = {}
    if INPUT_KIND[arch] != "mel":
        mean, std = feature_scaler(train_df)
        scaler = {"mean": mean.tolist(), "std": std.tolist()}
    train_ds = _dataset(arch, train_df, classes, scaler, augment=True)

    # balance languages in the pooled model; a no-op for single-language runs
    lang_freq = train_df["language"].map(train_df["language"].value_counts()).to_numpy()
    sampler = WeightedRandomSampler(1.0 / lang_freq, num_samples=len(train_ds), replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    workers = 4 if (device != "cpu" and INPUT_KIND[arch] != "feat") else 0
    loader = DataLoader(train_ds, batch_size=32, sampler=sampler, drop_last=len(train_ds) > 32,
                        num_workers=workers, persistent_workers=workers > 0,
                        worker_init_fn=_worker_init if workers else None)

    model = build_model(arch, len(classes)).to(device)
    loss_fn = _loss_fn(arch, np.asarray(train_ds.y), len(classes), device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_uar": []}
    best_uar, best_state, stale = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = _to_device(x, device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y); n += len(y)
        sched.step()

        y_true, probs = predict(model, arch, val_df, classes, scaler, device=device)
        val_loss = float(-np.log(probs[np.arange(len(y_true)), y_true] + 1e-9).mean())
        uar = float(recall_score(y_true, probs.argmax(1), average="macro", zero_division=0))
        for k, v in zip(history, (epoch, total / max(n, 1), val_loss, uar)):
            history[k].append(v)
        print(f"  epoch {epoch:3d}  train {total / max(n, 1):.3f}  val {val_loss:.3f}  UAR {uar:.3f}")

        if uar > best_uar:
            best_uar, best_state, stale = uar, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, history, scaler


def train_run(arch: str, language: str, epochs: int | None = None, device: str | None = None):
    device = device or default_device()
    epochs = epochs or DEFAULT_EPOCHS[arch]
    df = select(load_manifest(), language)
    classes = classes_for(df)
    train_df, val_df, test_df = (df[df["split"] == s].reset_index(drop=True)
                                 for s in ("train", "val", "test"))
    out = RUNS_DIR / f"{arch}_{language}"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    print(f"[{arch} / {language}] deployment model: {len(train_df)} train, {len(val_df)} val")
    model, history, scaler = fit(arch, train_df, val_df, classes, epochs, device=device)

    if df["speaker"].nunique() <= SMALL_SPEAKER_THRESHOLD:
        protocol, ys, ps = "cv5", [], []
        for k, (tr, te) in enumerate(cv_folds(df, k=5)):
            print(f"[{arch} / {language}] CV fold {k + 1}")
            fold_train = df.iloc[tr]
            val_speakers = sorted(fold_train["speaker"].unique())[:1]
            fold_val = fold_train[fold_train["speaker"].isin(val_speakers)]
            fold_fit = fold_train[~fold_train["speaker"].isin(val_speakers)]
            m, _, sc = fit(arch, fold_fit.reset_index(drop=True), fold_val.reset_index(drop=True),
                           classes, epochs, device=device)
            y, p = predict(m, arch, df.iloc[te].reset_index(drop=True), classes, sc, device=device)
            ys.append(y); ps.append(p)
        y_true, probs = np.concatenate(ys), np.concatenate(ps)
    else:
        protocol = "holdout"
        y_true, probs = predict(model, arch, test_df, classes, scaler, device=device)

    model.cpu()  # exported weights must load on CPU-only machines
    torch.save(model.cpu().state_dict(), out / "model.pt")
    np.savez(out / "test_predictions.npz", y_true=y_true, probs=probs)
    (out / "history.json").write_text(json.dumps(history))
    (out / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_{language}", arch=arch, language=language, classes=classes,
        input_kind=INPUT_KIND[arch], scaler=scaler, protocol=protocol,
        n_train=len(train_df), n_val=len(val_df), n_test=int(len(y_true)),
        train_seconds=round(time.time() - start, 1),
        speaker_independent=bool(df["speaker_independent"].all()) if "speaker_independent" in df else True,
    ), indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--language", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", default=None, help="cpu or cuda; default: cuda if available")
    args = ap.parse_args()
    print(train_run(args.arch, args.language, args.epochs, args.device))
