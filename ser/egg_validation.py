import json
from pathlib import Path

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import correlate

from ser.config import DATA_DIR, SR, STATS_DIR
from ser.features import F0_HOP, f0_contour, glottal_flow

SEG = 640            # 40 ms
MAX_LAG = 80         # 5 ms
URL = "https://database.syntheticspeech.de/emodb.zip"


def _norm(x):
    x = x - x.mean()
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def _peak_corr(a, b):
    c = correlate(_norm(np.diff(a)), _norm(np.diff(b)), mode="full")
    mid = len(c) // 2
    return float(np.max(np.abs(c[mid - MAX_LAG:mid + MAX_LAG + 1])))


def compare(speech: np.ndarray, egg: np.ndarray):
    speech = speech / (np.max(np.abs(speech)) or 1.0)
    egg = egg / (np.max(np.abs(egg)) or 1.0)
    f0_a, v_a = f0_contour(speech.astype(np.float32))
    f0_e, v_e = f0_contour(egg.astype(np.float32))
    both = np.flatnonzero(v_a & v_e)
    if len(both) < 5:
        return None
    rel = np.abs(f0_a[both] - f0_e[both]) / f0_e[both]
    flow = glottal_flow(speech.astype(np.float32))
    starts = [i * F0_HOP for i in both if i * F0_HOP + SEG <= len(speech)]
    corrs = [_peak_corr(flow[s:s + SEG], egg[s:s + SEG]) for s in starts]
    if not corrs:
        return None
    best = starts[int(np.argsort(corrs)[len(corrs) // 2])]           # the median frame: representative, not cherry-picked
    seg = slice(best, best + SEG)
    return dict(
        f0_rel_error=float(np.median(rel)), f0_gross=float(np.mean(rel > 0.2)), n_frames=int(len(both)),
        voicing_agreement=float(np.mean(v_a == v_e)), waveform_corr=float(np.median(corrs)),
        example=dict(sr=SR, speech=np.round(speech[seg], 3).tolist(), egg=np.round(egg[seg], 3).tolist(),
                     flow=np.round(flow[seg], 3).tolist()),
    )


def _one(path: Path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if y.shape[1] != 2 or sr != SR:
        return None
    m = compare(y[:, 0], y[:, 1])
    return None if m is None else m | {"file": path.name}


def validate(root: Path, n_jobs: int = -1) -> dict:
    files = sorted(Path(root).rglob("wav_laryng/*.wav"))
    rows = [r for r in Parallel(n_jobs=n_jobs)(delayed(_one)(p) for p in files) if r]
    if not rows:
        raise SystemExit(f"no usable stereo files under {root}")
    w = np.array([r["n_frames"] for r in rows], dtype=float)
    corr = np.array([r["waveform_corr"] for r in rows])
    median_file = rows[int(np.argsort(corr)[len(corr) // 2])]
    return dict(
        n_files=len(rows), n_frames=int(w.sum()),
        f0_median_rel_error=float(np.median([r["f0_rel_error"] for r in rows])),
        f0_gross_error_rate=float(np.average([r["f0_gross"] for r in rows], weights=w)),
        voicing_agreement=float(np.average([r["voicing_agreement"] for r in rows], weights=w)),
        waveform_corr_median=float(np.median(corr)),
        waveform_corr_q25=float(np.quantile(corr, 0.25)), waveform_corr_q75=float(np.quantile(corr, 0.75)),
        example=median_file["example"] | {"file": median_file["file"]},
    )


if __name__ == "__main__":
    from ser.data.download import _fetch_zip

    root = DATA_DIR / "raw" / "emodb_egg"
    if not any(root.rglob("wav_laryng/*.wav")):
        root.mkdir(parents=True, exist_ok=True)
        _fetch_zip(URL, root)
    result = validate(root)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    (STATS_DIR / "egg_validation.json").write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k != "example"})
