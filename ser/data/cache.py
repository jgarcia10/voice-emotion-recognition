import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from ser.config import CACHE_DIR, FEATURE_VERSION
from ser.features import f0_contour, feature_vector, glottal_flow, load_audio, log_mel


def cache_root() -> Path:
    """Cache root for the current feature version, honouring a monkeypatched CACHE_DIR."""
    return CACHE_DIR / f"v{FEATURE_VERSION}"


def cache_one(utt_id: str, path: str) -> bool:
    root = cache_root()
    mel_path = root / "mel" / f"{utt_id}.npy"
    feat_path = root / "feat" / f"{utt_id}.npy"
    if mel_path.exists() and feat_path.exists():
        return True
    try:
        y = load_audio(path, min_seconds=0.2)
    except Exception:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced = f0_contour(y)
        vec = feature_vector(y, f0=f0, voiced=voiced, flow=glottal_flow(y))
        mel = log_mel(y).astype(np.float16)
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, mel)
    np.save(feat_path, vec)
    return True


def build_cache(df, n_jobs: int = -1) -> list[str]:
    ok = Parallel(n_jobs=n_jobs)(
        delayed(cache_one)(u, p) for u, p in tqdm(list(zip(df["utt_id"], df["path"])))
    )
    return [u for u, good in zip(df["utt_id"], ok) if not good]


if __name__ == "__main__":
    from ser.data.manifest import MANIFEST, load_manifest

    manifest = load_manifest()
    failed = build_cache(manifest)
    print(f"cached {len(manifest) - len(failed)}, failed {len(failed)}: {failed[:10]}")
    if failed:
        manifest[~manifest["utt_id"].isin(failed)].to_csv(MANIFEST, index=False)
