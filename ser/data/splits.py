import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ser.config import SEED

SMALL_SPEAKER_THRESHOLD = 12


def _partition(speakers, rng):
    speakers = list(speakers)
    rng.shuffle(speakers)
    n = len(speakers)
    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    return {
        **{s: "test" for s in speakers[:n_test]},
        **{s: "val" for s in speakers[n_test:n_test + n_val]},
        **{s: "train" for s in speakers[n_test + n_val:]},
    }


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    df = df.copy()
    mapping = {}
    for corpus, part in sorted(df.groupby("corpus"), key=lambda kv: kv[0]):
        rng = np.random.default_rng(seed)
        spk = part.drop_duplicates("speaker").sort_values("speaker")
        for _, group in sorted(spk.groupby(spk["sex"].fillna("u")), key=lambda kv: kv[0]):
            if len(group) < 3:          # too few to stratify: handled with the rest
                continue
            mapping.update(_partition(group["speaker"], rng))
        rest = [s for s in spk["speaker"] if s not in mapping]
        if rest:
            mapping.update(_partition(rest, rng) if len(rest) >= 3
                           else {s: "train" for s in rest})
    df["split"] = df["speaker"].map(mapping)
    return df


def cv_folds(df: pd.DataFrame, k: int = 5, seed: int = SEED):
    speakers = np.array(sorted(df["speaker"].unique()))
    np.random.default_rng(seed).shuffle(speakers)
    order = {s: i for i, s in enumerate(speakers)}
    groups = df["speaker"].map(order).to_numpy()
    k = min(k, len(speakers))
    return list(GroupKFold(n_splits=k).split(np.zeros(len(df)), groups=groups))
