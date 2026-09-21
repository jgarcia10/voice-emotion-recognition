import pandas as pd

from ser.config import DATA_DIR, EXTRA_LABELS, LABELS
from ser.data.corpora import CORPORA
from ser.data.splits import assign_splits

MANIFEST = DATA_DIR / "manifest.csv"


def build_manifest() -> pd.DataFrame:
    rows = []
    for name, corpus in CORPORA.items():
        root = DATA_DIR / "raw" / name
        if not root.exists():
            print(f"skip {name}: not downloaded")
            continue
        for u in corpus.parse(root):
            rows.append(dict(
                utt_id=f"{name}_{u.path.stem}", path=str(u.path), corpus=name,
                language=corpus.language, speaker=f"{name}:{u.speaker}", sex=u.sex, label=u.label,
                speaker_independent=corpus.speaker_independent,
            ))
    df = assign_splits(pd.DataFrame(rows))
    assert df["utt_id"].is_unique, "utt_id collision"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST)


def select(df: pd.DataFrame, language: str) -> pd.DataFrame:
    if language == "multi":
        return df[df["label"].isin(LABELS)].reset_index(drop=True)
    part = df[df["language"] == language]
    keep_extra = part["corpus"].nunique() == 1
    allowed = LABELS + (EXTRA_LABELS if keep_extra else [])
    return part[part["label"].isin(allowed)].reset_index(drop=True)


def classes_for(df: pd.DataFrame) -> list[str]:
    present = set(df["label"])
    return [l for l in LABELS + EXTRA_LABELS if l in present]


if __name__ == "__main__":
    out = build_manifest()
    print(out.groupby(["language", "corpus", "split"]).size().unstack(fill_value=0))
    print(out.groupby(["language", "label"]).size().unstack(fill_value=0))
