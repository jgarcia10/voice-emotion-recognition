import numpy as np
import pandas as pd

from ser.config import LABELS
from ser.data.manifest import classes_for, select
from ser.data.splits import assign_splits, cv_folds


def _fake(n_speakers=20, per=12, corpus="c", language="de", labels=LABELS):
    rows = []
    for s in range(n_speakers):
        for i in range(per):
            rows.append(dict(
                utt_id=f"{corpus}_{s}_{i}", path="x.wav", corpus=corpus, language=language,
                speaker=f"{corpus}:{s}", sex="f" if s % 2 else "m", label=labels[i % len(labels)],
            ))
    return pd.DataFrame(rows)


def test_no_speaker_in_two_splits():
    df = assign_splits(_fake())
    per_speaker = df.groupby("speaker")["split"].nunique()
    assert (per_speaker == 1).all()
    assert set(df["split"]) == {"train", "val", "test"}


def test_split_proportions_and_sex_balance():
    df = assign_splits(_fake(n_speakers=40))
    spk = df.drop_duplicates("speaker")
    counts = spk["split"].value_counts()
    assert counts["train"] == 28 and counts["val"] == 6 and counts["test"] == 6
    assert set(spk[spk.split == "test"]["sex"]) == {"f", "m"}


def test_splits_are_deterministic():
    a, b = assign_splits(_fake()), assign_splits(_fake())
    assert (a["split"] == b["split"]).all()


def test_each_corpus_split_independently():
    df = assign_splits(pd.concat([_fake(corpus="a"), _fake(corpus="b", n_speakers=10)]))
    for corpus in ("a", "b"):
        assert set(df[df.corpus == corpus]["split"]) == {"train", "val", "test"}


def test_cv_folds_are_speaker_disjoint_and_cover_everything():
    df = _fake(n_speakers=10)
    folds = cv_folds(df, k=5)
    assert len(folds) == 5
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen) == list(range(len(df)))
    for tr, te in folds:
        assert not set(df.iloc[tr]["speaker"]) & set(df.iloc[te]["speaker"])


def test_select_multi_drops_extra_labels():
    df = pd.concat([_fake(language="de", labels=["anger", "boredom"]),
                    _fake(corpus="e", language="en", labels=["anger", "calm", "surprise"])])
    multi = select(df, "multi")
    assert set(multi["label"]) == {"anger", "surprise"}
    assert classes_for(select(df, "de")) == ["anger", "boredom"]
