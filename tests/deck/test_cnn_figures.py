import pytest

from deck.cnn_figures import EMODB_WAV, MANIFEST, find_emotion_pair, make_all, receptive_fields

DATA_MISSING = not MANIFEST.exists()
EMODB_MISSING = not EMODB_WAV.exists()

EXPECTED_KEYS = {
    "conv", "padding_stride", "depth", "receptive_field", "spectrogram_patches",
    "emotion_pair", "leakage", "language_chips", "emotion_icons", "speaker_wave",
    "team_laptop",
}


def test_receptive_fields_computed_from_dilation_rates():
    assert receptive_fields([1, 2, 4, 8, 16, 32]) == [3, 7, 15, 31, 63, 127]


@pytest.mark.skipif(EMODB_MISSING, reason="data/raw/emodb/wav not present")
def test_find_emotion_pair_same_speaker_and_sentence():
    anger, sadness = find_emotion_pair()
    assert anger.name[0:5] == sadness.name[0:5]  # same speaker (0-1) + sentence (2-4)
    assert anger.name[5] == "W"                  # anger
    assert sadness.name[5] == "T"                # sadness


@pytest.mark.skipif(DATA_MISSING or EMODB_MISSING, reason="data/manifest.csv or EmoDB wav not present")
def test_make_all_writes_every_figure_above_10kb(tmp_path):
    paths = make_all(tmp_path)
    assert set(paths) == EXPECTED_KEYS
    for key, path in paths.items():
        assert path.exists(), f"{key} missing"
        assert path.suffix == ".png"
        assert path.stat().st_size > 10_000, f"{key} is suspiciously small ({path.stat().st_size} bytes)"
