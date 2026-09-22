import re
from pathlib import Path

import pytest

from deck.cnn_figures import EMODB_WAV, EMOTION_COLORS, MANIFEST, find_emotion_pair, make_all, receptive_fields

DATA_MISSING = not MANIFEST.exists()
EMODB_MISSING = not EMODB_WAV.exists()
WEB_EMOTIONS_TS = Path(__file__).resolve().parent.parent.parent / "web" / "src" / "lib" / "emotions.ts"

EXPECTED_KEYS = {
    "conv", "padding_stride", "depth", "receptive_field", "spectrogram_patches",
    "emotion_pair", "leakage", "language_chips", "emotion_icons", "speaker_wave",
    "team_laptop",
}


def test_receptive_fields_computed_from_dilation_rates():
    assert receptive_fields([1, 2, 4, 8, 16, 32]) == [3, 7, 15, 31, 63, 127]


def test_emotion_colors_match_the_web_apps_emotions_lib():
    """EMOTION_COLORS is the deck's own copy of the palette in web/src/lib/emotions.ts --
    keep them in lockstep so an emotion has the same colour on slides and in the app."""
    text = WEB_EMOTIONS_TS.read_text()
    web_colors = dict(re.findall(r"(\w+): \{ label: '[^']*', color: '(#[0-9a-fA-F]{6})' \}", text))
    assert web_colors, "regex did not match anything in emotions.ts -- check its formatting"
    for label, hex_color in EMOTION_COLORS.items():
        assert web_colors.get(label) == hex_color, f"{label}: deck has {hex_color}, web has {web_colors.get(label)}"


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
