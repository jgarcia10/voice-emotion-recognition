import pytest
from pptx import Presentation

from deck import build_deck


CNN_FIG_KEYS = ["conv", "padding_stride", "depth", "receptive_field", "spectrogram_patches",
                "emotion_pair", "leakage", "language_chips", "emotion_icons", "speaker_wave", "team_laptop"]


@pytest.fixture
def built(tmp_path, monkeypatch):
    from tests.deck.test_figures import _stats
    (tmp_path / "stats").mkdir()
    stats = _stats(tmp_path / "stats")
    monkeypatch.setattr(build_deck.figures, "make_signal", lambda clip, out: build_deck.figures.make_qr("x", out))
    monkeypatch.setattr(build_deck.cnn_figures, "make_all",
                         lambda out_dir: {k: build_deck.figures.make_qr("x", out_dir) for k in CNN_FIG_KEYS})
    path = build_deck.build(tmp_path / "deck.pptx", stats, clip=None,
                            repo_url="https://github.com/jgarcia10/voice-emotion-recognition",
                            web_url="https://example.azurestaticapps.net")
    return Presentation(path)


def _all_text(prs):
    return ["\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame) for slide in prs.slides]


def test_slide_count_and_sections(built):
    text = _all_text(built)
    assert len(text) == 29
    assert sum("Your assignment" in t for t in text) == 1


def test_cnn_section_present(built):
    text = _all_text(built)
    assert build_deck.CNN_SECTION_TITLE == "How a CNN\nsees"
    assert any("How a CNN" in t and "sees" in t for t in text)
    assert any("Convolution: a small filter" in t for t in text)
    assert any("(W − F + 2P) / S + 1" in t for t in text)
    assert any("127 frames" in t for t in text)
    assert sum(build_deck.CS231N_ATTR in t for t in text) >= 2


def test_assignment_slide_states_the_terms(built):
    slide = next(t for t in _all_text(built) if "Build your own voice-emotion CNN" in t)
    for needle in ("groups of 3", "29/09/2026", "repository", "live app", "CNNs only"):
        assert needle.lower() in slide.lower()


def test_rubric_sums_to_100():
    assert sum(w for _, w in build_deck.RUBRIC) == 100


def test_demo_slide_shows_the_live_url(built):
    assert any("https://example.azurestaticapps.net" in t and "DEMO" in t for t in _all_text(built))


def test_no_hand_typed_results(built):
    """Result statements must come from the stats fixture (best CNN on English = dilated, 50 %)."""
    learned = next(t for t in _all_text(built) if "What we learned" in t)
    assert "Dilated CNN" in learned and "50" in learned
