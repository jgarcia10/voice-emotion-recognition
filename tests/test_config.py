from ser import config


def test_label_order_is_fixed():
    assert config.LABELS == [
        "anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral",
    ]


def test_mel_frames_match_clip_length():
    assert config.CLIP_SAMPLES == int(config.SR * config.CLIP_SECONDS)
    assert config.MEL_FRAMES == 1 + config.CLIP_SAMPLES // config.HOP
