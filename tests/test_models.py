import pytest
import torch

from ser.models import ARCHS, INPUT_KIND, build_model, count_trainable


@pytest.mark.parametrize("arch", ARCHS)
def test_forward_shape(arch):
    model = build_model(arch, n_classes=7).eval()
    kind = INPUT_KIND[arch]
    mel, feat = torch.randn(2, 1, 64, 301), torch.randn(2, 73)
    x = mel if kind == "mel" else feat if kind == "feat" else [mel, feat]
    with torch.no_grad():
        assert model(x).shape == (2, 7)


def test_cnns_accept_variable_length():
    for arch in ("scratch_cnn", "dilated_cnn", "resnet_ft"):
        model = build_model(arch, n_classes=6).eval()
        with torch.no_grad():
            assert model(torch.randn(1, 1, 64, 180)).shape == (1, 6)


def test_resnet_backbone_is_frozen():
    model = build_model("resnet_ft", n_classes=7)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable)
    assert count_trainable(model) < 200_000


def test_resnet_backbone_stays_in_eval_mode():
    model = build_model("resnet_ft", n_classes=7).train()
    assert not model.backbone.training and model.head.training


def test_dilated_cnn_preserves_time_resolution():
    model = build_model("dilated_cnn", n_classes=7)
    feats = model.features(torch.randn(1, 1, 64, 301))
    assert feats.shape[-1] == 301


def test_small_models_are_small():
    assert count_trainable(build_model("scratch_cnn", 7)) < 1_500_000
    assert count_trainable(build_model("dilated_cnn", 7)) < 1_500_000
