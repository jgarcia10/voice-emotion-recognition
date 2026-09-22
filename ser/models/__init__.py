from ser.models.dilated_cnn import DilatedCNN
from ser.models.fusion_cnn import FusionCNN
from ser.models.mlp import MLP, OneVsRestMLP
from ser.models.resnet_ft import ResNetFT
from ser.models.scratch_cnn import ScratchCNN

ARCHS = ["scratch_cnn", "resnet_ft", "dilated_cnn", "mlp", "mlp_ovr", "fusion_cnn"]
INPUT_KIND = {"scratch_cnn": "mel", "resnet_ft": "mel", "dilated_cnn": "mel",
              "mlp": "feat", "mlp_ovr": "feat", "fusion_cnn": "both"}


def build_model(arch: str, n_classes: int, n_features: int = 73):
    if arch == "scratch_cnn":
        return ScratchCNN(n_classes)
    if arch == "resnet_ft":
        return ResNetFT(n_classes)
    if arch == "dilated_cnn":
        return DilatedCNN(n_classes)
    if arch == "mlp":
        return MLP(n_features, n_classes)
    if arch == "mlp_ovr":
        return OneVsRestMLP(n_features, n_classes)
    if arch == "fusion_cnn":
        return FusionCNN(n_classes, n_features)
    raise KeyError(arch)


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
