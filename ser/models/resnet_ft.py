import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNetFT(nn.Module):
    """ImageNet ResNet-18, frozen; only the fully connected head is trained."""

    def __init__(self, n_classes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        for p in net.parameters():
            p.requires_grad = False
        self.backbone = net.eval()
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, n_classes)
        )
        self.register_buffer("mean", _MEAN)
        self.register_buffer("std", _STD)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()            # keep BatchNorm statistics frozen
        return self

    def forward(self, x):
        # standardised mel (~N(0,1)) -> roughly [0,1] image range -> ImageNet normalisation
        img = (x.clamp(-3, 3) / 6 + 0.5).expand(-1, 3, -1, -1)
        with torch.no_grad():
            z = self.backbone((img - self.mean) / self.std)
        return self.head(z)
