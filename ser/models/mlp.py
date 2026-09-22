import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


class OneVsRestMLP(nn.Module):
    """One independent binary MLP per emotion; logits concatenated to (B, n_classes)."""

    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.detectors = nn.ModuleList(
            MLP(n_features, 1, hidden=(128, 64)) for _ in range(n_classes)
        )

    def forward(self, x):
        return torch.cat([d(x) for d in self.detectors], dim=1)
