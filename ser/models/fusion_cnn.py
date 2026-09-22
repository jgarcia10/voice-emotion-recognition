import torch
from torch import nn

from ser.models.scratch_cnn import ScratchCNN


class FusionCNN(nn.Module):
    """Two-branch network after Mengist et al. (Sci. Rep. 2026).

    Branch 1: 2-D CNN on the log-mel spectrogram. Branch 2: handcrafted features.
    Their branch 2 is a 1-D CNN over frame-level features; ours are utterance-level
    statistics with no time axis, so branch 2 is fully connected.
    Fusion head as in the paper: concat -> Dense(128) -> Dropout(0.4) -> classes.
    """

    def __init__(self, n_classes: int, n_features: int = 73, width: int = 32):
        super().__init__()
        self.spec = nn.Sequential(ScratchCNN(n_classes, width).features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.local = nn.Sequential(
            nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 8 + 64, 128), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, n_classes)
        )

    def forward(self, x):
        mel, feat = x
        return self.head(torch.cat([self.spec(mel), self.local(feat)], dim=1))
