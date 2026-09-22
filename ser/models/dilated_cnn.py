from torch import nn


def _dilated(c_in, c_out, dilation, halve_freq):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=(2 if halve_freq else 1, 1),
                  padding=(1, dilation), dilation=(1, dilation), bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class DilatedCNN(nn.Module):
    """Time-dilated CNN: dilation 1,2,4,8,16,32 along time, no temporal pooling.

    Six 3x3 conv blocks with an exponential time-axis dilation schedule (the standard
    TCN/WaveNet-style schedule), so the receptive field spans ~1.3 s at a 10 ms hop
    while the frame resolution along time is preserved throughout `features`.
    Frequency is halved by stride in blocks 2, 4 and 6.

    Neither inspiration paper (see docs/papers.md) uses dilated convolutions; this
    architecture and dilation schedule are this project's own design, not a
    reproduction of either paper.
    """

    def __init__(self, n_classes: int, width: int = 48, dropout: float = 0.3):
        super().__init__()
        chans = [1, width, width, width * 2, width * 2, width * 4, width * 4]
        self.features = nn.Sequential(*[
            _dilated(chans[i], chans[i + 1], 2 ** i, halve_freq=i % 2 == 1) for i in range(6)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 4, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))
