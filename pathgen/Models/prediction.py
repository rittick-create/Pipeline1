"""Simple initial fusion design, intentionally different from MCAT_GR."""

from torch import nn


class FusionClassifier(nn.Sequential):
    def __init__(self, baseline=False):
        super().__init__(
            nn.Linear(1280 if baseline else 2304, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 14),
        )
