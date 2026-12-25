"""Independent classifier receiving only a generated pooled CXR vector."""

from torch import nn


class SyntheticCXROnlyClassifier(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 14)
        )
