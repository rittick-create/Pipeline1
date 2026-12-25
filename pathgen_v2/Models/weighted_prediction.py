"""Separate fixed-weight CXR/ECG-labs classifier experiment."""

from torch import nn


class WeightedLogitClassifier(nn.Module):
    """Fixed 70% CXR / 30% ECG+labs coefficients on raw logits."""

    def __init__(self):
        super().__init__()
        self.cxr_head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 14)
        )
        self.ecg_labs_head = nn.Sequential(
            nn.Linear(1280, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 14)
        )

    def forward(self, features):
        # Cached order is ECG1024, labs256, synthesized CXR1024.
        ecg_labs_logits = self.ecg_labs_head(features[:, :1280])
        cxr_logits = self.cxr_head(features[:, 1280:])
        # The existing trainer applies BCEWithLogits; sigmoid follows fusion.
        return 0.7 * cxr_logits + 0.3 * ecg_labs_logits
