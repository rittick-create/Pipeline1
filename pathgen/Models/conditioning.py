"""Separate ECG and lab tokens preserve modality identity."""

import torch
from torch import nn


class Conditioning(nn.Module):
    def __init__(self, width=1024):
        super().__init__()
        self.ecg = nn.Linear(1024, width)
        self.labs = nn.Linear(256, width)
        self.modality = nn.Parameter(torch.zeros(1, 2, width))
        nn.init.normal_(self.modality, std=0.02)

    def forward(self, ecg, labs):
        return torch.stack([self.ecg(ecg), self.labs(labs)], dim=1) + self.modality
