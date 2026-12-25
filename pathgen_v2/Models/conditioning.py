"""Twenty pretrained ECG temporal tokens and one projected lab token."""

import torch
from torch import nn


class Conditioning(nn.Module):
    def __init__(self, width=1024):
        super().__init__()
        self.ecg = nn.Linear(1024, width)
        self.labs = nn.Linear(256, width)
        self.ecg_position = nn.Parameter(torch.empty(1, 20, width))
        self.modality = nn.Parameter(torch.empty(1, 2, width))
        nn.init.normal_(self.ecg_position, std=0.02)
        nn.init.normal_(self.modality, std=0.02)

    def forward(self, ecg, labs):
        if ecg.ndim != 3 or tuple(ecg.shape[1:]) != (20, 1024):
            raise ValueError("Conditioning requires 20 ECG temporal tokens.")
        ecg = self.ecg(ecg) + self.ecg_position + self.modality[:, :1]
        labs = self.labs(labs).unsqueeze(1) + self.modality[:, 1:]
        return torch.cat([ecg, labs], dim=1)
