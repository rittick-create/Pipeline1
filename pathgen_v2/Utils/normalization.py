"""CXR feature statistics fitted exclusively on the training admissions."""

import torch
from torch import nn


class FeatureNormalizer(nn.Module):
    def __init__(self, dimension=(16, 1024)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("scale", torch.ones(dimension))

    def fit(self, training_features):
        if (
            training_features.ndim != 3
            or training_features.shape[1:] != self.mean.shape
        ):
            raise ValueError("Normalizer requires training CXR tokens (N, 16, 1024).")
        self.mean.copy_(training_features.mean(0))
        self.scale.copy_(training_features.std(0, unbiased=False).clamp_min(1e-4))

    def forward(self, features):
        return (features - self.mean) / self.scale

    def inverse(self, normalized):
        return normalized * self.scale + self.mean
