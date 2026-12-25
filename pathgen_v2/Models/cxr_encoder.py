"""JF Healthcare DenseNet-121 backbone and its released classification model."""

from pathlib import Path
from types import SimpleNamespace
import json
import torch
from torch import nn
from torch.nn import functional as F
from third_party.jfhealthcare.model.classifier import Classifier

DEFAULT_JF = (
    Path(__file__).resolve().parents[2] / "jfhealthcare/reference/config/pre_train.pth"
)


def model_config():
    path = (
        Path(__file__).resolve().parents[1]
        / "third_party/jfhealthcare/config/example.json"
    )
    settings = json.loads(path.read_text())
    # Construct randomly, then strictly load all released parameters below.
    settings["pretrained"] = False
    return SimpleNamespace(**settings)


def load_jf_classifier(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved.get("state_dict", saved)
    # Support the released state dictionary and our optional Stage 1 checkpoints.
    if state and all(key.startswith("model.") for key in state):
        state = {key.removeprefix("model."): value for key, value in state.items()}
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


class JFCXREncoder(nn.Module):
    """Return a row-major 4x4 grid of features shaped (B, 16, 1024)."""

    output_dim = 1024

    def __init__(self):
        super().__init__()
        self.network = Classifier(model_config())

    def initialize(self, checkpoint):
        load_jf_classifier(self.network, checkpoint)

    def spatial_features(self, images):
        # The original backbone already applies its final ReLU.
        features = self.network.backbone(images)
        if features.ndim != 4 or features.shape[1] != 1024:
            raise ValueError("Unexpected JF backbone feature-map shape.")
        return features

    def forward(self, images):
        features = self.spatial_features(images)
        grid = F.adaptive_avg_pool2d(features, (4, 4))
        return grid.flatten(2).transpose(1, 2).contiguous()
