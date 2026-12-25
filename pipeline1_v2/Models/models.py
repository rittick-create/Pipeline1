"""Checkpoint helpers shared by the V2 encoders and trainer."""

import torch

PROTOCOL = "pipeline1_v2_jf1024_full_ecg_students_v1"
CXR_PREPROCESSING = "jf_checkpoint_era_6fe16f2_from_symile_imagenet_v1"


def read_checkpoint(path):
    # Only load the user's trusted training checkpoints.
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def load_labs(encoder, path):
    saved = read_checkpoint(path)
    if saved["hyper_parameters"].get("stage") != "labs":
        raise ValueError("Expected a Stage 1 lab DAE checkpoint")
    weights = {
        k.removeprefix("model.encoder."): v
        for k, v in saved["state_dict"].items()
        if k.startswith("model.encoder.")
    }
    encoder.load_state_dict(weights, strict=True)
