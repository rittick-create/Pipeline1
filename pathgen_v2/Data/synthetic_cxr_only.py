"""Read existing fusion caches but expose only their final 1024 CXR coordinates."""

from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from Data.synthetic_features import load_synthetic_cache


def cxr_only_features(fusion_features):
    if fusion_features.ndim != 2 or fusion_features.shape[1] != 2304:
        raise ValueError("Expected cached ECG1024 + labs256 + generated CXR1024.")
    return fusion_features[:, 1280:].contiguous()


def cxr_only_loaders(folder, data_dir, generator_sha, batch_size, workers=0):
    saved = [
        load_synthetic_cache(folder, split, data_dir, generator_sha)
        for split in ("train", "val")
    ]
    if any(saved[0][key] != saved[1][key] for key in ("seed", "generation_batch_size")):
        raise ValueError("Train/validation generation configurations differ.")
    patients = [
        set(pd.read_csv(Path(data_dir) / f"{split}.csv").subject_id)
        for split in ("train", "val")
    ]
    if not patients[0].isdisjoint(patients[1]):
        raise ValueError("Train and validation patients overlap.")
    for split in saved:
        split["features"] = cxr_only_features(split["features"])
    loaders = [
        DataLoader(
            TensorDataset(s["features"], s["labels"], s["label_mask"]),
            batch_size=batch_size,
            shuffle=i == 0,
            num_workers=workers,
        )
        for i, s in enumerate(saved)
    ]
    return loaders, saved[1]
