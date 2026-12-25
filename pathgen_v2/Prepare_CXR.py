"""Precompute frozen JF targets for train/val only. Never opens SYMILE test."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from Models.cxr_encoder import JFCXREncoder, DEFAULT_JF
from Models.representation import REPRESENTATION
from Data.cxr_preprocessing import preprocess_symile_cxr
from Utils.checkpoints import DEFAULT_DATA, DEFAULT_CACHE, sha256


class Images(Dataset):
    def __init__(self, root, split):
        folder = root / "data_npy" / split
        self.images = np.load(folder / f"cxr_{split}.npy", mmap_mode="r")
        self.ids = np.load(folder / f"hadm_id_{split}.npy", mmap_mode="r").reshape(-1)
        self.metadata = pd.read_csv(root / f"{split}.csv")
        if not np.array_equal(self.ids, self.metadata.hadm_id.to_numpy()) or len(
            self.images
        ) != len(self.ids):
            raise ValueError("CXR array/CSV misalignment.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return torch.from_numpy(preprocess_symile_cxr(self.images[i]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--cxr_checkpoint", type=Path, default=DEFAULT_JF)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if (a.cache_dir / f"{split}.pt").exists():
            raise FileExistsError(
                "Cache exists; use a new --cache_dir or deliberately remove the old cache."
            )
    model = JFCXREncoder()
    model.initialize(a.cxr_checkpoint)
    model.requires_grad_(False)
    model.eval().to(a.device)
    # Confirm the actual feature map once before extracting the clinical dataset.
    with torch.inference_mode():
        feature_map = model.spatial_features(
            torch.zeros(1, 3, 512, 512, device=a.device)
        )
    print("JF backbone for 512x512 input:", tuple(feature_map.shape))
    if feature_map.shape[1:] != (1024, 16, 16):
        raise ValueError("Unexpected JF spatial geometry for 512x512 input.")
    encoder_hash = sha256(a.cxr_checkpoint)
    for split in ("train", "val"):
        data = Images(a.data_dir, split)
        features = []
        with torch.inference_mode():
            for images in tqdm(
                DataLoader(data, batch_size=a.batch_size, num_workers=a.workers),
                desc=split,
            ):
                features.append(model(images.to(a.device)).cpu())
        features = torch.cat(features)
        if (
            features.shape != (len(data), 16, 1024)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Invalid spatial CXR targets.")
        saved = dict(
            features=features,
            representation=REPRESENTATION,
            hadm_ids=torch.tensor(data.ids.copy()),
            encoder_sha256=encoder_hash,
            metadata_sha256=sha256(a.data_dir / f"{split}.csv"),
            preprocessing="SYMILE adapter + JF checkpoint-era transform",
        )
        temporary = a.cache_dir / f"{split}.tmp"
        torch.save(saved, temporary)
        temporary.replace(a.cache_dir / f"{split}.pt")
        print(split, tuple(features.shape), a.cache_dir / f"{split}.pt")


if __name__ == "__main__":
    main()
