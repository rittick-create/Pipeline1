"""Stage-aware admissions: test is allowed only for final evaluation.

The proposed inference mode never opens CXR arrays or cached real embeddings.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .ecg_preprocessing import preprocess_ecg
from .targets import TARGETS
from Models.representation import REPRESENTATION, TARGET_SHAPE


class SymileDataset(Dataset):
    def __init__(self, root, split, cxr_cache=None, labels=False, allow_test=False):
        if split not in ("train", "val", "test") or (
            split == "test" and not allow_test
        ):
            raise ValueError("Test is reserved for final evaluation.")
        root = Path(root)
        folder = root / "data_npy" / split
        ids = np.load(folder / f"hadm_id_{split}.npy", mmap_mode="r").reshape(-1)
        metadata = pd.read_csv(root / f"{split}.csv")
        if not np.array_equal(ids, metadata.hadm_id.to_numpy()):
            raise ValueError("NPY and CSV admission ordering differs.")
        self.indices = np.arange(len(ids))
        if split == "test":
            self.indices = np.flatnonzero(metadata.label.to_numpy() == 1)
            selected = metadata.iloc[self.indices]
            if not selected.hadm_id.eq(selected.label_hadm_id).all():
                raise ValueError("Test retrieval positives mismatch.")
        self.metadata = metadata.iloc[self.indices].reset_index(drop=True)
        if self.metadata.hadm_id.duplicated().any() or self.metadata.empty:
            raise ValueError("Clinical admissions must be unique and nonempty.")
        self.ecg = np.load(folder / f"ecg_{split}.npy", mmap_mode="r")
        self.labs = np.load(folder / f"labs_percentiles_{split}.npy", mmap_mode="r")
        self.observed = np.load(folder / f"labs_missingness_{split}.npy", mmap_mode="r")
        self.cxr = None
        if cxr_cache is not None:
            saved = torch.load(cxr_cache, map_location="cpu", weights_only=False)
            if not np.array_equal(
                saved["hadm_ids"].numpy(), self.metadata.hadm_id.to_numpy()
            ):
                raise ValueError("CXR cache admission ordering mismatch.")
            if saved.get("representation") != REPRESENTATION or tuple(
                saved["features"].shape
            ) != (len(self.metadata), *TARGET_SHAPE):
                raise ValueError(
                    "Expected V2 spatial CXR cache, not V1 pooled features."
                )
            self.cxr = saved["features"]
        self.labels = labels
        if labels:
            self.raw = self.metadata[TARGETS].to_numpy(dtype=np.float32)
            if not (np.isnan(self.raw) | np.isin(self.raw, [-1, 0, 1])).all():
                raise ValueError("Unexpected clinical label value.")
            self.mask = np.isin(self.raw, [0, 1])
            self.y = np.where(self.mask, self.raw, 0).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = int(self.indices[i])
        observed = np.array(self.observed[row], dtype=np.float32)
        labs = np.where(observed.astype(bool), self.labs[row], 0).astype(np.float32)
        result = dict(
            ecg=torch.from_numpy(preprocess_ecg(self.ecg[row])),
            labs=torch.from_numpy(labs),
            labs_mask=torch.from_numpy(observed),
            hadm_id=torch.tensor(int(self.metadata.hadm_id.iloc[i])),
        )
        if self.cxr is not None:
            result["cxr"] = self.cxr[i]
        if self.labels:
            result.update(
                labels=torch.from_numpy(self.y[i].copy()),
                label_mask=torch.from_numpy(self.mask[i].copy()),
            )
        return result

    def label_counts(self):
        return pd.DataFrame(
            dict(
                finding=TARGETS,
                positive=(self.raw == 1).sum(0),
                negative=(self.raw == 0).sum(0),
                uncertain=(self.raw == -1).sum(0),
                unreported=np.isnan(self.raw).sum(0),
            )
        )
