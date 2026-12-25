"""Local SYMILE inputs for reference distillation and matched CXR linear probing."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms as T
from .targets import TARGETS
from .augmentations import RobustTrainTransforms


class SymileDataset(Dataset):
    def __init__(self, root, split, stage, features_dir=None):
        if stage not in ("distillation", "classification"):
            raise ValueError("Unknown stage")
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown split")
        if split == "test" and stage != "classification":
            raise ValueError("SYMILE test data is reserved for Stage 3")
        root = Path(root)
        folder = root / "data_npy" / split
        ids = np.load(folder / f"hadm_id_{split}.npy", mmap_mode="r")
        self.metadata = pd.read_csv(root / f"{split}.csv")
        if not np.array_equal(ids.reshape(-1), self.metadata.hadm_id.to_numpy()):
            raise ValueError("CSV and NPY admission order differs")
        self.metadata["array_index"] = np.arange(len(ids))
        if split == "test":
            self.metadata = self.metadata.loc[self.metadata.label.eq(1)].copy()
            if not self.metadata.hadm_id.eq(self.metadata.label_hadm_id).all():
                raise ValueError("Mismatched clinical test admissions")
        self.metadata = self.metadata.reset_index(drop=True)
        if self.metadata.empty or self.metadata.hadm_id.duplicated().any():
            raise ValueError("Expected unique, nonempty clinical admissions")
        self.subject_ids = self.metadata.subject_id.to_numpy()
        self.indices = self.metadata.array_index.to_numpy()
        self.cxr = np.load(folder / f"cxr_{split}.npy", mmap_mode="r")
        self.stage = stage
        self.transform = (RobustTrainTransforms(224)
                          if stage == "distillation" and split == "train"
                          else T.Resize((224, 224), antialias=True))
        if stage == "distillation":
            cache = Path(features_dir) / split
            manifest = json.loads((cache / "manifest.json").read_text())
            if manifest["split"] != split:
                raise ValueError("Feature cache split differs")
            cached_ids = np.load(cache / "hadm_ids.npy")
            if not np.array_equal(cached_ids, ids.reshape(-1)):
                raise ValueError("Feature cache admissions differ from input arrays")
            self.ecg = np.load(cache / "ecg_features.npy", mmap_mode="r")
            self.labs = np.load(cache / "labs_features.npy", mmap_mode="r")
            if self.ecg.shape != (len(ids), 1024) or self.labs.shape != (len(ids), 256):
                raise ValueError("Incomplete feature cache")
        else:
            self.raw_labels = self.metadata[TARGETS].to_numpy(dtype=np.float32)
            if not (np.isnan(self.raw_labels) | np.isin(self.raw_labels, [-1, 0, 1])).all():
                raise ValueError("Unexpected clinical labels")
            self.mask = np.isin(self.raw_labels, [0, 1])
            self.labels = np.where(self.mask, self.raw_labels, 0).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        cxr = self.transform(torch.tensor(self.cxr[row], dtype=torch.float32))
        if self.stage == "distillation":
            return cxr, torch.tensor(self.ecg[row]), torch.tensor(self.labs[row])
        return {"cxr": cxr, "labels": torch.from_numpy(self.labels[index].copy()),
                "label_mask": torch.from_numpy(self.mask[index].copy()),
                "hadm_id": torch.tensor(int(self.metadata.hadm_id.iloc[index]))}

    def label_counts(self, limit=None):
        raw = self.raw_labels[:limit]
        return pd.DataFrame({"finding": TARGETS, "positive": (raw == 1).sum(0),
                             "negative": (raw == 0).sum(0),
                             "uncertain": (raw == -1).sum(0),
                             "unreported": np.isnan(raw).sum(0)})


class SymileDataModule(pl.LightningDataModule):
    def __init__(self, root, stage, features_dir=None, batch_size=4,
                 num_workers=0, seed=42, sample_limit=None):
        super().__init__()
        self.root, self.stage, self.features_dir = Path(root), stage, features_dir
        self.batch_size, self.num_workers = batch_size, num_workers
        self.seed, self.sample_limit = seed, sample_limit
        self.datasets = {}

    def setup(self, stage=None):
        splits = ("test",) if stage == "test" else ("train", "val")
        if stage == "test" and self.stage != "classification":
            raise ValueError("SYMILE test data is reserved for Stage 3")
        for split in splits:
            if split not in self.datasets:
                self.datasets[split] = SymileDataset(
                    self.root, split, self.stage, self.features_dir)
        if stage == "test":
            test_ids = set(self.datasets["test"].subject_ids)
            for split in ("train", "val"):
                patients = pd.read_csv(self.root / f"{split}.csv", usecols=["subject_id"])
                if test_ids & set(patients.subject_id):
                    raise ValueError("Test patients overlap with fitting cohorts")
        elif set(self.datasets["train"].subject_ids) & set(self.datasets["val"].subject_ids):
            raise ValueError("Training and validation patients overlap")

    def _loader(self, split):
        dataset = self.datasets[split]
        if self.sample_limit is not None:
            dataset = Subset(dataset, range(min(self.sample_limit, len(dataset))))
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=split == "train",
                          num_workers=self.num_workers, pin_memory=torch.cuda.is_available(),
                          generator=torch.Generator().manual_seed(self.seed),
                          drop_last=self.stage == "distillation" and split == "train")

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")
