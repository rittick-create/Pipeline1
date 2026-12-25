"""Cache ECG + labs + ONE generated CXR per train/val admission, never test."""

import argparse
from pathlib import Path
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Data.datasets import SymileDataset
from Data.targets import TARGETS
from Data.synthetic_features import (
    DEFAULT_SYNTHETIC_CACHE,
    CACHE_FORMAT,
    generate_fusion_features,
)
from Modules.diffusion_lit import DiffusionLit
from Utils.checkpoints import DEFAULT_DATA, sha256, record


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusion_checkpoint", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_SYNTHETIC_CACHE)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.batch_size < 1:
        raise ValueError("Batch size must be positive.")
    pl.seed_everything(a.seed, workers=True)
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if (a.cache_dir / f"{split}.pt").exists():
            raise FileExistsError(
                "Cache exists; select a new --cache_dir to regenerate."
            )
    # No real CXR cache argument: these datasets load only ECG, labs and labels.
    datasets = [
        SymileDataset(a.data_dir, split, labels=True) for split in ("train", "val")
    ]
    if not set(datasets[0].metadata.subject_id).isdisjoint(
        set(datasets[1].metadata.subject_id)
    ):
        raise ValueError("Train and validation patients overlap.")
    model = (
        DiffusionLit.load_from_checkpoint(a.diffusion_checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    model.requires_grad_(False)
    source_hash = sha256(a.diffusion_checkpoint)
    for number, (split, data) in enumerate(zip(("train", "val"), datasets)):
        rng = torch.Generator(device=a.device).manual_seed(a.seed + number)
        rows, labels, masks, ids = [], [], [], []
        loader = DataLoader(
            data, batch_size=a.batch_size, shuffle=False, num_workers=a.workers
        )
        for batch in tqdm(
            loader, desc=f"Generate {split}: one CXR sample per admission"
        ):
            rows.append(generate_fusion_features(model, batch, rng))
            labels.append(batch["labels"])
            masks.append(batch["label_mask"])
            ids.append(batch["hadm_id"])
        features = torch.cat(rows)
        if features.shape != (len(data), 2304) or not torch.isfinite(features).all():
            raise ValueError("Invalid generated fusion features.")
        saved = dict(
            features=features,
            labels=torch.cat(labels),
            label_mask=torch.cat(masks),
            hadm_ids=torch.cat(ids),
            targets=TARGETS,
            format=CACHE_FORMAT,
            generator_sha=source_hash,
            metadata_sha256=sha256(a.data_dir / f"{split}.csv"),
            samples=1,
            inference_steps=100,
            eta=0,
            seed=a.seed,
            generation_batch_size=a.batch_size,
        )
        temporary = a.cache_dir / f"{split}.tmp"
        torch.save(saved, temporary)
        temporary.replace(a.cache_dir / f"{split}.pt")
        data.label_counts().to_csv(
            a.cache_dir / f"{split}_label_counts.csv", index=False
        )
        print("Saved", split, tuple(features.shape), a.cache_dir / f"{split}.pt")
    record(
        a.cache_dir / "settings.json",
        dict(vars(a), generator_sha=source_hash, samples=1),
    )


if __name__ == "__main__":
    main()
