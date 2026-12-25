"""Generate synthetic-only classifier inputs for train and validation, never test."""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from common import (
    ROOT,
    DEFAULT_DATA,
    DEFAULT_GENERATOR,
    DiffusionLit,
    SymileDataset,
    TARGETS,
    generate,
    sha256,
    record,
)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusion_checkpoint", type=Path, default=DEFAULT_GENERATOR)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=ROOT / "cache")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.samples < 1:
        raise ValueError("samples must be positive.")
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        if (a.cache_dir / f"{split}.pt").exists():
            raise FileExistsError(
                "Cache already exists; choose a new --cache_dir to regenerate."
            )
    source_hash = sha256(a.diffusion_checkpoint)
    model = (
        DiffusionLit.load_from_checkpoint(a.diffusion_checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    model.requires_grad_(False)
    for number, split in enumerate(("train", "val")):
        data = SymileDataset(a.data_dir, split, labels=True)
        if number == 0:
            training_patients = set(data.metadata.subject_id)
        elif not training_patients.isdisjoint(set(data.metadata.subject_id)):
            raise ValueError("Train/val patients overlap.")
        rng = torch.Generator(device=a.device).manual_seed(a.seed + number)
        rows = []
        labels = []
        masks = []
        ids = []
        for batch in tqdm(
            DataLoader(data, batch_size=a.batch_size, shuffle=False),
            desc=f"Synthesize {split}",
        ):
            rows.append(generate(model, batch, a.samples, rng))
            labels.append(batch["labels"])
            masks.append(batch["label_mask"])
            ids.append(batch["hadm_id"])
        features = torch.cat(rows)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite synthesized features.")
        result = dict(
            features=features,
            labels=torch.cat(labels),
            label_mask=torch.cat(masks),
            hadm_ids=torch.cat(ids),
            targets=TARGETS,
            generator_sha=source_hash,
            samples=a.samples,
            metadata_sha256=sha256(a.data_dir / f"{split}.csv"),
        )
        temporary = a.cache_dir / f"{split}.tmp"
        torch.save(result, temporary)
        temporary.replace(a.cache_dir / f"{split}.pt")
        data.label_counts().to_csv(
            a.cache_dir / f"{split}_label_counts.csv", index=False
        )
        print("Saved", split, tuple(features.shape))
    record(a.cache_dir / "settings.json", dict(vars(a), generator_sha=source_hash))


if __name__ == "__main__":
    main()
