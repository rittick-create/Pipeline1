"""Create one shared, CXR-free synthetic test feature cache for three classifiers."""

import argparse
from pathlib import Path
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Data.datasets import SymileDataset
from Data.targets import TARGETS
from Data.synthetic_features import CACHE_FORMAT, generate_fusion_features
from Modules.diffusion_lit import DiffusionLit
from Utils.checkpoints import DEFAULT_DATA, sha256, record

DEFAULT_TEST_CACHE = (
    Path(__file__).resolve().parent / "cache/fusion_synthetic_test_single"
)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusion_checkpoint", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_TEST_CACHE)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.batch_size < 1 or a.workers < 0:
        p.error("Batch size must be positive and worker count nonnegative.")
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "test.pt",
        "settings.json",
        "test_admissions.csv",
        "test_label_counts.csv",
    ):
        if (a.cache_dir / name).exists():
            raise FileExistsError(
                "Test cache/report already exists; select a new --cache_dir to regenerate."
            )
    pl.seed_everything(a.seed, workers=True)
    # No CXR cache argument; this dataset opens ECG/labs/IDs/labels only.
    # Its existing test selection retains label==1 with aligned admission/query IDs.
    data = SymileDataset(a.data_dir, "test", labels=True, allow_test=True)
    source_hash = sha256(a.diffusion_checkpoint)
    model = (
        DiffusionLit.load_from_checkpoint(a.diffusion_checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    model.requires_grad_(False)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    rows, labels, masks, ids = [], [], [], []
    loader = DataLoader(
        data, batch_size=a.batch_size, shuffle=False, num_workers=a.workers
    )
    for batch in tqdm(
        loader, desc="Generate shared test cache: one synthesized CXR per admission"
    ):
        # Exactly one sampling call; helper returns ECG1024 + labs256 + generated CXR1024.
        rows.append(generate_fusion_features(model, batch, rng))
        labels.append(batch["labels"])
        masks.append(batch["label_mask"])
        ids.append(batch["hadm_id"])
    features = torch.cat(rows)
    if features.shape != (len(data), 2304) or not torch.isfinite(features).all():
        raise ValueError("Invalid shared synthetic test features.")
    saved = dict(
        features=features,
        labels=torch.cat(labels),
        label_mask=torch.cat(masks),
        hadm_ids=torch.cat(ids),
        subject_ids=torch.tensor(data.metadata.subject_id.to_numpy().copy()),
        array_indices=torch.tensor(data.indices.copy()),
        targets=TARGETS,
        split="test",
        format=CACHE_FORMAT,
        generator_sha=source_hash,
        metadata_sha256=sha256(a.data_dir / "test.csv"),
        samples=1,
        inference_steps=100,
        eta=0,
        seed=a.seed,
        generation_batch_size=a.batch_size,
    )
    temporary = a.cache_dir / "test.tmp"
    torch.save(saved, temporary)
    temporary.replace(a.cache_dir / "test.pt")
    admissions = data.metadata[["subject_id", "hadm_id"]].copy()
    admissions.insert(0, "array_index", data.indices)
    admissions.to_csv(a.cache_dir / "test_admissions.csv", index=False)
    data.label_counts().to_csv(a.cache_dir / "test_label_counts.csv", index=False)
    record(
        a.cache_dir / "settings.json",
        dict(
            vars(a),
            generator_sha=source_hash,
            samples=1,
            split="test",
            admissions=len(data),
            feature_order="ECG[0:1024], labs[1024:1280], generated_CXR[1280:2304]",
        ),
    )
    print("Saved shared test features:", tuple(features.shape), a.cache_dir / "test.pt")
    print("Generated CXR only:", tuple(features[:, 1280:].shape))
    print(
        "Reuse this file for CXR-only, 70/30 weighted, and concatenation classifiers."
    )


if __name__ == "__main__":
    main()
