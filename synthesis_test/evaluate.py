"""Evaluate the synthetic-CXR-only classifier on validation or final test."""

import argparse
from pathlib import Path
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from common import (
    ROOT,
    DEFAULT_DATA,
    DEFAULT_GENERATOR,
    DiffusionLit,
    SymileDataset,
    generate,
    sha256,
    clinical_metrics,
    record,
)
from classifier import SynthesisClassifier


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classifier_checkpoint", type=Path, required=True)
    p.add_argument("--diffusion_checkpoint", type=Path, default=DEFAULT_GENERATOR)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    head = (
        SynthesisClassifier.load_from_checkpoint(
            a.classifier_checkpoint, map_location="cpu"
        )
        .to(a.device)
        .eval()
    )
    if head.hparams.generator_sha != sha256(a.diffusion_checkpoint):
        raise ValueError("Diffusion checkpoint differs from classifier training.")
    generator = (
        DiffusionLit.load_from_checkpoint(a.diffusion_checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    data = SymileDataset(a.data_dir, a.split, labels=True, allow_test=a.split == "test")
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    predictions = []
    ys = []
    masks = []
    ids = []
    for batch in tqdm(
        DataLoader(data, batch_size=a.batch_size), desc=f"Synthetic-CXR-only {a.split}"
    ):
        x = generate(generator, batch, int(head.hparams.samples), rng)
        predictions.append(head(x.to(a.device)).sigmoid().cpu())
        ys.append(batch["labels"])
        masks.append(batch["label_mask"])
        ids.append(batch["hadm_id"])
    probabilities, y, mask, hadm = [torch.cat(v) for v in [predictions, ys, masks, ids]]
    frame, summary = clinical_metrics(probabilities, y, mask)
    output = a.output_dir or ROOT / f"runs/{a.split}_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_finding.csv", index=False)
    pd.DataFrame([dict(split=a.split, admissions=len(data), **summary)]).to_csv(
        output / "summary.csv", index=False
    )
    data.label_counts().to_csv(output / "label_counts.csv", index=False)
    torch.save(
        dict(probabilities=probabilities, labels=y, label_mask=mask, hadm_ids=hadm),
        output / "results.pt",
    )
    record(
        output / "settings.json",
        dict(
            vars(a),
            samples=head.hparams.samples,
            generator_sha=head.hparams.generator_sha,
        ),
    )
    print(summary)


if __name__ == "__main__":
    main()
