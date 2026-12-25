"""Validate generated embeddings against real paired targets (never test)."""

import argparse
from pathlib import Path
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Modules.diffusion_lit import DiffusionLit
from Data.datasets import SymileDataset
from Utils.metrics import embedding_metrics
from Utils.checkpoints import DEFAULT_DATA, DEFAULT_CACHE, check_cache, record


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument(
        "--output_dir", type=Path, default=Path("runs/generation_validation")
    )
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.samples < 1:
        raise ValueError("samples must be positive.")
    model = (
        DiffusionLit.load_from_checkpoint(a.checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    cache = check_cache(a.cache_dir, a.data_dir)
    if cache["encoder_sha256"] != model.hparams.target_encoder_sha:
        raise ValueError("Teacher mismatch.")
    data = SymileDataset(a.data_dir, "val", a.cache_dir / "val.pt")
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    generated = []
    actual = []
    ids = []
    variation = []
    for batch in tqdm(
        DataLoader(data, batch_size=a.batch_size),
        desc="Generating validation CXR embeddings",
    ):
        actual.append(batch.pop("cxr"))
        ids.append(batch["hadm_id"])
        batch = {k: v.to(a.device) for k, v in batch.items()}
        samples = torch.stack([model.synthesize(batch, rng) for _ in range(a.samples)])
        generated.append(samples.mean(0).cpu())
        variation.append(samples.std(0, unbiased=False).mean(1).cpu())
    generated, actual, ids = torch.cat(generated), torch.cat(actual), torch.cat(ids)
    frame = embedding_metrics(generated, actual, model.normalizer.scale)
    frame.insert(0, "hadm_id", ids.numpy())
    frame["sample_std"] = torch.cat(variation).numpy()
    mean_reference = model.normalizer.mean.cpu().expand_as(actual)
    baseline = embedding_metrics(mean_reference, actual, model.normalizer.scale)
    summary = pd.DataFrame(
        [
            dict(
                method="diffusion_sample_mean",
                **frame.drop(columns="hadm_id").mean().to_dict(),
            ),
            dict(method="training_mean_reference", **baseline.mean().to_dict()),
        ]
    )
    a.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.output_dir / "validation_per_admission.csv", index=False)
    summary.to_csv(a.output_dir / "validation_summary.csv", index=False)
    torch.save(
        dict(generated=generated, real=actual, hadm_ids=ids),
        a.output_dir / "validation_embeddings.pt",
    )
    record(a.output_dir / "settings.json", vars(a))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
