"""Standalone proposed inference. Never loads real CXR or JF weights."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Modules.weighted_prediction_lit import WeightedPredictionLit as PredictionLit
from Models.representation import pool_cxr
from Data.datasets import SymileDataset
from Data.targets import TARGETS
from Utils.checkpoints import DEFAULT_DATA, record


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    model = (
        PredictionLit.load_from_checkpoint(args.checkpoint, map_location="cpu")
        .to(args.device)
        .eval()
    )
    synthetic_trained = model.hparams.training_source == "synthetic"
    if args.output_dir is None:
        args.output_dir = Path(
            "runs/proposed_inference_synthetic_weighted_70_30"
            if synthetic_trained
            else "runs/proposed_inference"
        )
    if args.samples is None:
        args.samples = 1 if synthetic_trained else 3
    if args.samples < 1 or (synthetic_trained and args.samples != 1):
        raise ValueError(
            "Synthetic-trained classifiers require --samples 1; sample count must be positive."
        )
    if model.hparams.baseline:
        raise ValueError("Expected the classifier trained with real CXR features.")
    data = SymileDataset(args.data_dir, args.split, allow_test=args.split == "test")
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    ids, predictions, generated = [], [], []
    for batch in tqdm(
        DataLoader(data, batch_size=args.batch_size), desc="ECG/labs-only inference"
    ):
        ids.append(batch["hadm_id"])
        batch = {key: value.to(args.device) for key, value in batch.items()}
        ecg_tokens, labs = model.generator.encode(batch)
        ecg = ecg_tokens.mean(dim=1)
        condition = model.generator.conditioning(ecg_tokens, labs)
        cxr = torch.stack(
            [
                model.generator.normalizer.inverse(
                    model.generator.diffusion.sample(condition, rng)
                )
                for _ in range(args.samples)
            ]
        ).mean(0)
        predictions.append(
            model.head(torch.cat([ecg, labs, pool_cxr(cxr)], dim=1)).sigmoid().cpu()
        )
        generated.append(cxr.cpu())
    probabilities = torch.cat(predictions)
    hadm_ids = torch.cat(ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(probabilities.numpy(), columns=TARGETS)
    table.insert(0, "hadm_id", hadm_ids.numpy())
    table.to_csv(args.output_dir / "predictions.csv", index=False)
    torch.save(
        dict(
            probabilities=probabilities,
            generated_cxr=torch.cat(generated),
            hadm_ids=hadm_ids,
            targets=TARGETS,
        ),
        args.output_dir / "predictions.pt",
    )
    record(args.output_dir / "settings.json", vars(args))
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
