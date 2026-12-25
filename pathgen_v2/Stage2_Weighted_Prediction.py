"""Fresh 70/30 classifier training on existing single-sample synthetic fusion caches."""

import argparse
from pathlib import Path
import torch
import pandas as pd
import lightning.pytorch as pl
from Data.synthetic_features import DEFAULT_SYNTHETIC_CACHE, synthetic_loaders
from Modules.diffusion_lit import DiffusionLit
from Modules.weighted_prediction_lit import WeightedPredictionLit
from Utils.checkpoints import DEFAULT_DATA, sha256, make_trainer, record
from Utils.metrics import clinical_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusion_checkpoint", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--synthetic_cache_dir", type=Path, default=DEFAULT_SYNTHETIC_CACHE)
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("runs/prediction_synthetic_weighted_70_30"),
    )
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    pl.seed_everything(a.seed, workers=True)
    source_hash = sha256(a.diffusion_checkpoint)
    cache_hashes = {
        s: sha256(a.synthetic_cache_dir / f"{s}.pt") for s in ("train", "val")
    }
    signature = ":".join(cache_hashes.values())
    loaders, val = synthetic_loaders(
        a.synthetic_cache_dir, a.data_dir, source_hash, a.batch_size, a.workers
    )
    if a.resume:
        model = WeightedPredictionLit.load_from_checkpoint(a.resume, map_location="cpu")
        if (
            model.hparams.generator_sha != source_hash
            or model.hparams.lr != a.lr
            or model.hparams.synthetic_cache_sha != signature
        ):
            raise ValueError("Resume checkpoint, cache, or learning rate differs.")
    else:
        generator = DiffusionLit.load_from_checkpoint(
            a.diffusion_checkpoint, map_location="cpu"
        )
        model = WeightedPredictionLit(
            dict(generator.hparams),
            lr=a.lr,
            generator_sha=source_hash,
            synthetic_cache_sha=signature,
        )
        model.generator.load_state_dict(generator.state_dict(), strict=True)
        del generator
    trainer, callback = make_trainer(
        a.output_dir, a.epochs, a.patience, "val_macro_AUROC", "max", a.device
    )
    output = Path(trainer.logger.log_dir)
    record(
        output / "settings.json",
        dict(
            vars(a),
            diffusion_checkpoint_sha=source_hash,
            training_source="synthetic",
            fusion_mode="weighted_logits",
            samples=1,
            cxr_logit_coefficient=0.7,
            ecg_labs_logit_coefficient=0.3,
            synthetic_cache_sha=cache_hashes,
        ),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    best = WeightedPredictionLit.load_from_checkpoint(
        callback.best_model_path, map_location="cpu"
    ).eval()
    with torch.inference_mode():
        probabilities = torch.cat(
            [best.head(x).sigmoid() for x in val["features"].split(256)]
        )
    findings, summary = clinical_metrics(
        probabilities, val["labels"], val["label_mask"]
    )
    findings.to_csv(output / "validation_per_finding.csv", index=False)
    pd.DataFrame([dict(admissions=len(probabilities), **summary)]).to_csv(
        output / "validation_summary.csv", index=False
    )
    torch.save(
        dict(
            probabilities=probabilities,
            labels=val["labels"],
            label_mask=val["label_mask"],
            hadm_ids=val["hadm_ids"],
        ),
        output / "validation_results.pt",
    )
    print("Best weighted classifier:", callback.best_model_path)
    print("Best-checkpoint validation:", summary)


if __name__ == "__main__":
    main()
