"""Train real-CXR fusion, single-sample synthetic fusion, or ECG/labs baseline."""

import argparse
from pathlib import Path
import lightning.pytorch as pl
from Modules.diffusion_lit import DiffusionLit
from Modules.prediction_lit import PredictionLit
from Data.data_modules import training_loaders
from Data.synthetic_features import DEFAULT_SYNTHETIC_CACHE, synthetic_loaders
from Utils.metrics import clinical_metrics
import torch
import pandas as pd
from Utils.checkpoints import (
    DEFAULT_DATA,
    DEFAULT_CACHE,
    make_trainer,
    check_cache,
    record,
    sha256,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diffusion_checkpoint", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output_dir", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--baseline", action="store_true")
    modes.add_argument(
        "--synthetic",
        action="store_true",
        help="Train and validate on cached one-sample generated CXR + ECG + labs.",
    )
    p.add_argument("--synthetic_cache_dir", type=Path, default=DEFAULT_SYNTHETIC_CACHE)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    pl.seed_everything(a.seed, workers=True)
    generator = DiffusionLit.load_from_checkpoint(
        a.diffusion_checkpoint, map_location="cpu"
    )
    if not a.baseline and not a.synthetic:
        cache = check_cache(a.cache_dir, a.data_dir)
        if cache["encoder_sha256"] != generator.hparams.target_encoder_sha:
            raise ValueError("CXR teacher differs from diffusion training.")
    source_hash = sha256(a.diffusion_checkpoint)
    cache_hashes = (
        {
            split: sha256(a.synthetic_cache_dir / f"{split}.pt")
            for split in ("train", "val")
        }
        if a.synthetic
        else {}
    )
    cache_signature = ":".join(cache_hashes.values())
    if a.resume:
        model = PredictionLit.load_from_checkpoint(a.resume, map_location="cpu")
        if (
            model.hparams.generator_sha != source_hash
            or model.hparams.baseline != a.baseline
            or model.hparams.lr != a.lr
            or model.hparams.training_source != ("synthetic" if a.synthetic else "real")
            or model.hparams.synthetic_cache_sha != cache_signature
        ):
            raise ValueError("Resume classifier configuration differs.")
    else:
        model = PredictionLit(
            dict(generator.hparams),
            a.baseline,
            a.lr,
            source_hash,
            training_source="synthetic" if a.synthetic else "real",
            synthetic_cache_sha=cache_signature,
        )
        model.generator.load_state_dict(generator.state_dict(), strict=True)
    del generator
    validation_cache = None
    if a.synthetic:
        loaders, validation_cache = synthetic_loaders(
            a.synthetic_cache_dir, a.data_dir, source_hash, a.batch_size, a.workers
        )
    else:
        loaders = training_loaders(
            a.data_dir,
            a.cache_dir,
            a.batch_size,
            a.workers,
            labels=True,
            use_cxr=not a.baseline,
        )
    default_output = (
        "runs/prediction_synthetic_single"
        if a.synthetic
        else ("runs/baseline" if a.baseline else "runs/prediction")
    )
    output = a.output_dir or Path(default_output)
    trainer, callback = make_trainer(
        output, a.epochs, a.patience, "val_macro_AUROC", "max", a.device
    )
    record(
        Path(trainer.logger.log_dir) / "settings.json",
        dict(
            vars(a),
            diffusion_checkpoint_sha=source_hash,
            training_source=model.hparams.training_source,
            samples=1 if a.synthetic else None,
            synthetic_cache_sha=cache_hashes,
        ),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    print("Best prediction checkpoint:", callback.best_model_path)
    if validation_cache is not None:
        # The head is evaluated directly on the identical fixed validation cache.
        best = PredictionLit.load_from_checkpoint(
            callback.best_model_path, map_location="cpu"
        ).eval()
        with torch.inference_mode():
            probabilities = torch.cat(
                [
                    best.head(x).sigmoid()
                    for x in validation_cache["features"].split(256)
                ]
            )
        findings, summary = clinical_metrics(
            probabilities, validation_cache["labels"], validation_cache["label_mask"]
        )
        out = Path(trainer.logger.log_dir)
        findings.to_csv(out / "validation_per_finding.csv", index=False)
        pd.DataFrame([dict(admissions=len(probabilities), **summary)]).to_csv(
            out / "validation_summary.csv", index=False
        )
        torch.save(
            dict(
                probabilities=probabilities,
                labels=validation_cache["labels"],
                label_mask=validation_cache["label_mask"],
                hadm_ids=validation_cache["hadm_ids"],
            ),
            out / "validation_results.pt",
        )
        print("Best-checkpoint generated-input validation:", summary)


if __name__ == "__main__":
    main()
