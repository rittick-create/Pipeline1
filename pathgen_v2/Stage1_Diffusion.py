"""Jointly fine-tune ECGFounder, train labs from scratch and train diffusion."""

import argparse
from pathlib import Path
import lightning.pytorch as pl
from Modules.diffusion_lit import DiffusionLit
from Data.data_modules import training_loaders
from Models.ecg_encoder import DEFAULT_ECG
from Utils.checkpoints import (
    DEFAULT_DATA,
    DEFAULT_CACHE,
    check_cache,
    make_trainer,
    record,
    sha256,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--ecg_checkpoint", type=Path, default=DEFAULT_ECG)
    p.add_argument("--output_dir", type=Path, default=Path("runs/diffusion"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--timesteps", type=int, choices=[1000], default=1000)
    p.add_argument("--width", type=int, choices=[1024], default=1024)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ecg_lr", type=float, default=1e-5)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    pl.seed_everything(a.seed, workers=True)
    cache = check_cache(a.cache_dir, a.data_dir)
    config = {
        k: getattr(a, k)
        for k in ["width", "layers", "heads", "dropout", "timesteps", "lr", "ecg_lr"]
    }
    config["target_encoder_sha"] = cache["encoder_sha256"]
    if a.resume:
        model = DiffusionLit.load_from_checkpoint(a.resume, map_location="cpu")
        if dict(model.hparams) != config:
            raise ValueError(
                "Resume configuration differs; use the original architecture and learning rates."
            )
    else:
        model = DiffusionLit(**config)
        model.ecg.initialize(a.ecg_checkpoint)
        model.normalizer.fit(cache["features"])
    loaders = training_loaders(a.data_dir, a.cache_dir, a.batch_size, a.workers)
    trainer, callback = make_trainer(
        a.output_dir,
        a.epochs,
        a.patience,
        "val_noise_loss",
        "min",
        a.device,
        a.accumulate,
    )
    record(
        Path(trainer.logger.log_dir) / "settings.json",
        dict(
            vars(a),
            target_encoder_sha=cache["encoder_sha256"],
            ecg_checkpoint_sha=sha256(a.ecg_checkpoint),
        ),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    print("Best diffusion checkpoint:", callback.best_model_path)


if __name__ == "__main__":
    main()
