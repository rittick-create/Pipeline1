"""Train the fusion head on REAL CXR features, or a separate ECG/labs baseline."""

import argparse
from pathlib import Path
import lightning.pytorch as pl
from Modules.diffusion_lit import DiffusionLit
from Modules.prediction_lit import PredictionLit
from Data.data_modules import training_loaders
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
    p.add_argument("--baseline", action="store_true")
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
    if not a.baseline:
        cache = check_cache(a.cache_dir, a.data_dir)
        if cache["encoder_sha256"] != generator.hparams.target_encoder_sha:
            raise ValueError("CXR teacher differs from diffusion training.")
    source_hash = sha256(a.diffusion_checkpoint)
    if a.resume:
        model = PredictionLit.load_from_checkpoint(a.resume, map_location="cpu")
        if (
            model.hparams.generator_sha != source_hash
            or model.hparams.baseline != a.baseline
            or model.hparams.lr != a.lr
        ):
            raise ValueError("Resume classifier configuration differs.")
    else:
        model = PredictionLit(dict(generator.hparams), a.baseline, a.lr, source_hash)
        model.generator.load_state_dict(generator.state_dict(), strict=True)
    del generator
    loaders = training_loaders(
        a.data_dir,
        a.cache_dir,
        a.batch_size,
        a.workers,
        labels=True,
        use_cxr=not a.baseline,
    )
    output = a.output_dir or Path("runs/baseline" if a.baseline else "runs/prediction")
    trainer, callback = make_trainer(
        output, a.epochs, a.patience, "val_macro_AUROC", "max", a.device
    )
    record(
        Path(trainer.logger.log_dir) / "settings.json",
        dict(vars(a), diffusion_checkpoint_sha=source_hash),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    print("Best prediction checkpoint:", callback.best_model_path)


if __name__ == "__main__":
    main()
