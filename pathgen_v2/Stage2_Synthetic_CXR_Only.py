"""Train a separate classifier on cached synthesized CXR features only."""

import argparse
from pathlib import Path
import lightning.pytorch as pl
from Data.synthetic_features import DEFAULT_SYNTHETIC_CACHE
from Data.synthetic_cxr_only import cxr_only_loaders
from Modules.synthetic_cxr_only_lit import SyntheticCXROnlyLit
from Utils.checkpoints import DEFAULT_DATA, sha256, record, make_trainer
from Utils.synthetic_cxr_only import save_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--diffusion_checkpoint",
        type=Path,
        required=True,
        help="Used only to verify the generator hash; weights are not loaded for head training.",
    )
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--synthetic_cache_dir", type=Path, default=DEFAULT_SYNTHETIC_CACHE)
    p.add_argument(
        "--output_dir", type=Path, default=Path("runs/prediction_synthetic_cxr_only")
    )
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    pl.seed_everything(a.seed, workers=True)
    source_hash = sha256(a.diffusion_checkpoint)
    hashes = {s: sha256(a.synthetic_cache_dir / f"{s}.pt") for s in ("train", "val")}
    signature = ":".join(hashes.values())
    loaders, val = cxr_only_loaders(
        a.synthetic_cache_dir, a.data_dir, source_hash, a.batch_size, a.workers
    )
    model = SyntheticCXROnlyLit(source_hash, signature, a.lr)
    if a.resume:
        old = SyntheticCXROnlyLit.load_from_checkpoint(a.resume, map_location="cpu")
        if dict(old.hparams) != dict(model.hparams):
            raise ValueError(
                "Resume generator, feature caches or learning rate differs."
            )
        model = old
    trainer, callback = make_trainer(
        a.output_dir, a.epochs, a.patience, "val_macro_AUROC", "max", a.device
    )
    output = Path(trainer.logger.log_dir)
    record(
        output / "settings.json",
        dict(
            vars(a),
            generator_sha=source_hash,
            synthetic_cache_sha=hashes,
            samples=1,
            classifier_input="generated pooled CXR only",
            input_features=1024,
        ),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    best = SyntheticCXROnlyLit.load_from_checkpoint(
        callback.best_model_path, map_location="cpu"
    )
    save_report(best, val, output, "validation")
    print("Best synthesized-CXR-only classifier:", callback.best_model_path)


if __name__ == "__main__":
    main()
