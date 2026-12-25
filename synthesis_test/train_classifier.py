"""Train only a new head on cached synthesized embeddings; generator stays fixed."""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
import lightning.pytorch as pl
from common import (
    ROOT,
    DEFAULT_DATA,
    load_cache,
    make_trainer,
    clinical_metrics,
    record,
)
from classifier import SynthesisClassifier


@torch.inference_mode()
def report(model, saved, output):
    model.eval().cpu()
    probabilities = torch.cat(
        [model(x).sigmoid() for x in saved["features"].split(256)]
    )
    frame, summary = clinical_metrics(
        probabilities, saved["labels"], saved["label_mask"]
    )
    import pandas as pd

    frame.to_csv(output / "validation_per_finding.csv", index=False)
    pd.DataFrame([dict(admissions=len(probabilities), **summary)]).to_csv(
        output / "validation_summary.csv", index=False
    )
    torch.save(
        dict(
            probabilities=probabilities,
            labels=saved["labels"],
            label_mask=saved["label_mask"],
            hadm_ids=saved["hadm_ids"],
        ),
        output / "validation_results.pt",
    )
    print("Best-checkpoint validation:", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache_dir", type=Path, default=ROOT / "cache")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output_dir", type=Path, default=ROOT / "runs/classifier")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    pl.seed_everything(a.seed, workers=True)
    train = load_cache(a.cache_dir, "train", a.data_dir)
    val = load_cache(a.cache_dir, "val", a.data_dir)
    if (
        train["generator_sha"] != val["generator_sha"]
        or train["samples"] != val["samples"]
    ):
        raise ValueError("Train/val generation settings differ.")
    model = SynthesisClassifier(train["generator_sha"], train["samples"], a.lr)
    if a.resume:
        old = torch.load(a.resume, map_location="cpu", weights_only=False)[
            "hyper_parameters"
        ]
        if dict(model.hparams) != old:
            raise ValueError("Resume settings differ.")
    loaders = [
        DataLoader(
            TensorDataset(s["features"], s["labels"], s["label_mask"]),
            batch_size=a.batch_size,
            shuffle=i == 0,
        )
        for i, s in enumerate([train, val])
    ]
    trainer, callback = make_trainer(
        a.output_dir, a.epochs, a.patience, "val_macro_AUROC", "max", a.device
    )
    out = Path(trainer.logger.log_dir)
    record(
        out / "settings.json",
        dict(vars(a), generator_sha=train["generator_sha"], samples=train["samples"]),
    )
    trainer.fit(model, *loaders, ckpt_path=str(a.resume) if a.resume else None)
    best = SynthesisClassifier.load_from_checkpoint(
        callback.best_model_path, map_location="cpu"
    )
    report(best, val, out)
    print("Best classifier:", callback.best_model_path)


if __name__ == "__main__":
    main()
