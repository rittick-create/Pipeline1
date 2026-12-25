from pathlib import Path
from Models.representation import REPRESENTATION, TARGET_SHAPE
import hashlib
import json
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import CSVLogger

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "symile-mimic/symile-mimic-aws"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "cache/cxr_spatial"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_trainer(output, epochs, patience, monitor, mode, device, accumulate=1):
    logger = CSVLogger(str(output), name="")
    checkpoint = ModelCheckpoint(
        dirpath=Path(logger.log_dir) / "checkpoints",
        filename="best",
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        save_last=True,
    )
    trainer = Trainer(
        accelerator=device,
        devices=1,
        max_epochs=epochs,
        logger=logger,
        callbacks=[
            checkpoint,
            EarlyStopping(monitor=monitor, mode=mode, patience=patience),
        ],
        precision="32-true",
        accumulate_grad_batches=accumulate,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        deterministic=True,
    )
    return trainer, checkpoint


def record(path, settings):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(
            dict(
                settings,
                representation=REPRESENTATION,
                conditioning="20 ECG + 1 lab",
                sampler="DDIM",
                inference_steps=100,
                eta=0,
            ),
            indent=2,
            default=str,
        )
    )


def check_cache(cache, data_root):
    # Stage 1/2 only: do not open test files here.
    for split in ("train", "val"):
        saved = torch.load(
            Path(cache) / f"{split}.pt", map_location="cpu", weights_only=False
        )
        if (
            saved.get("representation") != REPRESENTATION
            or tuple(saved["features"].shape[1:]) != TARGET_SHAPE
        ):
            raise ValueError(
                "V2 requires fresh 4x4 spatial CXR caches; pooled V1 caches cannot be reused."
            )
        if not torch.isfinite(saved["features"]).all():
            raise ValueError("Non-finite CXR targets.")
        if saved["metadata_sha256"] != sha256(Path(data_root) / f"{split}.csv"):
            raise ValueError(
                "Metadata changed since CXR cache creation; regenerate cache."
            )
    train = torch.load(Path(cache) / "train.pt", map_location="cpu", weights_only=False)
    val = torch.load(Path(cache) / "val.pt", map_location="cpu", weights_only=False)
    if train["encoder_sha256"] != val["encoder_sha256"]:
        raise ValueError("Train/val caches use different JF weights.")
    return train
