"""Shared imports: reuse PathGen data, generation, masking and metrics."""

from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
PATHGEN = ROOT.parent / "pathgen"
sys.path.insert(0, str(PATHGEN))
from Data.targets import TARGETS
from Utils.checkpoints import sha256
from Data.datasets import SymileDataset as SymileDataset
from Modules.diffusion_lit import DiffusionLit as DiffusionLit
from Utils.metrics import clinical_metrics as clinical_metrics
from Utils.checkpoints import DEFAULT_DATA as DEFAULT_DATA
from Utils.checkpoints import make_trainer as make_trainer
from Utils.checkpoints import record as record

DEFAULT_GENERATOR = PATHGEN / "runs/diffusion_width1024/version_0/checkpoints/best.ckpt"


def load_cache(folder, split, data_dir):
    if split not in ("train", "val"):
        raise ValueError("Only train/val caches are allowed.")
    saved = torch.load(
        Path(folder) / f"{split}.pt", map_location="cpu", weights_only=False
    )
    if saved["metadata_sha256"] != sha256(Path(data_dir) / f"{split}.csv"):
        raise ValueError("Metadata changed; regenerate synthesized embeddings.")
    if saved["targets"] != TARGETS:
        raise ValueError("Target order differs.")
    return saved


@torch.inference_mode()
def generate(model, batch, samples, rng):
    # No CXR or labels enter the conditioning or sampling computation.
    inputs = {
        k: v.to(model.device)
        for k, v in batch.items()
        if k in ("ecg", "labs", "labs_mask")
    }
    condition = model.condition(inputs)
    return (
        torch.stack(
            [
                model.normalizer.inverse(model.diffusion.sample(condition, rng))
                for _ in range(samples)
            ]
        )
        .mean(0)
        .cpu()
    )
