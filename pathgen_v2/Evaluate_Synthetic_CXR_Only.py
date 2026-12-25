"""Evaluate the new generated-CXR-only head: cached validation or explicit final test."""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Data.synthetic_features import DEFAULT_SYNTHETIC_CACHE, load_synthetic_cache
from Data.synthetic_cxr_only import cxr_only_features
from Modules.synthetic_cxr_only_lit import SyntheticCXROnlyLit
from Utils.checkpoints import DEFAULT_DATA, record, sha256
from Utils.synthetic_cxr_only import save_report


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--synthetic_cache_dir", type=Path, default=DEFAULT_SYNTHETIC_CACHE)
    p.add_argument(
        "--diffusion_checkpoint",
        type=Path,
        help="Required only for final test generation, must match the training cache generator.",
    )
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    model = SyntheticCXROnlyLit.load_from_checkpoint(
        a.checkpoint, map_location="cpu"
    ).eval()
    if a.split == "val":
        signature = ":".join(
            sha256(a.synthetic_cache_dir / f"{s}.pt") for s in ("train", "val")
        )
        if signature != model.hparams.synthetic_cache_sha:
            raise ValueError("Validation cache differs from classifier training.")
        saved = load_synthetic_cache(
            a.synthetic_cache_dir, "val", a.data_dir, model.hparams.generator_sha
        )
        saved["features"] = cxr_only_features(saved["features"])
    else:
        if a.diffusion_checkpoint is None:
            p.error("--split test requires --diffusion_checkpoint.")
        if sha256(a.diffusion_checkpoint) != model.hparams.generator_sha:
            raise ValueError("Test generator differs from classifier training.")
        # Imported only for explicit final testing, never for cached head training.
        from Modules.diffusion_lit import DiffusionLit
        from Models.representation import pool_cxr
        from Data.datasets import SymileDataset

        generator = (
            DiffusionLit.load_from_checkpoint(
                a.diffusion_checkpoint, map_location="cpu"
            )
            .to(a.device)
            .eval()
        )
        generator.requires_grad_(False)
        data = SymileDataset(a.data_dir, "test", labels=True, allow_test=True)
        rng = torch.Generator(device=a.device).manual_seed(a.seed)
        features, labels, masks, ids = [], [], [], []
        for batch in tqdm(
            DataLoader(data, batch_size=a.batch_size),
            desc="Final test: one synthesized CXR per admission",
        ):
            inputs = {k: batch[k].to(a.device) for k in ("ecg", "labs", "labs_mask")}
            features.append(pool_cxr(generator.synthesize(inputs, rng)).cpu())
            labels.append(batch["labels"])
            masks.append(batch["label_mask"])
            ids.append(batch["hadm_id"])
        saved = dict(
            features=torch.cat(features),
            labels=torch.cat(labels),
            label_mask=torch.cat(masks),
            hadm_ids=torch.cat(ids),
        )
    output = a.output_dir or Path("runs/synthetic_cxr_only_" + a.split)
    save_report(model, saved, output, "validation" if a.split == "val" else "test")
    record(
        output / "settings.json",
        dict(
            vars(a),
            generator_sha=model.hparams.generator_sha,
            samples=1,
            classifier_input="generated pooled CXR only",
        ),
    )


if __name__ == "__main__":
    main()
