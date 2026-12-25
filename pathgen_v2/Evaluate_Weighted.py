"""Final test: baseline, proposed CXR-free inference, and real-CXR reference.

Real CXR arrays are opened only in the reference branch, after proposed inference.
The same trained fusion checkpoint is used for proposed and reference conditions.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from Modules.prediction_lit import PredictionLit
from Modules.weighted_prediction_lit import WeightedPredictionLit
from Models.representation import pool_cxr
from Models.cxr_encoder import JFCXREncoder, DEFAULT_JF
from Data.cxr_preprocessing import preprocess_symile_cxr
from Data.datasets import SymileDataset
from Utils.metrics import clinical_metrics
from Utils.checkpoints import DEFAULT_DATA, record, sha256


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction_checkpoint", type=Path, required=True)
    p.add_argument("--baseline_checkpoint", type=Path, required=True)
    p.add_argument("--cxr_checkpoint", type=Path, default=DEFAULT_JF)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    model = (
        WeightedPredictionLit.load_from_checkpoint(
            a.prediction_checkpoint, map_location="cpu"
        )
        .to(a.device)
        .eval()
    )
    synthetic_trained = model.hparams.training_source == "synthetic"
    if a.output_dir is None:
        a.output_dir = Path(
            "runs/final_test_synthetic_weighted_70_30"
            if synthetic_trained
            else "runs/final_test"
        )
    if a.samples is None:
        a.samples = 1 if synthetic_trained else 3
    if a.samples < 1 or (synthetic_trained and a.samples != 1):
        raise ValueError(
            "Synthetic-trained classifiers require --samples 1; sample count must be positive."
        )
    if model.hparams.baseline:
        raise ValueError("Expected full-modality-trained fusion checkpoint.")
    data = SymileDataset(a.data_dir, "test", labels=True, allow_test=True)
    loader = DataLoader(data, batch_size=a.batch_size, shuffle=False)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    results = {}
    labels = []
    masks = []
    ids = []
    predictions = []
    for batch in tqdm(loader, desc="Proposed: no real CXR"):
        labels.append(batch["labels"])
        masks.append(batch["label_mask"])
        ids.append(batch["hadm_id"])
        device_batch = {k: v.to(a.device) for k, v in batch.items()}
        # Average generated embeddings, then classify once (same policy as validation).
        ecg_tokens, labs = model.generator.encode(device_batch)
        ecg = ecg_tokens.mean(dim=1)
        condition = model.generator.conditioning(ecg_tokens, labs)
        cxr = torch.stack(
            [
                model.generator.normalizer.inverse(
                    model.generator.diffusion.sample(condition, rng)
                )
                for _ in range(a.samples)
            ]
        ).mean(0)
        predictions.append(
            model.head(torch.cat([ecg, labs, pool_cxr(cxr)], 1)).sigmoid().cpu()
        )
    results["proposed"] = torch.cat(predictions)
    y, mask, hadm = torch.cat(labels), torch.cat(masks), torch.cat(ids)
    baseline = (
        PredictionLit.load_from_checkpoint(a.baseline_checkpoint, map_location="cpu")
        .to(a.device)
        .eval()
    )
    if (
        not baseline.hparams.baseline
        or baseline.hparams.generator_sha != model.hparams.generator_sha
    ):
        raise ValueError("Baseline must use the same Stage 1 encoders.")
    predictions = []
    for batch in tqdm(loader, desc="Baseline: ECG + labs"):
        predictions.append(
            baseline({k: v.to(a.device) for k, v in batch.items()}).sigmoid().cpu()
        )
    results["baseline"] = torch.cat(predictions)
    del baseline
    # This branch alone uses real test CXR. It is a separately labelled reference.
    if sha256(a.cxr_checkpoint) != model.generator.hparams.target_encoder_sha:
        raise ValueError(
            "Reference teacher checkpoint differs from the generation target."
        )
    jf = JFCXREncoder()
    jf.initialize(a.cxr_checkpoint)
    jf.eval().to(a.device)
    images = np.load(a.data_dir / "data_npy/test/cxr_test.npy", mmap_mode="r")
    predictions = []
    offset = 0
    for batch in tqdm(loader, desc="Reference: real ECG + labs + CXR"):
        rows = data.indices[offset : offset + len(batch["ecg"])]
        offset += len(rows)
        cxr = torch.stack(
            [torch.from_numpy(preprocess_symile_cxr(images[row])) for row in rows]
        ).to(a.device)
        device_batch = {k: v.to(a.device) for k, v in batch.items()}
        device_batch["cxr"] = jf(cxr)
        predictions.append(model(device_batch, mode="real").sigmoid().cpu())
    results["reference"] = torch.cat(predictions)
    summaries = []
    findings = []
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name, probabilities in results.items():
        frame, summary = clinical_metrics(probabilities, y, mask)
        frame.insert(0, "condition", name)
        findings.append(frame)
        summaries.append(dict(condition=name, admissions=len(data), **summary))
    pd.DataFrame(summaries).to_csv(a.output_dir / "test_summary.csv", index=False)
    pd.concat(findings).to_csv(a.output_dir / "test_per_finding.csv", index=False)
    data.label_counts().to_csv(a.output_dir / "test_label_counts.csv", index=False)
    torch.save(
        dict(probabilities=results, labels=y, label_mask=mask, hadm_ids=hadm),
        a.output_dir / "test_results.pt",
    )
    table = pd.DataFrame(summaries).set_index("condition")
    differences = []
    for other in ("baseline", "reference"):
        differences.append(
            dict(
                comparison="proposed_minus_" + other,
                delta_macro_AP=table.loc["proposed", "macro_AP"]
                - table.loc[other, "macro_AP"],
                delta_macro_AUROC=table.loc["proposed", "macro_AUROC"]
                - table.loc[other, "macro_AUROC"],
            )
        )
    pd.DataFrame(differences).to_csv(a.output_dir / "test_differences.csv", index=False)
    record(a.output_dir / "settings.json", vars(a))
    print(table.to_string())


if __name__ == "__main__":
    main()
