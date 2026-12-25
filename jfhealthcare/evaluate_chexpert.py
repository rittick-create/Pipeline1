"""Evaluate the released JF Healthcare classifier on local CheXpert validation images."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "reference"))
from model.classifier import Classifier
from data.utils import transform as current_transform
from data.utils import fix_ratio

# Exact head order used by the released checkpoint.
TARGETS = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]


def checkpoint_era_transform(image, cfg):
    """Match data/dataset.py at commit 6fe16f2, where weights were released."""
    if cfg.use_equalizeHist:
        image = cv2.equalizeHist(image)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB).astype(np.float32)
    if cfg.fix_ratio:
        image = fix_ratio(image, cfg)
    else:
        image = cv2.resize(image, (cfg.width, cfg.height), interpolation=cv2.INTER_LINEAR)
    if cfg.gaussian_blur > 0:
        image = cv2.GaussianBlur(image, (cfg.gaussian_blur, cfg.gaussian_blur), 0)
    image -= cfg.pixel_mean
    if cfg.use_pixel_std:
        image /= cfg.pixel_std
    return image.transpose((2, 0, 1))


def model_config():
    settings = json.loads((PROJECT / "reference/config/example.json").read_text())
    # All parameters come from the JF checkpoint, so skip the ImageNet warm start.
    settings["pretrained"] = False
    return SimpleNamespace(**settings)


class CheXpertEvaluation(Dataset):
    def __init__(self, root, csv_path, cfg, preprocessing="checkpoint-era"):
        self.metadata = pd.read_csv(csv_path)
        self.cfg = cfg
        self.transform = checkpoint_era_transform if preprocessing == "checkpoint-era" else current_transform
        root = Path(root)
        self.paths = []
        for relative in self.metadata["Path"]:
            parts = Path(relative).parts
            if "valid" not in parts and "test" not in parts:
                raise ValueError("Provide an evaluation CSV containing valid/ or test/ paths")
            # Our download keeps validation images inside batch 1.
            candidates = [root / relative, root / Path(*parts[1:]),
                          root / "CheXpert-v1.0 batch 1 (validate & csv)" / Path(*parts[1:])]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Cannot locate {relative}")
            self.paths.append(path)
        self.raw_labels = self.metadata[TARGETS].to_numpy(dtype=np.float32)
        if not (np.isnan(self.raw_labels) | np.isin(self.raw_labels, [-1, 0, 1])).all():
            raise ValueError("Unexpected clinical labels")
        self.label_mask = np.isin(self.raw_labels, [0, 1])
        self.labels = np.where(self.label_mask, self.raw_labels, 0).astype(np.float32)
        if self.metadata.empty:
            raise ValueError("The evaluation table is empty")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(str(self.paths[index]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read {self.paths[index]}")
        # Use the selected historical or current source preprocessing sequence.
        image = torch.from_numpy(np.ascontiguousarray(self.transform(image, self.cfg)))
        return image


def load_model(checkpoint, cfg):
    model = Classifier(cfg)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "state_dict" in weights:
        weights = weights["state_dict"]
    if weights and all(key.startswith("module.") for key in weights):
        weights = {key.removeprefix("module."): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


def score_findings(predictions, dataset):
    rows = []
    for i, name in enumerate(TARGETS):
        valid = dataset.label_mask[:, i]
        y, p = dataset.labels[valid, i], predictions[valid, i]
        rows.append({
            "finding": name,
            "positive": int((dataset.raw_labels[:, i] == 1).sum()),
            "negative": int((dataset.raw_labels[:, i] == 0).sum()),
            "uncertain": int((dataset.raw_labels[:, i] == -1).sum()),
            "unreported": int(np.isnan(dataset.raw_labels[:, i]).sum()),
            "AP": float(average_precision_score(y, p)) if len(y) and y.sum() else np.nan,
            "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        })
    return pd.DataFrame(rows)



def save_study_results(predictions, dataset, output_dir):
    """Match reference/bin/roc.py's transform_csv_en and transform_csv rules."""
    table = dataset.metadata[["Path", *TARGETS]].copy()
    table["Study"] = table["Path"].str.rsplit("/", n=1).str[0]
    probability_columns = [f"probability_{name}" for name in TARGETS]
    table[probability_columns] = predictions
    groups = table.groupby("Study", sort=True)
    labels = groups[TARGETS].max()
    rules = ["min", "max", "mean", "mean", "mean"]
    probabilities = groups.agg(dict(zip(probability_columns, rules)))
    raw = labels.to_numpy(dtype=np.float32)
    valid = np.isin(raw, [0, 1])
    study_dataset = SimpleNamespace(raw_labels=raw, label_mask=valid,
                                    labels=np.where(valid, raw, 0))
    scores = score_findings(probabilities.to_numpy(), study_dataset)
    scores["README_AUROC"] = [0.8703, 0.9436, 0.9334, 0.9029, 0.9166]
    scores["AUROC_minus_README"] = scores["AUROC"] - scores["README_AUROC"]
    scores.to_csv(output_dir / "study_per_finding.csv", index=False)
    labels.join(probabilities).reset_index().to_csv(
        output_dir / "study_predictions.csv", index=False)
    summary = pd.DataFrame([{
        "evaluation_unit": "study", "studies": len(labels),
        "images": len(table), "macro_AP": scores.AP.mean(),
        "macro_AUROC": scores.AUROC.mean(),
        "README_macro_AUROC": scores.README_AUROC.mean(),
    }])
    summary.to_csv(output_dir / "study_summary.csv", index=False)
    return scores, summary


def main(args):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Download the JF checkpoint first: {args.checkpoint}")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    torch.set_num_threads(2)
    cfg = model_config()
    dataset = CheXpertEvaluation(args.data_dir, args.csv, cfg, args.preprocessing)
    device = torch.device(args.device)
    model = load_model(args.checkpoint, cfg).to(device)
    outputs = []
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, pin_memory=device.type == "cuda")
    with torch.inference_mode():
        for images in tqdm(loader, desc="CheXpert evaluation"):
            logits, _ = model(images.to(device))
            outputs.append(torch.cat(logits, dim=1).sigmoid().cpu().numpy())
    predictions = np.concatenate(outputs)
    if predictions.shape != (len(dataset), len(TARGETS)) or not np.isfinite(predictions).all():
        raise ValueError("Invalid prediction shape or values")
    scores = score_findings(predictions, dataset)
    summary = pd.DataFrame([{
        "model": "JF Healthcare DenseNet-121 single model",
        "evaluation_csv": str(args.csv.resolve()),
        "evaluation_unit": "image",
        "images": len(dataset), "findings": len(TARGETS),
        "macro_AP": scores.AP.mean(), "macro_AUROC": scores.AUROC.mean(),
        "AUROC_findings": int(scores.AUROC.notna().sum()),
    }])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    study_scores, study_summary = save_study_results(predictions, dataset, args.output_dir)
    scores.to_csv(args.output_dir / "per_finding.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    table = dataset.metadata.copy()
    for i, target in enumerate(TARGETS):
        table[f"probability_{target}"] = predictions[:, i]
    table.to_csv(args.output_dir / "predictions.csv", index=False)
    with open(args.checkpoint, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.output_dir / "evaluation_settings.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest,
        "config": vars(cfg), "targets": TARGETS, "device": str(device),
        "batch_size": args.batch_size, "csv": str(args.csv.resolve()),
        "preprocessing": args.preprocessing,
        "label_policy": "Only known 0/1 entries contribute to metrics",
        "source": (PROJECT / "SOURCE.md").read_text(),
    }, indent=2))
    print("\nPer-finding results\n", scores.to_string(index=False))
    print("\nSummary\n", summary.to_string(index=False))
    print("\nStudy-level comparison with README\n", study_scores.to_string(index=False))
    print("\nStudy summary\n", study_summary.to_string(index=False))
    print("\nResults saved to", args.output_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = PROJECT.parent / "chexpert/chexpertchestxrays-u20210408"
    parser.add_argument("--data_dir", type=Path, default=root)
    parser.add_argument("--csv", type=Path, default=root / "CheXpert-v1.0 batch 1 (validate & csv)/valid.csv")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "reference/config/pre_train.pth")
    parser.add_argument("--output_dir", type=Path, default=PROJECT / "results/chexpert_validation")
    parser.add_argument("--preprocessing", choices=["checkpoint-era", "current"], default="checkpoint-era")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
