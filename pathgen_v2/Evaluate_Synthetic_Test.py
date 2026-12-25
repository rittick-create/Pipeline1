"""Evaluate one synthetic-trained classifier on the shared, fixed test cache."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from Data.targets import TARGETS
from Data.synthetic_features import CACHE_FORMAT
from Utils.checkpoints import DEFAULT_DATA, sha256, record
from Utils.metrics import clinical_metrics

DEFAULT_TEST_CACHE = (
    Path(__file__).resolve().parent / "cache/fusion_synthetic_test_single"
)
CONDITIONS = ("cxr_only", "weighted_70_30", "concat")


def load_test_cache(cache_dir, data_dir):
    """Validate test provenance without opening any raw modality arrays."""
    saved = torch.load(
        Path(cache_dir) / "test.pt", map_location="cpu", weights_only=False
    )
    if (
        saved.get("split") != "test"
        or saved.get("format") != CACHE_FORMAT
        or saved.get("samples") != 1
        or saved.get("inference_steps") != 100
        or saved.get("eta") != 0
        or saved.get("targets") != TARGETS
    ):
        raise ValueError("Expected shared v2 single-sample synthetic test cache.")
    metadata_path = Path(data_dir) / "test.csv"
    if saved.get("metadata_sha256") != sha256(metadata_path):
        raise ValueError("Test metadata changed after cache creation.")
    metadata = pd.read_csv(metadata_path)
    indices = np.flatnonzero(metadata.label.to_numpy() == 1)
    selected = metadata.iloc[indices]
    if (
        selected.empty
        or selected.hadm_id.duplicated().any()
        or not selected.hadm_id.eq(selected.label_hadm_id).all()
    ):
        raise ValueError("Expected unique positive-aligned clinical test admissions.")
    for key, expected in (
        ("array_indices", indices),
        ("hadm_ids", selected.hadm_id.to_numpy()),
        ("subject_ids", selected.subject_id.to_numpy()),
    ):
        if not np.array_equal(saved[key].numpy(), expected):
            raise ValueError("Test cache admission ordering differs from metadata.")
    n = len(selected)
    if (
        saved["features"].shape != (n, 2304)
        or not torch.isfinite(saved["features"]).all()
        or saved["labels"].shape != (n, 14)
        or saved["label_mask"].shape != (n, 14)
        or saved["label_mask"].dtype != torch.bool
    ):
        raise ValueError("Invalid cached test feature/label shapes or values.")
    raw = selected[TARGETS].to_numpy(dtype=np.float32)
    expected_mask = np.isin(raw, [0, 1])
    if not np.array_equal(
        saved["label_mask"].numpy(), expected_mask
    ) or not np.array_equal(saved["labels"].numpy(), np.where(expected_mask, raw, 0)):
        raise ValueError("Cached test labels or masks differ from metadata.")
    return saved


def load_classifier(checkpoint, condition):
    if condition == "cxr_only":
        from Modules.synthetic_cxr_only_lit import SyntheticCXROnlyLit

        return SyntheticCXROnlyLit.load_from_checkpoint(checkpoint, map_location="cpu")
    if condition == "weighted_70_30":
        from Modules.weighted_prediction_lit import WeightedPredictionLit

        return WeightedPredictionLit.load_from_checkpoint(
            checkpoint, map_location="cpu"
        )
    if condition == "concat":
        from Modules.prediction_lit import PredictionLit

        model = PredictionLit.load_from_checkpoint(checkpoint, map_location="cpu")
        if model.hparams.baseline or model.hparams.training_source != "synthetic":
            raise ValueError(
                "Choose the concatenation classifier trained on synthesized CXR inputs."
            )
        return model
    raise ValueError("Unknown classifier condition.")


@torch.inference_mode()
def evaluate_classifier(
    checkpoint,
    condition,
    cache_dir=DEFAULT_TEST_CACHE,
    data_dir=DEFAULT_DATA,
    output_dir=None,
    batch_size=256,
    device="cpu",
):
    if condition not in CONDITIONS or batch_size < 1:
        raise ValueError("Choose a supported condition and positive batch size.")
    checkpoint, cache_dir = Path(checkpoint), Path(cache_dir)
    saved = load_test_cache(cache_dir, data_dir)
    model = load_classifier(checkpoint, condition).eval()
    if model.hparams.generator_sha != saved["generator_sha"]:
        raise ValueError(
            "Classifier and test cache use different diffusion checkpoints."
        )
    features = (
        saved["features"][:, 1280:] if condition == "cxr_only" else saved["features"]
    )
    # No generator, encoder or raw ECG/lab/CXR forward pass during evaluation.
    head = model.head.to(device).eval()
    probabilities = torch.cat(
        [head(x.to(device)).sigmoid().cpu() for x in features.split(batch_size)]
    )
    findings, metrics = clinical_metrics(
        probabilities, saved["labels"], saved["label_mask"]
    )
    summary = pd.DataFrame(
        [dict(condition=condition, admissions=len(features), **metrics)]
    )
    findings.insert(0, "condition", condition)
    output = (
        Path(output_dir)
        if output_dir is not None
        else Path("runs/synthetic_test_shared") / condition
    )
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "test_summary.csv", index=False)
    findings.to_csv(output / "test_per_finding.csv", index=False)
    raw = pd.read_csv(Path(data_dir) / "test.csv").iloc[saved["array_indices"].numpy()][
        TARGETS
    ]
    counts = pd.DataFrame(
        dict(
            finding=TARGETS,
            positive=(raw == 1).sum().to_numpy(),
            negative=(raw == 0).sum().to_numpy(),
            uncertain=(raw == -1).sum().to_numpy(),
            unreported=raw.isna().sum().to_numpy(),
        )
    )
    counts.to_csv(output / "test_label_counts.csv", index=False)
    torch.save(
        dict(
            probabilities=probabilities,
            labels=saved["labels"],
            label_mask=saved["label_mask"],
            hadm_ids=saved["hadm_ids"],
            condition=condition,
        ),
        output / "test_results.pt",
    )
    record(
        output / "settings.json",
        dict(
            checkpoint=str(checkpoint.resolve()),
            checkpoint_sha=sha256(checkpoint),
            condition=condition,
            cache_dir=str(cache_dir.resolve()),
            test_cache_sha=sha256(cache_dir / "test.pt"),
            generator_sha=saved["generator_sha"],
            samples=1,
            admissions=len(features),
            batch_size=batch_size,
            device=device,
        ),
    )
    print(summary.to_string(index=False))
    print("Saved test reports:", output.resolve())
    return summary, findings, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--cache_dir", type=Path, default=DEFAULT_TEST_CACHE)
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument(
        "--device",
        default="cpu",
        help="Only small head inference is needed; CPU is sufficient.",
    )
    a = p.parse_args()
    evaluate_classifier(**vars(a))


if __name__ == "__main__":
    main()
