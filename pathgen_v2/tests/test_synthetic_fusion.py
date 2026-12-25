"""Single-sample generation and cached fusion classifier contracts."""

import sys
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import lightning.pytorch as pl
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Data.synthetic_features import (
    generate_fusion_features,
    CachedFusionDataset,
    load_synthetic_cache,
    CACHE_FORMAT,
)
from Data.targets import TARGETS
from Modules.prediction_lit import PredictionLit
from Utils.checkpoints import sha256


class DummyECG(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def temporal_features(self, x):
        return x * self.weight


class SyntheticFusionContracts(unittest.TestCase):
    def test_one_sample_and_no_real_cxr_conditioning(self):
        ecg = torch.randn(2, 20, 1024)
        labs = torch.randn(2, 256)
        spatial = torch.randn(2, 16, 1024)
        encode = Mock(return_value=(ecg, labs))
        sampler = Mock(return_value=spatial)
        model = SimpleNamespace(
            training=False,
            device=torch.device("cpu"),
            encode=encode,
            conditioning=Mock(return_value=torch.zeros(2, 21, 1024)),
            normalizer=SimpleNamespace(inverse=lambda x: x),
            diffusion=SimpleNamespace(sample=sampler),
        )
        batch = dict(
            ecg=torch.randn(2, 12, 5000),
            labs=torch.randn(2, 50),
            labs_mask=torch.ones(2, 50),
            cxr=torch.full((2, 16, 1024), 999.0),
            labels=torch.ones(2, 14),
        )
        features = generate_fusion_features(
            model, batch, torch.Generator().manual_seed(3)
        )
        self.assertEqual(sampler.call_count, 1)
        self.assertEqual(set(encode.call_args.args[0]), {"ecg", "labs", "labs_mask"})
        torch.testing.assert_close(
            features, torch.cat([ecg.mean(1), labs, spatial.mean(1)], 1)
        )
        self.assertEqual(features.shape, (2, 2304))

    def test_cached_forward_trains_only_classifier(self):
        with patch("Modules.diffusion_lit.ECGFounderEncoder", DummyECG):
            model = PredictionLit(
                dict(width=32, layers=1, heads=4), training_source="synthetic"
            )
        model.train()
        self.assertFalse(model.generator.training)
        batch = dict(
            fusion_features=torch.randn(2, 2304),
            labels=torch.zeros(2, 14),
            label_mask=torch.ones(2, 14, dtype=torch.bool),
        )
        with patch.object(
            model.generator,
            "encode",
            side_effect=AssertionError("No encoder calls during cached training"),
        ):
            output = model(batch)
            loss = nn.functional.binary_cross_entropy_with_logits(
                output, batch["labels"]
            )
            loss.backward()
        self.assertGreater(float(model.head[0].weight.grad.abs().sum()), 0)
        self.assertTrue(
            all(
                p.grad is None and not p.requires_grad
                for p in model.generator.parameters()
            )
        )
        dataset = CachedFusionDataset(
            dict(
                features=batch["fusion_features"],
                labels=batch["labels"],
                label_mask=batch["label_mask"],
            )
        )
        self.assertEqual(set(dataset[0]), {"fusion_features", "labels", "label_mask"})

    def test_checkpoint_roundtrip(self):
        config = dict(width=32, layers=1, heads=4)
        with patch(
            "Modules.diffusion_lit.ECGFounderEncoder", DummyECG
        ), tempfile.TemporaryDirectory() as folder:
            model = PredictionLit(
                config,
                training_source="synthetic",
                synthetic_cache_sha="cache-signature",
            ).eval()
            path = Path(folder) / "synthetic.ckpt"
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    hyper_parameters=dict(model.hparams),
                    **{"pytorch-lightning_version": pl.__version__}
                ),
                path,
            )
            restored = PredictionLit.load_from_checkpoint(path).eval()
            batch = dict(fusion_features=torch.randn(2, 2304))
            torch.testing.assert_close(model(batch), restored(batch))
            self.assertEqual(restored.hparams.training_source, "synthetic")
            self.assertEqual(restored.hparams.synthetic_cache_sha, "cache-signature")
            legacy_hparams = dict(model.hparams)
            legacy_hparams.pop("training_source")
            legacy_hparams.pop("synthetic_cache_sha")
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    hyper_parameters=legacy_hparams,
                    **{"pytorch-lightning_version": pl.__version__}
                ),
                path,
            )
            legacy = PredictionLit.load_from_checkpoint(path)
            self.assertEqual(legacy.hparams.training_source, "real")

    def test_cache_provenance_and_single_sample_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.csv").write_text("subject_id,hadm_id\n1,10\n2,20\n")
            data = dict(
                features=torch.zeros(2, 2304),
                labels=torch.zeros(2, 14),
                label_mask=torch.ones(2, 14, dtype=torch.bool),
                hadm_ids=torch.tensor([10, 20]),
                targets=TARGETS,
                format=CACHE_FORMAT,
                samples=1,
                inference_steps=100,
                eta=0,
                generator_sha="generator",
                metadata_sha256=sha256(root / "train.csv"),
            )
            torch.save(data, root / "train.pt")
            self.assertEqual(
                load_synthetic_cache(root, "train", root, "generator")[
                    "features"
                ].shape,
                (2, 2304),
            )
            with self.assertRaisesRegex(ValueError, "different diffusion"):
                load_synthetic_cache(root, "train", root, "another")
            data["samples"] = 3
            torch.save(data, root / "train.pt")
            with self.assertRaisesRegex(ValueError, "single-sample"):
                load_synthetic_cache(root, "train", root, "generator")
            with self.assertRaises(ValueError):
                load_synthetic_cache(root, "test", root, "generator")


if __name__ == "__main__":
    unittest.main()
