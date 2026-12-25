"""Synthetic contract checks; no dataset extraction or clinical training."""

import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Models.diffusion import GaussianDiffusion
from Models.denoiser import Denoiser
from Models.conditioning import Conditioning
from Models.representation import pool_cxr
from Utils.normalization import FeatureNormalizer
from Utils.metrics import clinical_metrics, embedding_metrics
from Data.datasets import SymileDataset

torch.set_num_threads(2)


class ZeroNoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, t, c):
        self.calls.append(int(t[0]))
        return torch.zeros_like(x)


class Contracts(unittest.TestCase):
    def test_spatial_shapes_and_condition_gradients(self):
        torch.manual_seed(4)
        conditioning = Conditioning(width=32)
        model = Denoiser(width=32, layers=1, heads=4, dropout=0).eval()
        ecg = torch.randn(2, 20, 1024, requires_grad=True)
        labs = torch.randn(2, 256, requires_grad=True)
        c = conditioning(ecg, labs)
        self.assertEqual(c.shape, (2, 21, 32))
        x = torch.randn(2, 16, 1024)
        t = torch.tensor([2, 999])
        predicted = model(x, t, c)
        self.assertEqual(predicted.shape, x.shape)
        changed = c.detach().clone()
        changed[1] += 20
        torch.testing.assert_close(predicted[0], model(x, t, changed)[0])
        loss = GaussianDiffusion(model).p_losses(x, c, t, torch.randn_like(x))
        loss.backward()
        for gradient in [
            ecg.grad,
            labs.grad,
            conditioning.ecg_position.grad,
            model.spatial_position.grad,
        ]:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_forward_and_ddim_equations(self):
        class KnownNoise(nn.Module):
            def forward(self, x, t, c):
                return noise

        clean = torch.randn(2, 16, 1024)
        noise = torch.randn_like(clean)
        d = GaussianDiffusion(KnownNoise())
        t = torch.tensor([999, 500])
        q = d.q_sample(clean, t, noise)
        for i in range(2):
            torch.testing.assert_close(
                q[i],
                d.sqrt_cumulative[t[i]] * clean[i] + d.sqrt_one_minus[t[i]] * noise[i],
            )
        noisy = d.q_sample(clean, torch.tensor([500, 500]), noise)
        expected = d.sqrt_cumulative[400] * clean + d.sqrt_one_minus[400] * noise
        torch.testing.assert_close(d.ddim_step(noisy, None, 500, 400), expected)
        torch.testing.assert_close(d.ddim_step(noisy, None, 500, -1), clean)

    def test_exact_100_ddim_calls_and_seed(self):
        m = ZeroNoise()
        d = GaussianDiffusion(m).eval()
        c = torch.zeros(1, 21, 32)
        one = d.sample(c, torch.Generator().manual_seed(8))
        self.assertEqual(len(m.calls), 100)
        self.assertEqual(m.calls[0], 999)
        self.assertEqual(m.calls[-1], 0)
        self.assertEqual(len(set(m.calls)), 100)
        self.assertTrue(all(a > b for a, b in zip(m.calls, m.calls[1:])))
        two = d.sample(c, torch.Generator().manual_seed(8))
        torch.testing.assert_close(one, two, rtol=0, atol=0)
        self.assertEqual(one.shape, (1, 16, 1024))
        with self.assertRaises(ValueError):
            GaussianDiffusion(m, 100)
        with self.assertRaises(RuntimeError):
            d.train().sample(c)

    def test_normalizer_pooling_and_spatial_metrics(self):
        n = FeatureNormalizer()
        training = torch.randn(7, 16, 1024)
        n.fit(training)
        torch.testing.assert_close(n.mean, training.mean(0))
        x = torch.randn(2, 16, 1024)
        torch.testing.assert_close(n.inverse(n(x)), x)
        torch.testing.assert_close(pool_cxr(x), x.mean(1))
        frame = embedding_metrics(x, x, n.scale)
        self.assertTrue((frame.MAE == 0).all())
        np.testing.assert_allclose(frame.cosine, 1, atol=1e-6)
        with self.assertRaises(ValueError):
            n.fit(torch.randn(7, 1024))
        with self.assertRaises(ValueError):
            pool_cxr(torch.randn(2, 1024))

    def test_pooled_caches_rejected(self):
        from Utils.checkpoints import check_cache, sha256

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                (root / f"{split}.csv").write_text("hadm_id\n1\n")
                torch.save(
                    dict(
                        features=torch.zeros(1, 1024),
                        metadata_sha256=sha256(root / f"{split}.csv"),
                    ),
                    root / f"{split}.pt",
                )
            with self.assertRaisesRegex(ValueError, "fresh 4x4"):
                check_cache(root, root)

    def test_prediction_pools_only_at_head(self):
        from Modules.prediction_lit import PredictionLit

        class ECG(nn.Module):
            def temporal_features(self, x):
                return x

        with patch("Modules.diffusion_lit.ECGFounderEncoder", ECG):
            model = PredictionLit(dict(width=32, layers=1, heads=4, dropout=0)).eval()
        batch = dict(
            ecg=torch.randn(2, 20, 1024),
            labs=torch.randn(2, 50),
            labs_mask=torch.ones(2, 50),
            cxr=torch.randn(2, 16, 1024),
        )
        with torch.no_grad():
            real = model(batch, mode="real")
            ecg, labs = model.generator.features(batch)
            expected = model.head(torch.cat([ecg, labs, pool_cxr(batch["cxr"])], 1))
            torch.testing.assert_close(real, expected)
            batch.pop("cxr")
            with patch.object(
                model.generator.diffusion,
                "sample",
                return_value=torch.zeros(2, 16, 1024),
            ) as sampler:
                generated = model(batch, mode="synthetic")
                self.assertEqual(sampler.call_args.args[0].shape, (2, 21, 32))
        self.assertEqual(generated.shape, (2, 14))
        self.assertFalse(any(p.requires_grad for p in model.generator.parameters()))

    def test_clinical_metric_masks(self):
        y = torch.zeros(3, 14)
        y[0, 0] = 1
        mask = torch.zeros(3, 14, dtype=torch.bool)
        mask[:, 0] = True
        p = torch.zeros(3, 14)
        p[0, 0] = 0.9
        frame, summary = clinical_metrics(p, y, mask)
        self.assertEqual(summary["findings_in_AUROC"], 1)
        self.assertEqual(frame.AUROC.iloc[0], 1)
        self.assertTrue(np.isnan(frame.AUROC.iloc[1]))

    def test_proposed_dataset_never_opens_cxr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "data_npy/test"
            folder.mkdir(parents=True)
            metadata = pd.DataFrame(
                {
                    "subject_id": [1, 1],
                    "hadm_id": [10, 10],
                    "label": [0, 1],
                    "label_hadm_id": [11, 10],
                }
            )
            metadata.to_csv(root / "test.csv", index=False)
            np.save(folder / "hadm_id_test.npy", np.array([10, 10]))
            np.save(
                folder / "ecg_test.npy", np.zeros((2, 1, 5000, 12), dtype="float32")
            )
            np.save(
                folder / "labs_percentiles_test.npy", np.zeros((2, 50), dtype="float32")
            )
            np.save(
                folder / "labs_missingness_test.npy", np.ones((2, 50), dtype="int64")
            )
            original = np.load
            opened = []

            def checked(path, *args, **kwargs):
                opened.append(str(path))
                return original(path, *args, **kwargs)

            with patch("Data.datasets.np.load", side_effect=checked):
                data = SymileDataset(root, "test", allow_test=True)
            self.assertEqual(list(data.indices), [1])
            self.assertIsNone(data.cxr)
            self.assertFalse(any("cxr" in path for path in opened))
            with self.assertRaises(ValueError):
                SymileDataset(root, "test")


if __name__ == "__main__":
    unittest.main()
