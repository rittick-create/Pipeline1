"""Small synthetic checks only; no clinical data or training runs."""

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
from Utils.normalization import FeatureNormalizer
from Utils.metrics import clinical_metrics
from Data.datasets import SymileDataset


class ZeroNoise(nn.Module):
    def forward(self, x, t, c):
        return torch.zeros_like(x)


class Contracts(unittest.TestCase):
    def test_full_width_noise_path(self):
        from Models.conditioning import Conditioning

        model = Denoiser(layers=1, dropout=0, timesteps=10).eval()
        condition = Conditioning()
        self.assertEqual(model.input.in_features, 1024)
        self.assertEqual(model.input.out_features, 1024)
        self.assertEqual(model.output[-1].in_features, 1024)
        self.assertEqual(model.blocks[0].transformer.linear1.out_features, 4096)
        with torch.no_grad():
            tokens = condition(torch.randn(2, 1024), torch.randn(2, 256))
            self.assertEqual(tokens.shape, (2, 2, 1024))
            prediction = model(torch.randn(2, 1024), torch.tensor([2, 7]), tokens)
            self.assertEqual(prediction.shape, (2, 1024))
            self.assertTrue(torch.isfinite(prediction).all())

    def test_forward_and_reverse_equations(self):
        d = GaussianDiffusion(ZeroNoise(), 10)
        x = torch.randn(3, 1024)
        noise = torch.randn_like(x)
        t = torch.tensor([0, 3, 9])
        actual = d.q_sample(x, t, noise)
        for i in range(3):
            torch.testing.assert_close(
                actual[i],
                d.sqrt_cumulative[t[i]] * x[i] + d.sqrt_one_minus[t[i]] * noise[i],
            )
        g = torch.Generator().manual_seed(9)
        g2 = torch.Generator().manual_seed(9)
        expected = x / d.alphas[5].sqrt() + d.posterior_variance[
            5
        ].sqrt() * torch.randn(x.shape, generator=g2)
        torch.testing.assert_close(d.p_sample(x, torch.zeros(3, 2, 32), 5, g), expected)
        torch.testing.assert_close(
            d.p_sample(x, torch.zeros(3, 2, 32), 0), x / d.alphas[0].sqrt()
        )
        self.assertIn("posterior_variance", dict(d.named_buffers()))

    def test_shapes_gradients_and_batch_isolation(self):
        torch.manual_seed(2)
        model = Denoiser(width=32, layers=1, heads=4, dropout=0, timesteps=10).eval()
        x = torch.randn(2, 1024, requires_grad=True)
        c = torch.randn(2, 2, 32, requires_grad=True)
        t = torch.tensor([2, 7])
        p = model(x, t, c)
        self.assertEqual(p.shape, (2, 1024))
        changed = c.detach().clone()
        changed[1] += 20
        torch.testing.assert_close(p[0], model(x, t, changed)[0])
        loss = GaussianDiffusion(model, 10).p_losses(x, c, t, torch.randn_like(x))
        loss.backward()
        self.assertGreater(float(c.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_normalizer_roundtrip(self):
        n = FeatureNormalizer()
        n.fit(torch.randn(5, 1024))
        x = torch.randn(2, 1024)
        torch.testing.assert_close(n.inverse(n(x)), x)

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
