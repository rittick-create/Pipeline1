"""Generated-CXR-only feature isolation, loss masking and checkpoint contracts."""

import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import lightning.pytorch as pl
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Data.synthetic_cxr_only import cxr_only_features
from Modules.synthetic_cxr_only_lit import SyntheticCXROnlyLit


class CXROnlyContracts(unittest.TestCase):
    def test_ecg_labs_values_do_not_change_classifier_input(self):
        features = torch.randn(3, 2304)
        changed = features.clone()
        changed[:, :1280] = 999
        x = cxr_only_features(features)
        self.assertEqual(x.shape, (3, 1024))
        torch.testing.assert_close(x, features[:, 1280:])
        torch.testing.assert_close(x, cxr_only_features(changed))
        model = SyntheticCXROnlyLit("generator", "cache").eval()
        torch.testing.assert_close(model(x), model(cxr_only_features(changed)))
        self.assertEqual(model(x).shape, (3, 14))
        self.assertFalse(hasattr(model, "generator"))
        with self.assertRaises(ValueError):
            model(features)

    def test_loss_mask_and_classifier_gradients(self):
        model = SyntheticCXROnlyLit("generator", "cache").eval()
        x = torch.randn(2, 1024)
        y = torch.zeros(2, 14)
        y[0, 0] = 1
        mask = torch.zeros(2, 14, dtype=torch.bool)
        mask[:, 0] = True
        with patch.object(model, "log"):
            loss, probabilities = model.step((x, y, mask), "train")
        expected = F.binary_cross_entropy_with_logits(model(x)[:, 0], y[:, 0])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(model.head[0].weight.grad).all())
        self.assertGreater(float(model.head[0].weight.grad.abs().sum()), 0)
        torch.testing.assert_close(model.head[-1].bias.grad[1:], torch.zeros(13))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_small_head_checkpoint_roundtrip(self):
        model = SyntheticCXROnlyLit("generator", "cache").eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.ckpt"
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    hyper_parameters=dict(model.hparams),
                    **{"pytorch-lightning_version": pl.__version__}
                ),
                path,
            )
            restored = SyntheticCXROnlyLit.load_from_checkpoint(path).eval()
            x = torch.randn(2, 1024)
            torch.testing.assert_close(restored(x), model(x))
            self.assertTrue(
                all(key.startswith("head.") for key in restored.state_dict())
            )
            self.assertEqual(restored.hparams.generator_sha, "generator")


if __name__ == "__main__":
    unittest.main()
