"""Check exact weighted-logit fusion, input slices, and saved architecture."""

import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import lightning.pytorch as pl
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Models.weighted_prediction import WeightedLogitClassifier
from Modules.weighted_prediction_lit import WeightedPredictionLit as PredictionLit


class DummyECG(nn.Module):
    def temporal_features(self, x):
        return x


class WeightedLogitContracts(unittest.TestCase):
    def test_equation_and_feature_split(self):
        head = WeightedLogitClassifier().eval()
        x = torch.randn(3, 2304)
        expected = 0.7 * head.cxr_head(x[:, 1280:]) + 0.3 * head.ecg_labs_head(
            x[:, :1280]
        )
        torch.testing.assert_close(head(x), expected)
        # Vary CXR only: the ECG/labs branch must be unchanged.
        changed = x.clone()
        changed[:, 1280:] += 10
        torch.testing.assert_close(
            head.ecg_labs_head(x[:, :1280]), head.ecg_labs_head(changed[:, :1280])
        )

    def test_logits_not_probabilities_and_both_branch_gradients(self):
        head = WeightedLogitClassifier().eval()
        for parameter in head.parameters():
            nn.init.zeros_(parameter)
        with torch.no_grad():
            head.cxr_head[-1].bias.fill_(2)
            head.ecg_labs_head[-1].bias.fill_(-1)
        logits = head(torch.zeros(2, 2304))
        torch.testing.assert_close(logits, torch.full((2, 14), 1.1))
        logits.sum().backward()
        torch.testing.assert_close(head.cxr_head[-1].bias.grad, torch.full((14,), 1.4))
        torch.testing.assert_close(
            head.ecg_labs_head[-1].bias.grad, torch.full((14,), 0.6)
        )

    def test_weighted_checkpoint_and_cached_inference(self):
        with patch(
            "Modules.diffusion_lit.ECGFounderEncoder", DummyECG
        ), tempfile.TemporaryDirectory() as directory:
            model = PredictionLit(
                dict(width=32, layers=1, heads=4),
                training_source="synthetic",
                fusion_mode="weighted_logits",
            ).eval()
            x = dict(fusion_features=torch.randn(2, 2304))
            path = Path(directory) / "weighted.ckpt"
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    hyper_parameters=dict(model.hparams),
                    **{"pytorch-lightning_version": pl.__version__}
                ),
                path,
            )
            restored = PredictionLit.load_from_checkpoint(path).eval()
            self.assertEqual(restored.hparams.fusion_mode, "weighted_logits")
            torch.testing.assert_close(restored(x), model(x))
            self.assertFalse(
                any(p.requires_grad for p in restored.generator.parameters())
            )
            with self.assertRaisesRegex(ValueError, "require full synthetic"):
                PredictionLit({}, training_source="real", fusion_mode="weighted_logits")


if __name__ == "__main__":
    unittest.main()
