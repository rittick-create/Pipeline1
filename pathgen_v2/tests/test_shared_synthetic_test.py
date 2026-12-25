"""Small fixtures for shared-test generation and isolated classifier evaluation."""

import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Prepare_Synthetic_Test as prepare
import Evaluate_Synthetic_Test as evaluate
from Data.targets import TARGETS
from Utils.checkpoints import sha256


class FixtureDataset(Dataset):
    def __init__(self, metadata):
        self.indices = np.array([1, 3])
        self.metadata = metadata.iloc[self.indices].reset_index(drop=True)
        self.raw = self.metadata[TARGETS].to_numpy(dtype=np.float32)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return dict(
            ecg=torch.zeros(12, 5000),
            labs=torch.zeros(50),
            labs_mask=torch.ones(50),
            labels=torch.from_numpy(self.raw[i].copy()),
            label_mask=torch.ones(14, dtype=torch.bool),
            hadm_id=torch.tensor(int(self.metadata.hadm_id.iloc[i])),
        )

    def label_counts(self):
        return pd.DataFrame(
            dict(
                finding=TARGETS,
                positive=(self.raw == 1).sum(0),
                negative=(self.raw == 0).sum(0),
            )
        )


class RecordingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return torch.zeros(len(x), 14, device=x.device)


class FixtureClassifier(nn.Module):
    def __init__(self, generator_sha):
        super().__init__()
        self.hparams = SimpleNamespace(generator_sha=generator_sha)
        self.head = RecordingHead()


class SharedTestContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.generator = self.root / "generator.ckpt"
        self.generator.write_bytes(b"fixture, not real weights")
        self.metadata = pd.DataFrame(
            dict(
                subject_id=[1, 1, 2, 2],
                hadm_id=[10, 10, 20, 20],
                label=[0, 1, 0, 1],
                label_hadm_id=[99, 10, 99, 20],
            )
        )
        for target in TARGETS:
            self.metadata[target] = [0.0, 1.0, 1.0, 0.0]
        self.metadata.to_csv(self.root / "test.csv", index=False)
        self.data = FixtureDataset(self.metadata)

    def tearDown(self):
        self.temp.cleanup()

    def generate_fixture(self):
        args = [
            "Prepare_Synthetic_Test.py",
            "--diffusion_checkpoint",
            str(self.generator),
            "--data_dir",
            str(self.root),
            "--cache_dir",
            str(self.cache),
            "--batch_size",
            "2",
            "--device",
            "cpu",
        ]
        features = torch.arange(2304, dtype=torch.float32).repeat(2, 1)
        with patch.object(sys, "argv", args), patch.object(
            prepare, "SymileDataset", return_value=self.data
        ) as dataset, patch.object(
            prepare.DiffusionLit, "load_from_checkpoint", return_value=nn.Module()
        ), patch.object(
            prepare, "generate_fusion_features", return_value=features
        ) as sample:
            prepare.main()
            self.assertEqual(
                sample.call_count, 1
            )  # One batch, one sample per admission.
            dataset.assert_called_once_with(
                self.root, "test", labels=True, allow_test=True
            )
        return features

    def test_shared_cache_and_overwrite_protection(self):
        features = self.generate_fixture()
        saved = evaluate.load_test_cache(self.cache, self.root)
        torch.testing.assert_close(saved["features"], features)
        torch.testing.assert_close(saved["array_indices"], torch.tensor([1, 3]))
        self.assertEqual(saved["samples"], 1)
        before = sha256(self.cache / "test.pt")
        with self.assertRaises(FileExistsError):
            self.generate_fixture()
        self.assertEqual(sha256(self.cache / "test.pt"), before)

    def test_same_cache_with_three_feature_slices(self):
        features = self.generate_fixture()
        for condition in evaluate.CONDITIONS:
            model = FixtureClassifier(sha256(self.generator))
            with patch.object(evaluate, "load_classifier", return_value=model):
                summary, findings, counts = evaluate.evaluate_classifier(
                    self.generator,
                    condition,
                    self.cache,
                    self.root,
                    self.root / condition,
                    device="cpu",
                )
            expected = features[:, 1280:] if condition == "cxr_only" else features
            torch.testing.assert_close(torch.cat(model.head.seen), expected)
            self.assertEqual(int(summary.admissions.iloc[0]), 2)
            self.assertEqual(len(findings), 14)
            self.assertEqual(len(counts), 14)

    def test_checkpoint_and_metadata_mismatch_rejected(self):
        self.generate_fixture()
        with patch.object(
            evaluate,
            "load_classifier",
            return_value=FixtureClassifier("wrong-generator"),
        ):
            with self.assertRaisesRegex(ValueError, "different diffusion"):
                evaluate.evaluate_classifier(
                    self.generator, "cxr_only", self.cache, self.root
                )
        self.metadata.iloc[1, self.metadata.columns.get_loc("subject_id")] = 999
        self.metadata.to_csv(self.root / "test.csv", index=False)
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            evaluate.load_test_cache(self.cache, self.root)


if __name__ == "__main__":
    unittest.main()
