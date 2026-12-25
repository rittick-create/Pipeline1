"""Fusion head trained on real inputs or cached single-sample generated inputs."""

import torch
from torch.nn import functional as F
import lightning.pytorch as pl
from .diffusion_lit import DiffusionLit
from Models.prediction import FusionClassifier
from Models.representation import pool_cxr
from Utils.metrics import clinical_metrics


class PredictionLit(pl.LightningModule):
    def __init__(
        self,
        generator_config,
        baseline=False,
        lr=1e-3,
        generator_sha="",
        training_source="real",
        synthetic_cache_sha="",
    ):
        super().__init__()
        if training_source not in ("real", "synthetic") or (
            baseline and training_source == "synthetic"
        ):
            raise ValueError("Choose real/baseline or full synthetic-fusion training.")
        self.save_hyperparameters()
        # Architecture is embedded in checkpoint; no external Stage 1 path needed on reload.
        self.generator = DiffusionLit(**generator_config)
        self.generator.requires_grad_(False)
        self.head = FusionClassifier(baseline)
        self.rows = []
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.generator.eval()
        return self

    def forward(self, batch, mode="real", rng=None):
        if "fusion_features" in batch:
            if self.hparams.training_source != "synthetic":
                raise ValueError(
                    "Cached fusion inputs require synthetic-trained classifier."
                )
            return self.head(batch["fusion_features"])
        with torch.no_grad():
            ecg_tokens, labs = self.generator.encode(batch)
            ecg = ecg_tokens.mean(dim=1)
            features = [ecg, labs]
            if not self.hparams.baseline:
                if mode == "real":
                    cxr = batch["cxr"]
                elif mode == "synthetic":
                    condition = self.generator.conditioning(ecg_tokens, labs)
                    cxr = self.generator.normalizer.inverse(
                        self.generator.diffusion.sample(condition, rng)
                    )
                else:
                    raise ValueError("Choose real or synthetic CXR features.")
                features.append(pool_cxr(cxr))
        return self.head(torch.cat(features, dim=1))

    def step(self, batch, mode):
        if (
            self.hparams.training_source == "synthetic"
            and "fusion_features" not in batch
        ):
            raise ValueError(
                "Synthetic training/validation must use the generated feature cache."
            )
        logits = self(batch)
        loss = (
            F.binary_cross_entropy_with_logits(
                logits, batch["labels"], reduction="none"
            )
            * batch["label_mask"]
        ).sum() / batch["label_mask"].sum().clamp_min(1)
        self.log(
            mode + "_loss", loss, on_epoch=True, on_step=False, batch_size=len(logits)
        )
        return loss, logits.sigmoid()

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        _, p = self.step(batch, "val")
        self.rows.append(
            (p.detach().cpu(), batch["labels"].cpu(), batch["label_mask"].cpu())
        )

    def on_validation_epoch_end(self):
        p, y, m = [torch.cat([r[i] for r in self.rows]) for i in range(3)]
        _, summary = clinical_metrics(p, y, m)
        self.log("val_macro_AUROC", summary["macro_AUROC"], prog_bar=True)
        self.log("val_macro_AP", summary["macro_AP"], prog_bar=True)
        self.rows.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.head.parameters(), lr=self.hparams.lr, weight_decay=0.01
        )
