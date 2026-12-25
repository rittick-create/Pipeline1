"""Train with real embeddings; swap in generated CXR only at inference."""

import torch
from torch.nn import functional as F
import lightning.pytorch as pl
from .diffusion_lit import DiffusionLit
from Models.prediction import FusionClassifier
from Utils.metrics import clinical_metrics


class PredictionLit(pl.LightningModule):
    def __init__(self, generator_config, baseline=False, lr=1e-3, generator_sha=""):
        super().__init__()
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
        with torch.no_grad():
            ecg, labs = self.generator.features(batch)
            features = [ecg, labs]
            if not self.hparams.baseline:
                if mode == "real":
                    cxr = batch["cxr"]
                elif mode == "synthetic":
                    condition = self.generator.conditioning(ecg, labs)
                    cxr = self.generator.normalizer.inverse(
                        self.generator.diffusion.sample(condition, rng)
                    )
                else:
                    raise ValueError("Choose real or synthetic CXR features.")
                features.append(cxr)
        return self.head(torch.cat(features, dim=1))

    def step(self, batch, mode):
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
