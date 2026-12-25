"""Train a head on generated CXR only; no encoders or diffusion in this module."""

import torch
import lightning.pytorch as pl
from torch.nn import functional as F
from Models.synthetic_cxr_only import SyntheticCXROnlyClassifier
from Utils.metrics import clinical_metrics


class SyntheticCXROnlyLit(pl.LightningModule):
    def __init__(self, generator_sha, synthetic_cache_sha, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.head = SyntheticCXROnlyClassifier()
        self.validation_rows = []

    def forward(self, generated_cxr):
        if generated_cxr.ndim != 2 or generated_cxr.shape[1] != 1024:
            raise ValueError(
                "Classifier requires only generated CXR features (B, 1024)."
            )
        return self.head(generated_cxr)

    def step(self, batch, mode):
        features, labels, mask = batch
        logits = self(features)
        loss = (
            F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * mask
        ).sum() / mask.sum().clamp_min(1)
        self.log(
            mode + "_loss", loss, on_step=False, on_epoch=True, batch_size=len(features)
        )
        return loss, logits.sigmoid()

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        _, probabilities = self.step(batch, "val")
        self.validation_rows.append(
            (probabilities.detach().cpu(), batch[1].cpu(), batch[2].cpu())
        )

    def on_validation_epoch_end(self):
        probabilities, labels, mask = [
            torch.cat([row[i] for row in self.validation_rows]) for i in range(3)
        ]
        _, summary = clinical_metrics(probabilities, labels, mask)
        self.log("val_macro_AUROC", summary["macro_AUROC"], prog_bar=True)
        self.log("val_macro_AP", summary["macro_AP"], prog_bar=True)
        self.validation_rows.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.head.parameters(), lr=self.hparams.lr, weight_decay=0.01
        )
