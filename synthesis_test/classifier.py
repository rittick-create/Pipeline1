"""New MLP trained only on synthesized CXR features, not real CXR vectors."""

import torch
from torch import nn
from torch.nn import functional as F
import lightning.pytorch as pl
from common import clinical_metrics


class SynthesisClassifier(pl.LightningModule):
    def __init__(self, generator_sha="", samples=3, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.head = nn.Sequential(
            nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 14)
        )
        self.rows = []

    def forward(self, x):
        return self.head(x)

    def step(self, batch, mode):
        x, y, mask = batch
        logits = self(x)
        loss = (
            F.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask
        ).sum() / mask.sum().clamp_min(1)
        self.log(mode + "_loss", loss, on_epoch=True, on_step=False, batch_size=len(x))
        return loss, logits.sigmoid()

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        _, p = self.step(batch, "val")
        self.rows.append((p.detach().cpu(), batch[1].cpu(), batch[2].cpu()))

    def on_validation_epoch_end(self):
        p, y, m = [torch.cat([r[i] for r in self.rows]) for i in range(3)]
        _, summary = clinical_metrics(p, y, m)
        self.log("val_macro_AUROC", summary["macro_AUROC"], prog_bar=True)
        self.log("val_macro_AP", summary["macro_AP"], prog_bar=True)
        self.rows.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=0.01
        )
