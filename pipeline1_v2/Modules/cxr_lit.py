"""Optional supervised JF CXR training with the reference per-task BCE loss."""

import numpy as np
import torch
from torch.nn import functional as F
import lightning.pytorch as pl
from torchmetrics.functional.classification import binary_auroc
from Models.jf_encoder import model_config
from third_party.jfhealthcare.model.classifier import Classifier


def get_loss(output, target, index, device, cfg):
    if cfg.criterion == "BCE":
        for num_class in cfg.num_classes:
            assert num_class == 1
        target = target[:, index].view(-1)
        pos_weight = (
            torch.from_numpy(np.array(cfg.pos_weight, dtype=np.float32))
            .to(device)
            .type_as(target)
        )
        if cfg.batch_weight:
            if target.sum() == 0:
                loss = torch.tensor(0.0, requires_grad=True).to(device)
            else:
                weight = (target.size()[0] - target.sum()) / target.sum()
                loss = F.binary_cross_entropy_with_logits(
                    output[index].view(-1), target, pos_weight=weight
                )
        else:
            loss = F.binary_cross_entropy_with_logits(
                output[index].view(-1), target, pos_weight=pos_weight[index]
            )

        label = torch.sigmoid(output[index].view(-1)).ge(0.5).float()
        acc = (target == label).float().sum() / len(label)
    else:
        raise Exception("Unknown criterion : {}".format(cfg.criterion))

    return (loss, acc)


class CXRLightningModule(pl.LightningModule):
    def __init__(self, lr=1e-4, weight_decay=0.0):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = model_config()
        self.model = Classifier(self.cfg)
        self.val_rows = []

    def _step(self, batch, mode):
        images, targets = batch
        logits, _ = self.model(images)
        loss = sum(
            get_loss(logits, targets, i, self.device, self.cfg)[0] for i in range(5)
        )
        self.log(
            f"{mode}/loss", loss, on_step=False, on_epoch=True, batch_size=len(images)
        )
        return loss, torch.cat(logits, dim=1).sigmoid()

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        loss, predictions = self._step(batch, "val")
        self.val_rows.append((predictions.detach().cpu(), batch[1].detach().cpu()))
        return loss

    def on_validation_epoch_end(self):
        predictions = torch.cat([r[0] for r in self.val_rows])
        targets = torch.cat([r[1] for r in self.val_rows]).long()
        scores = [
            binary_auroc(predictions[:, i], targets[:, i])
            for i in range(5)
            if targets[:, i].unique().numel() == 2
        ]
        if scores:
            self.log(
                "val/auroc_macro",
                torch.stack(scores).mean().to(self.device),
                prog_bar=True,
            )
        self.val_rows.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[2], gamma=0.1
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
