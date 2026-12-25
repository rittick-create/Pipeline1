"""Joint ECGFounder fine-tuning, random lab encoder training, and diffusion."""

import torch
import lightning.pytorch as pl
from Models.ecg_encoder import ECGFounderEncoder
from Models.labs_dae import LabsDenoisingAE
from Models.conditioning import Conditioning
from Models.denoiser import Denoiser
from Models.diffusion import GaussianDiffusion
from Utils.normalization import FeatureNormalizer


class DiffusionLit(pl.LightningModule):
    def __init__(
        self,
        width=1024,
        layers=3,
        heads=8,
        dropout=0.1,
        timesteps=1000,
        lr=1e-4,
        ecg_lr=1e-5,
        target_encoder_sha="",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.ecg = ECGFounderEncoder()
        # Reuse the Stage 1 DAE architecture, but train its encoder from scratch.
        self.labs = LabsDenoisingAE(50).encoder
        self.conditioning = Conditioning(width)
        self.diffusion = GaussianDiffusion(
            Denoiser(width, layers, heads, dropout, timesteps), timesteps
        )
        self.normalizer = FeatureNormalizer()

    def encode(self, batch):
        return self.ecg.temporal_features(batch["ecg"]), self.labs(
            torch.cat([batch["labs"], batch["labs_mask"]], dim=1)
        )

    def features(self, batch):
        ecg_tokens, labs = self.encode(batch)
        return ecg_tokens.mean(dim=1), labs

    def condition(self, batch):
        return self.conditioning(*self.encode(batch))

    def training_step(self, batch, batch_idx):
        loss = self.diffusion.p_losses(
            self.normalizer(batch["cxr"]), self.condition(batch)
        )
        self.log(
            "train_noise_loss",
            loss,
            on_epoch=True,
            on_step=False,
            batch_size=len(batch["ecg"]),
        )
        return loss

    def validation_step(self, batch, batch_idx):
        # Fixed per-batch draws make checkpoint comparisons less noisy.
        generator = torch.Generator(device=self.device).manual_seed(100000 + batch_idx)
        clean = self.normalizer(batch["cxr"])
        time = torch.randint(
            self.hparams.timesteps,
            (len(clean),),
            device=self.device,
            generator=generator,
        )
        noise = torch.randn(clean.shape, device=self.device, generator=generator)
        loss = self.diffusion.p_losses(clean, self.condition(batch), time, noise)
        self.log(
            "val_noise_loss", loss, on_epoch=True, batch_size=len(clean), prog_bar=True
        )

    @torch.no_grad()
    def synthesize(self, batch, generator=None):
        return self.normalizer.inverse(
            self.diffusion.sample(self.condition(batch), generator)
        )

    def configure_optimizers(self):
        ecg_ids = {id(p) for p in self.ecg.parameters()}
        others = [
            p for p in self.parameters() if p.requires_grad and id(p) not in ecg_ids
        ]
        return torch.optim.Adam(
            [
                {"params": others, "lr": self.hparams.lr},
                {"params": self.ecg.parameters(), "lr": self.hparams.ecg_lr},
            ]
        )
