"""Embedding similarity and masked 14-finding metrics."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from torch.nn import functional as F
from torchmetrics.functional.classification import (
    binary_average_precision,
    binary_auroc,
)
from Data.targets import TARGETS


def clinical_metrics(probabilities, labels, mask):
    rows = []
    for i, name in enumerate(TARGETS):
        y = labels[mask[:, i], i].long()
        p = probabilities[mask[:, i], i]
        ap = (
            float(binary_average_precision(p, y))
            if len(y) and (y == 1).any()
            else np.nan
        )
        roc = float(binary_auroc(p, y)) if y.unique().numel() == 2 else np.nan
        rows.append(
            dict(
                finding=name,
                AP=ap,
                AUROC=roc,
                positive=int((y == 1).sum()),
                negative=int((y == 0).sum()),
            )
        )
    frame = pd.DataFrame(rows)
    summary = {f"macro_{key}": float(frame[key].mean()) for key in ["AP", "AUROC"]}
    summary.update(
        {f"findings_in_{key}": int(frame[key].notna().sum()) for key in ["AP", "AUROC"]}
    )
    return frame, summary


def embedding_metrics(generated, real, scale):
    generated, real, scale = generated.cpu(), real.cpu(), scale.cpu()
    scale = scale.reshape(-1)
    generated, real = generated.flatten(1), real.flatten(1)
    rows = []
    cosine = F.cosine_similarity(generated, real, dim=1)
    for i, (p, y) in enumerate(zip(generated, real)):
        rho = (
            float(spearmanr(p.numpy(), y.numpy()).statistic)
            if p.std() > 0 and y.std() > 0
            else np.nan
        )
        rows.append(
            dict(
                cosine=float(cosine[i]),
                spearman=rho,
                MAE=float((p - y).abs().mean()),
                MSE=float((p - y).square().mean()),
                nMAE_train_std=float(((p - y).abs() / scale).mean()),
            )
        )
    return pd.DataFrame(rows)
