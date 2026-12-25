# Frozen JF Healthcare CXR encoder check

Open `jf_cxr_linear_probe.ipynb` using the `symile-drfuse` kernel and run its cells in order.

This experiment strictly loads the released JF Healthcare weights, keeps the encoder in evaluation mode, and extracts global-average-pooled DenseNet-121 features (1024 values per CXR). Only a new 14-output linear classifier is trained. It reads SYMILE-MIMIC **train and validation only**. NaN and -1 labels are excluded from losses and metrics.

The notebook reuses the existing encoder and checkpoint-era preprocessing from `pipeline1_v2`, including its adapter for SYMILE's stored ImageNet-normalized CXR arrays. Earlier SYMILE image resizing/cropping cannot be undone. The original JF attention and five prediction heads are bypassed: this check measures the exact pooled backbone representation proposed as a diffusion target.

Defaults: extraction batch size 4, linear-head batch size 256, AdamW learning rate 0.003, weight decay 0.01, maximum 50 epochs, early-stopping patience 5 validation checks, best checkpoint selected by validation macro AUROC. A cosine learning-rate schedule is used.

Every run creates its own directory under `outputs/`. It saves train/validation embeddings, experiment settings and source hashes, best/last classifier checkpoints, training logs, validation predictions, per-finding metrics and label counts, and a macro summary. The saved classifier checkpoints contain the linear head; the frozen encoder is identified by its original checkpoint path and SHA256 in the settings file.

AP requires at least one known positive label. AUROC requires both known positives and known negatives. Undefined metrics remain NaN and are excluded from their respective macro means. Validation is used for checkpoint selection, so these are development results rather than final held-out test scores.

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/check
python -m jupyter lab jf_cxr_linear_probe.ipynb
```

Optional unattended execution (starts extraction and training):

```bash
python -m jupyter nbconvert --to notebook --execute jf_cxr_linear_probe.ipynb \
  --output jf_cxr_linear_probe.executed.ipynb \
  --ExecutePreprocessor.kernel_name=symile-drfuse \
  --ExecutePreprocessor.timeout=-1
```

If the kernel is not registered:

```bash
python -m ipykernel install --user --name symile-drfuse --display-name "Python (symile-drfuse)"
```
