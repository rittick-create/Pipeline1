# ECG/labs-conditioned CXR feature diffusion

Implementation of the agreed two-stage experiment. `Figs/` contains the architecture illustration; `SOURCES.md` records source reuse and deliberate deviations from PathGen. Existing pipelines and the reference clone are unchanged.

## Protocol

1. **Prepare frozen targets:** JF Healthcare DenseNet-121 produces global-average-pooled 1024-dimensional CXR vectors for SYMILE train/val. JF remains frozen. The cache is ~44 MB, contains IDs/provenance, and is excluded from Git. Feature normalization is fitted on training vectors only.
2. **Stage 1:** online pretrained ECGFounder (all layers trainable) and randomly initialized lab encoder (`100 -> 512 -> 256`, values plus observed indicators) condition a Gaussian diffusion model. Both encoders, modality projections and denoiser train jointly. Loss is `(L1 + MSE)/2` on added noise. No clinical-label supervision or lab reconstruction loss is used here. Checkpoint selection uses fixed-draw validation noise loss, not test data.
3. **Generation validation:** synthesize vectors from validation ECG/labs only, then compare against paired real vectors. Report per-admission Spearman, cosine, raw MAE/MSE, and **nMAE_train_std = mean(abs(generated-real)/training_feature_std)**. This explicit normalization differs from the paper's gene scaling. Average three independent generated vectors before scoring; also report across-sample variation and a training-mean reference. All statistics can be recomputed from saved vectors. This is validation, not a final test.
4. **Stage 2:** freeze Stage 1 encoders and train `concat(ECG1024,labs256,realCXR1024) -> Linear2304,256 -> GELU -> Dropout0.1 -> Linear256,14`. Diffusion is not called. Validation also uses real CXR vectors, matching the documented reference training procedure. Train a separate `1280 -> 256 -> 14` baseline head with the same frozen ECG/lab encoders.
5. **Final test:** use the identical clinical test admissions in all conditions: ECG/labs baseline, ECG/labs plus synthesized CXR (proposed), and ECG/labs plus real CXR (reference). Proposed inference does not open real CXR arrays/cache or instantiate JF; it runs before the isolated reference branch. Its generator samples from Gaussian noise, and its fusion head is the one trained with real CXR features. No downstream gradient reaches Stage 1. Test retrieval rows are reduced to positive aligned admissions using their original array indices.

The initial scope is missing-CXR finding prediction, not a demonstrated temporal forecasting setup or clinical replacement for imaging. Similar feature vectors do not guarantee equivalent finding predictions. Macro AP/AUROC and individual-finding counts must be assessed separately. NaN/-1 labels are excluded from losses and metrics; AP requires positives, AUROC requires both classes, and undefined findings are excluded from each macro mean.

## Commands

### Updated denoiser width

The default diffusion hidden width and conditioning-token width are now **1024**.
The noisy CXR path is `1024 -> 1024 -> transformer blocks -> 1024`, removing the
previous 256-dimensional bottleneck. With the existing `4 * width` feed-forward
rule, transformer feed-forward layers now have width 4096. The three blocks,
eight attention heads, dropout, loss, and encoders are otherwise unchanged.
Labs still produce a 256-dimensional embedding, which is projected to 1024 for
conditioning. Classifier input dimensions remain 2304 (full) / 1280 (baseline).

This architecture needs fresh Stage 1 training. Do not resume the old 256-width
checkpoint into this run. Cached real CXR targets can be reused. Historical
checkpoints still load with their saved width; the source files and saved results
are not converted. Keep the new experiment separate, for example:

```bash
python Stage1_Diffusion.py --width 1024 --batch_size 2 --accumulate 2 \
  --epochs 50 --patience 5 --output_dir runs/diffusion_width1024
```

Use the best checkpoint printed by this new run for generation validation and
subsequent classifier training, rather than the older paths in examples below.
Wider layers use more memory; if needed lower the batch size to 1 and set
`--accumulate 4`. This change addresses a specific architectural limitation,
not a guarantee of improved generated embeddings.

Run from this folder in the existing environment. These commands start the real experiment; no training was run during implementation.

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pathgen
```

Existing defaults point to `../symile-mimic/symile-mimic-aws`, `../jfhealthcare/reference/config/pre_train.pth`, and `../ecgfounder/checkpoint/12_lead_ECGFounder.pth`. No lab pretrained weights or previous Pipeline1 checkpoints are loaded. If packages are missing, install `python -m pip install -r Env/requirements.txt` in this environment.

### 1. Prepare CXR targets once

```bash
python Prepare_CXR.py --batch_size 4
```

Existing cache files are never silently replaced. Use a new `--cache_dir` consistently across subsequent commands if needed.

### 2. Train diffusion (ECGFounder + labs + denoiser jointly)

```bash
python Stage1_Diffusion.py --batch_size 4 --epochs 50 --patience 5
```

Full fine-tuning can consume substantial GPU memory. If necessary use `--batch_size 2 --accumulate 2`, or `--batch_size 1 --accumulate 4`. Accumulation applies only to optimization, not the forward-pass batch size. Defaults: ECG lr 1e-5, other trainable layers lr 1e-4, Adam, 1000 diffusion steps. No mixed precision is used initially.

### 3. Check generated validation embeddings

```bash
python Evaluate_Diffusion.py \
  --checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4 --samples 3
```

Full 1000-step reverse diffusion three times per validation batch can take time. This inference loop is distinct from noise-prediction training, which samples one timestep per admission per update.

### 4. Train the full-modality classifier with REAL CXR vectors

```bash
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4 --epochs 50 --patience 5
```

### 5. Train the separate ECG/labs baseline classifier

```bash
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --baseline --batch_size 4 --epochs 50 --patience 5
```

Both heads use masked BCE, AdamW lr 1e-3 / weight decay .01, and validation macro AUROC selection. They do not update the encoders.

### 6. Final held-out test, only when development is finished

```bash
python Evaluate.py \
  --prediction_checkpoint runs/prediction/version_0/checkpoints/best.ckpt \
  --baseline_checkpoint runs/baseline/version_0/checkpoints/best.ckpt \
  --batch_size 4 --samples 3
```

Outputs in `runs/final_test/`: `test_summary.csv`, `test_per_finding.csv`, `test_label_counts.csv`, `test_differences.csv`, `test_results.pt`, and settings. Differences are proposed-minus-baseline and proposed-minus-reference macro scores. They are descriptive differences, not statistical significance tests.

Each new training invocation gets a new `version_N`; substitute the printed best checkpoint paths. Evaluations use their specified output directory, so select another `--output_dir` to preserve earlier evaluation reports.

### Resume

Keep `--epochs 50` as the total limit; do not subtract completed epochs. Use original architecture, batch size, seed, and learning-rate settings. Resume restores Lightning optimizer/epoch/early-stopping state but starts a new logging version.

```bash
python Stage1_Diffusion.py --batch_size 4 --epochs 50 \
  --resume runs/diffusion/version_0/checkpoints/last.ckpt
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4 --epochs 50 \
  --resume runs/prediction/version_0/checkpoints/last.ckpt
```

For baseline resumption also pass `--baseline`. The source Stage 1 checkpoint must match. Classifier checkpoints embed all generator weights, so proposed inference does not need the original ECG pretrained file or JF weights. The combined evaluator needs JF weights only for its real-CXR reference.

### Standalone proposed inference without any CXR access

This entry point does not load the JF encoder, CXR arrays, real CXR caches, or labels. It needs only the Stage 2 checkpoint, ECG/lab arrays, and admission metadata. Start with validation; use `--split test` only at final evaluation.

```bash
python Predict.py \
  --checkpoint runs/prediction/version_0/checkpoints/best.ckpt \
  --split val --batch_size 4 --samples 3
```

## Notebooks and verification

Open `notebooks/check_inputs.ipynb`, `diffusion_results.ipynb`, or `prediction_results.ipynb` with the existing `symile-drfuse` kernel. The results notebooks read saved outputs only.

```bash
python -m unittest discover -s tests -v
python -m jupyter lab notebooks/
```

Synthetic checks verify diffusion coefficients, reverse noise variance, gradients to conditioning, batch isolation, normalization inversion, label masking, and no CXR access in proposed inference. They do not establish clinical performance or guarantee a full GPU run fits memory.
