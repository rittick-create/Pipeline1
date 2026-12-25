# PathGen v2: spatial CXR diffusion with temporal ECG conditioning

This separate experiment implements `docs/proposed_changes.pdf` plus the subsequent decision to use **20 ECG temporal tokens and one lab token**. The original `../pathgen` code, caches, checkpoints, and results are unchanged. No old runs or caches were copied. No training or full dataset extraction was performed during implementation.

## Shapes and architecture

| Part | Shape / operation |
| --- | --- |
| JF input after existing preprocessing | `[B, 3, 512, 512]` |
| Frozen pretrained JF DenseNet-121 final map | `[B, 1024, 16, 16]` |
| Adaptive average pooling | `[B, 1024, 4, 4]` |
| Row-major spatial CXR target | `[B, 16, 1024]` |
| Pretrained ECGFounder, before global pooling | `[B, 1024, 20]` for `[B, 12, 5000]` input |
| Rearranged ECG temporal features | `[B, 20, 1024]` |
| Labs encoder, initialized from scratch | 50 values + 50 observed indicators → 512 → 256 |
| Lab conditioning projection | 256 → 1024; one token |
| ECG conditioning projection | 1024 → 1024, per temporal position |
| Combined conditioning | `[B, 21, 1024]`; ECG positions first, lab token last |
| Noisy target / predicted epsilon | `[B, 16, 1024]` |

The original ECGFounder checkpoint loads strictly into the same backbone parameters. `forward_features()` exposes the existing last temporal feature map, bypassing only the parameter-free global average. No ECG backbone training from scratch is required. All ECG backbone layers are fine-tuned during Stage 1. Its 20 temporal positions have overlapping receptive fields; they are not independent raw ECG patches.

The condition contains learned ECG temporal positions and learned ECG/lab modality identifiers. The denoiser adds learned positions for the 4x4 CXR grid in row-major order. Each of three blocks cross-attends from 16 CXR queries to the 21 condition tokens, then applies a transformer with self-attention across the 16 CXR regions. Hidden width remains 1024, eight heads, feed-forward width 4096, dropout 0.1. The output predicts unconstrained Gaussian noise, not finding probabilities or image pixels.

Target mean and population standard deviation are fitted **on training admissions only**, separately for each of the 16 x 1024 position/feature pairs. Standard deviations are floored at 1e-4. JF is frozen and is not part of the Stage 1 optimizer.

## Fixed diffusion configuration

- Training: exactly 1,000 levels; linear beta 0.0001 to 0.02. Add independent Gaussian noise over the entire spatial tensor. One timestep is sampled per admission during each update.
- Loss: unchanged `0.5 * L1(predicted_noise, noise) + 0.5 * MSE(predicted_noise, noise)`, averaged over admissions, regions, and channels.
- Inference: **DDIM, eta=0**, exactly 100 denoiser evaluations at `round(linspace(999, 0, 100))`. Both endpoints are included. After the evaluation at index 0, return the clean estimate using terminal alpha-bar=1; this does not add a 101st evaluation.
- DDIM update: `x0_hat = (xt - sqrt(1-alpha_t)*eps_hat)/sqrt(alpha_t)`; `x_previous = sqrt(alpha_previous)*x0_hat + sqrt(1-alpha_previous)*eps_hat`. Here alpha denotes the cumulative product. No reverse-step noise or feature clamping is added.
- Sampling is deterministic **given the initial noise and condition**, with dropout disabled. Different initial draws still produce different results. `--samples 3` averages three independent initial-noise trajectories, each with 100 evaluations.
- No timestep sweep, alternative sampler, or new supervised diffusion objective is included.

## Data and evaluation protocol

Existing SYMILE splits and admission alignment are retained. Stage 1 and Stage 2 use train/validation only; the test split is reserved for final evaluation. Preparation extracts only train/validation CXR targets. Full test retrieval rows are reduced to positive, aligned, unique clinical admissions at final evaluation.

CXR cache representation and shape are checked explicitly: pooled v1 caches are rejected. Cache metadata includes admission IDs, teacher weight hash, metadata hash, and spatial representation identifier. The default new cache is `cache/cxr_spatial/`. At float32, train+val spatial target values are approximately 672 MiB, sixteen times the old pooled feature storage.

Generation evaluation scores all 16x1024 coordinates per admission and separately scores the pooled 1024-dimensional representation. Both include a training-mean reference. `nMAE_train_std` is mean absolute error divided by training feature standard deviation; it is not the paper's gene-normalized MAE. For pooled metrics, standard deviation is computed from pooled **training targets**, not by averaging spatial standard deviations. Per-sample variation uses raw generated features.

Stage 2 follows the prior protocol: freeze Stage 1, average CXR tokens to `[B,1024]`, then concatenate pooled ECG1024 + labs256 + real CXR1024 into the same 2304→256→14 classifier. The separate baseline uses ECG1024 + labs256. No diffusion is run during classifier training. Proposed inference supplies generated CXR tokens, pooled in exactly the same way, without loading real CXR/JF. The real-CXR reference is an explicitly separate evaluator branch. This revision does not change classifier training to generated features.

All 14 targets, including No Finding, are retained. NaN/-1 labels are masked in prediction losses and metrics; known zero labels remain valid negatives. AP requires known positives and AUROC requires known positives and negatives. Each macro excludes undefined findings and reports eligible finding counts. Prediction validation and checkpoint selection use macro AUROC. Diffusion checkpoint selection still uses fixed-draw validation noise loss. Both stages default to maximum 50 epochs and early-stopping patience 5.

## Run commands

Use the existing environment and shared pretrained files. These commands are for you to run. Fresh spatial caches and fresh Stage 1 training are required; do not resume v1 checkpoints.

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pathgen_v2
```

### 1. Prepare new frozen spatial targets

```bash
python Prepare_CXR.py --batch_size 4
```

The preparation script prints and verifies the actual JF feature-map shape before extraction. Existing caches are not overwritten. Defaults still refer to sibling SYMILE data, `../jfhealthcare/reference/config/pre_train.pth`, and `../ecgfounder/checkpoint/12_lead_ECGFounder.pth`; pretrained weight files are not duplicated.

### 2. Train spatial diffusion with 21-token conditioning

```bash
python Stage1_Diffusion.py --batch_size 2 --accumulate 2 --epochs 50 --patience 5
```

Adam learning rates: ECG 1e-5, other trainable parameters 1e-4. The lab encoder and new position/projection/denoiser layers start randomly. If GPU memory is insufficient, use `--batch_size 1 --accumulate 4`. Actual GPU memory/runtime has not been measured. Best/last checkpoints are saved under `runs/diffusion/version_N/checkpoints/`.

### 3. Evaluate generated validation features

```bash
python Evaluate_Diffusion.py \
  --checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4 --samples 3
```

Outputs in `runs/generation_validation/`:
- `validation_summary.csv` and `validation_per_admission.csv`: spatial metrics.
- `validation_pooled_summary.csv` and `validation_pooled_per_admission.csv`: pooled metrics.
- `validation_embeddings.pt`: spatial real/generated tensors, pooled copies, admission IDs.
- `settings.json`: arguments, checkpoint path, spatial representation, conditioning, sampler settings.

### 4. Train full-modality and baseline prediction heads

```bash
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4 --epochs 50 --patience 5

python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --baseline --batch_size 4 --epochs 50 --patience 5
```

### 5. Final test after development is finished

```bash
python Evaluate.py \
  --prediction_checkpoint runs/prediction/version_0/checkpoints/best.ckpt \
  --baseline_checkpoint runs/baseline/version_0/checkpoints/best.ckpt \
  --batch_size 4 --samples 3
```

This produces proposed, baseline, and real-CXR reference scores, per-finding AP/AUROC, label counts, differences, and saved predictions in `runs/final_test/`. Proposed inference runs before the real-CXR branch. For standalone proposed validation inference without JF, CXR arrays/cache, or labels:

```bash
python Predict.py --checkpoint runs/prediction/version_0/checkpoints/best.ckpt \
  --split val --batch_size 4 --samples 3
```

Substitute actual `version_N` paths printed by training. For resumption, keep the total epoch limit and original architecture/settings, and pass `--resume .../last.ckpt` to the relevant training command. Use v2 checkpoints only. New logger versions are created on resumption. Custom cache paths must be passed consistently using `--cache_dir`.

## Notebooks and checks

`notebooks/` contains fresh, cleared notebooks for input contracts, loss history, generation metrics, spatial/pooled embedding comparisons, and final prediction results. They resolve only this v2 directory and do not load v1 reports. Result notebooks read saved artifacts; they do not start training or generation.

```bash
python -m unittest discover -s tests -v
python -m jupyter lab notebooks/
```

Checks cover shape/gradient flow, conditioning batch isolation, forward diffusion, DDIM equations, exactly 100 evaluations and seed reproducibility, normalization, pooled-cache rejection, classifier pooling, clinical label masks, and no CXR loading in the proposed dataset. Separate synthetic CPU checks strictly load both downloaded encoders and verify actual feature-map shapes; see `docs/encoder_verification.json`. These checks do not establish clinical performance.

## Additional experiment: train the fusion classifier on generated CXR

This optional experiment keeps the completed diffusion model frozen and changes only the classifier's training inputs. Each train/validation admission receives exactly **one generated spatial CXR sample** from a 100-step DDIM trajectory, denormalized and averaged over its 16 spatial positions. There is no three-sample generation or averaging across independent samples. ECG features are averaged over their 20 temporal positions; lab features remain 256-dimensional. Cached classifier input is `[ECG1024, labs256, generatedCXR1024]`, totaling 2304 features.

The cache contains these fusion features, labels/masks, admission IDs, metadata and diffusion-checkpoint hashes, seed, and sample policy. Train and validation have separate fixed noise draws. Approximately 95 MiB of feature values are stored for 10,750 admissions. The cache is reused across epochs: generation is performed once, not every training epoch. No real CXR arrays, CXR cache, or JF weights are loaded by preparation or classifier training. Only train/validation are prepared; test remains a final evaluation step.

### A. Prepare generated fusion inputs once

```bash
python Prepare_Synthetic_Fusion.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4
```

This is the expensive generation step. `--samples` is intentionally not offered: it always samples once. The cache goes to `cache/fusion_synthetic_single/{train,val}.pt`; existing files are never silently replaced. Use a new `--cache_dir` if you deliberately regenerate, and pass that path with `--synthetic_cache_dir` in training. Keep the actual best diffusion checkpoint path from your completed v2 run.

### B. Train only the fusion head using cached generated inputs

```bash
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --synthetic --batch_size 256 --epochs 50 --patience 5
```

Here batch size 256 refers to cached **2304-dimensional feature vectors**, not raw ECGs or diffusion sampling batches. Stage 1 encoders, conditioning, and diffusion remain frozen. The same 2304→256→14 head and masked BCE/AdamW settings are retained. Both training and validation use synthesized CXR. Best-checkpoint selection uses validation macro AUROC. There is no real-CXR substitution during classifier validation. `--baseline` and `--synthetic` cannot be combined.

Outputs are separate from the existing real-trained classifier:

- `runs/prediction_synthetic_single/version_N/checkpoints/best.ckpt` and `last.ckpt`.
- `validation_summary.csv`, `validation_per_finding.csv`, `validation_results.pt`, and training metrics in that version directory.
- Checkpoints embed the frozen generator for standalone inference, record `training_source=synthetic`, and bind resumption to the exact train/validation feature cache hashes.

Resume using the same preparation cache and source diffusion checkpoint:

```bash
python Stage2_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --synthetic --batch_size 256 --epochs 50 --patience 5 \
  --resume runs/prediction_synthetic_single/version_0/checkpoints/last.ckpt
```

### C. Final evaluation after examining validation

```bash
python Evaluate.py \
  --prediction_checkpoint runs/prediction_synthetic_single/version_0/checkpoints/best.ckpt \
  --baseline_checkpoint runs/baseline/version_0/checkpoints/best.ckpt \
  --output_dir runs/final_test_synthetic_single \
  --batch_size 4 --samples 1
```

The baseline checkpoint must use the same diffusion checkpoint hash. Synthetic-trained classifier evaluation defaults to one sample and rejects a different count; existing real-trained checkpoints retain their prior default of three samples. The proposed branch uses no real CXR. The separate real-CXR reference now evaluates the **new synthetic-trained head** with real CXR, and therefore is not the earlier real-trained reference head. Preserve that distinction when comparing reports. The default output directory is also separate for synthetic-trained checkpoints.

Standalone proposed validation inference:

```bash
python Predict.py \
  --checkpoint runs/prediction_synthetic_single/version_0/checkpoints/best.ckpt \
  --split val --batch_size 4 --samples 1
```

`notebooks/synthetic_fusion_results.ipynb` displays the saved best-checkpoint validation scores and optional final test reports without starting inference. Original checkpoints and old result files remain available.
