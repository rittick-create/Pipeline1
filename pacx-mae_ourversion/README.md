# PACX-MAE local comparison

This folder runs the original PACX direction using Pipeline1's saved Stage 1 initialization. Stage 2 trains the CXR encoder against frozen ECGFounder and lab DAE features. Stage 3 freezes the final CXR encoder and trains a 14-output linear classifier on SYMILE-MIMIC.

## Source and adaptations

`Models/models.py`, `Models/mae.py`, `Modules/cl_lit.py`, `Modules/mae_lit.py`, and `Utils/utils.py` are copied unchanged from `../Pacx mae original`. Other supplied reference model/module files are retained for inspection. `README_original.md` preserves the original project description.

`Modules/pacx_lit.py` preserves the original Stage 2 architecture, LoRA tuning rules, projections, regression heads, contrastive/cosine losses, loss weights, and optimizer. Its MAE loading now excludes the unused MAE mask token and strictly checks all encoder keys. LoRA uses the released code's defaults, including rank 8 and alpha 16. The reference CXR encoder's normalization configuration is retained.

The original Stage 2 requires precomputed physiological embeddings. `Scripts/extract_features.py` generates those from the same official ECGFounder checkpoint and Pipeline1 Stage 1 lab checkpoint. ECG adaptation is copied from Pipeline1 so both experiments use the same preprocessing. It reads only train and validation arrays, with no label supervision. Features and source checkpoint SHA-256 hashes are saved locally under `features`.

The original Stage 3 does not define SYMILE clinical classification. `Modules/symile_cl_lit.py` adapts it to our 14 targets, masks, and clinical test cohort. It reuses the original classifier's AdamW parameter grouping and warmup/cosine scheduler. `Models/cxr_probe.py` uses the original CXR classifier architecture, strictly loads the complete Stage 2 LoRA encoder, merges its adapters, freezes it, and trains a new Linear(768, 14). Its loader reads all encoder weights from Stage 2, avoiding the reference loader's additional hardcoded MAE path.

Local entry points use CSV logging, one device, configurable precision, batch size 4, and zero workers by default. Stage 2 retains the original strong train augmentations, mixed precision default, gradient clipping, 50-epoch maximum, and validation-loss checkpoint selection. Stage 3 uses 40 epochs and validation macro AUROC selection. There is no early stopping. This is a locally adapted reference comparison with the shared one-epoch Stage 1 initialization. Batch size and teacher training duration differ from the paper's full training setup.

## Run in order

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pacx-mae_ourversion
```

### Extract the frozen Stage 1 targets once

```bash
python Scripts/extract_features.py \
    --labs_checkpoint ../pipeline1/runs/labs/version_0/checkpoints/best.ckpt \
    --ecg_checkpoint ../ecgfounder/checkpoint/12_lead_ECGFounder.pth \
    --batch_size 4
```

Defaults use `../symile-mimic/symile-mimic-aws` and save complete train/validation features under this folder's `features`. The output includes admission IDs and a manifest for each split. A completed cache is preserved. Use `--output_dir features_another_run` for another lab checkpoint, and pass that directory as `--features_dir` in Stage 2. If extraction is interrupted, completed splits remain usable. Repeat into a new output directory to generate a new complete pair of splits.

### Original Stage 2 direction

```bash
python Stage2_PACX.py \
    --mae_checkpoint ../pipeline1/runs/mae/version_0/checkpoints/best.ckpt \
    --features_dir features \
    --max_epochs 50 \
    --batch_size 4
```

The original loss is 0.5 times contrastive loss plus 1.0 times regression loss. The regression heads predict ECG and lab embeddings from CXR separately. Both physiology encoders remain fixed through their precomputed features. Only the original LoRA/norm CXR parameters and projection/regression heads train.

### SYMILE Stage 3 linear probe and final test

```bash
python Stage3_CL.py \
    --stage2_checkpoint runs/distillation/version_0/checkpoints/best.ckpt \
    --max_epochs 40 \
    --batch_size 4
```

Use the actual Stage 2 version folder printed by training. Stage 3 uses CXR alone for train, validation, and test. All 14 targets include No Finding. Known 0/1 labels contribute to loss and metrics. Uncertain -1 and unreported NaN are masked. Retrieval-negative test repetitions are excluded by retaining positive matched admission rows, leaving 464 clinical test admissions. The train/validation/test patient separation is checked.

After training, the best validation-AUROC classifier is automatically tested. The run directory contains `test_summary.csv`, `test_per_finding.csv`, `test_results_cxr.pt`, label-count CSVs, metrics, hyperparameters, and best/last checkpoints. Undefined per-finding AUROC is recorded as NaN and excluded from its macro average. AP uses findings with at least one known positive, matching Pipeline1.

### Evaluate a saved Stage 3 checkpoint

```bash
python Stage3_CL.py \
    --eval_checkpoint runs/classification/version_0/checkpoints/best.ckpt \
    --batch_size 4
```

### Resume either training stage

```bash
python Stage2_PACX.py \
    --resume runs/distillation/version_0/checkpoints/last.ckpt \
    --max_epochs 50 --batch_size 4

python Stage3_CL.py \
    --resume runs/classification/version_0/checkpoints/last.ckpt \
    --max_epochs 40 --batch_size 4
```

Keep the same feature cache, initialization paths, split, seed, batch size, and precision when resuming. The epoch limit is the total target epoch count. Both CLIs accept `--accelerator cpu --precision 32-true` for CPU checks and `--sample_limit` for small software checks. Sample-limited results are marked in saved outputs and are unsuitable for the final research comparison.

SYMILE test inputs are first opened during Stage 3 evaluation. The original reference directory and Pipeline1 code remain independent. Training outputs, feature arrays, and downloaded weights are excluded from this folder's Git tracking.
