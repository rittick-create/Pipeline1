# Separate synthesized-CXR-only classifier

This experiment trains a fresh `1024 → Linear256 → GELU → Dropout0.1 → Linear14` MLP on generated pooled CXR features only. It uses the same masked BCE, AdamW lr=0.001/weight decay=0.01, validation macro AUROC selection, max 50 epochs and patience 5 as the preceding heads. All 14 findings remain included; NaN/-1 labels stay excluded by their masks.

The existing fusion cache stores `[ECG1024, labs256, generatedCXR1024]`. The new data adapter selects only `features[:, 1280:]`. ECG and lab coordinates are never sent to the classifier. Cached features contain one DDIM-generated CXR per admission, pooled across its 16 spatial positions. No new cache or generation is needed for training/validation, and no existing cache is overwritten.

ECG/labs were used by the frozen generator to synthesize these CXR features; this experiment tests **classification from that generated representation alone**, not independence from ECG/labs in the upstream generation process.

## Train

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pathgen_v2

python Stage2_Synthetic_CXR_Only.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 256 --epochs 50 --patience 5
```

Use the same actual diffusion checkpoint that produced `cache/fusion_synthetic_single/`. During classifier training this file is hashed for provenance but its encoder/diffusion weights are **not loaded**. Only the small new classifier is trained. `--batch_size 256` refers to cached vectors, not ECG records or diffusion sampling batches.

The new run is `runs/prediction_synthetic_cxr_only/version_N/`, containing:

- `checkpoints/best.ckpt` and `last.ckpt`: classifier weights and generator/cache provenance; no generator weights.
- `validation_summary.csv`: macro AP/AUROC and eligible finding counts from the best checkpoint.
- `validation_per_finding.csv`: AP/AUROC and known-positive/negative counts for each finding.
- `validation_results.pt`: probabilities, labels/masks and admission IDs.
- `metrics.csv` and `settings.json`.

The train/validation cache hashes, target ordering, metadata alignment, single-sample policy, generator hash and patient disjointness are checked. Checkpoints from the earlier fusion models cannot be resumed into this different architecture.

To resume this classifier, repeat the same training arguments and add:

```bash
--resume runs/prediction_synthetic_cxr_only/version_0/checkpoints/last.ckpt
```

Keep the epoch maximum as a total limit. Resumption creates a new logger version and restores optimizer/epoch/early-stopping state.

## Inspect validation

Open `notebooks/synthetic_cxr_only_results.ipynb` after training. It shows checkpoint paths/existence, settings, epoch curves and best-checkpoint validation AP/AUROC, including per-finding scores. `notebooks/synthetic_cxr_only_inputs.ipynb` inspects cache shapes and verifies that only the final 1024 coordinates reach the new head. Neither notebook trains or generates data.

To recompute the best classifier's validation report from the same fixed cache:

```bash
python Evaluate_Synthetic_CXR_Only.py \
  --checkpoint runs/prediction_synthetic_cxr_only/version_0/checkpoints/best.ckpt \
  --split val
```

Reports go to `runs/synthetic_cxr_only_val/`. Validation does not regenerate embeddings, ensuring that it matches the classifier-selection data.

## Explicit final test

Use test only after validation-based model development is complete:

```bash
python Evaluate_Synthetic_CXR_Only.py \
  --checkpoint runs/prediction_synthetic_cxr_only/version_0/checkpoints/best.ckpt \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --split test --batch_size 4
```

This new evaluator restores the matching frozen generator, loads test ECG/labs for conditioning, generates **one** CXR embedding per unique positive-aligned clinical test admission, pools the 16 spatial tokens, then feeds only its 1024 CXR coordinates to the classifier. No real CXR arrays, CXR cache, JF encoder, or direct ECG/lab classifier features are used. There is no sample-count switch or three-sample averaging. Final test output is `runs/synthetic_cxr_only_test/` with summary, per-finding metrics, predictions and settings.

## New files only

- `Models/synthetic_cxr_only.py`
- `Modules/synthetic_cxr_only_lit.py`
- `Data/synthetic_cxr_only.py`
- `Utils/synthetic_cxr_only.py`
- `Stage2_Synthetic_CXR_Only.py`
- `Evaluate_Synthetic_CXR_Only.py`
- `notebooks/synthetic_cxr_only_results.ipynb`
- `notebooks/synthetic_cxr_only_inputs.ipynb`
- `tests/test_synthetic_cxr_only.py`

Existing scripts, notebooks, caches, checkpoints and reports are not modified. Reusable data validation, metrics, and Lightning callbacks are imported from the earlier implementation. No clinical training or generation was run during creation.
