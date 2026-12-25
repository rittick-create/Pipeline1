# Shared single-sample synthetic test cache

All files in this addition are new. Existing code, notebooks, training caches, checkpoints and reports remain unchanged.

## 1. Generate test features once

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pathgen_v2

python Prepare_Synthetic_Test.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 4
```

Use the exact frozen diffusion checkpoint used to generate the classifiers' train/validation caches. This explicitly accesses the held-out test set for final evaluation. It does not train or select any model. No test labels are passed into the encoders or diffusion sampling.

The existing test admission selection retains `label == 1` retrieval rows with `hadm_id == label_hadm_id`. For the current dataset, that gives 464 unique clinical admissions from 4,640 retrieval rows. The original NPY row indices are preserved; the count is derived from metadata, not hard-coded.

For each admission, compute frozen ECG and lab features and **one** 100-step DDIM-generated CXR spatial tensor. Denormalize its spatial features and average its 16 tokens into a 1024-dimensional CXR embedding. Store `[ECG1024, labs256, generatedCXR1024]` as one 2304-dimensional vector. No averaging across independent samples is performed. No real CXR arrays/cache or JF encoder are loaded.

Outputs under `cache/fusion_synthetic_test_single/`:

- `test.pt`: `(N,2304)` feature tensor, labels, validity masks, admission IDs, subject IDs, original array indices, target order and provenance. For N=464, feature values occupy about 4.1 MiB.
- `test_admissions.csv`: IDs and original NPY row indices.
- `test_label_counts.csv`: known positives, known negatives, uncertain and unreported counts for all 14 findings.
- `settings.json`: checkpoint/hash, seed, batch size and single-sample DDIM policy.

Existing output files are never silently overwritten. Use `--cache_dir /new/path` to intentionally create another test cache. All three classifiers must receive the same cache for a matched comparison.

## 2. Run three separate test notebooks

```bash
python -m jupyter lab notebooks/test_set_synthetic/
```

Choose the existing `symile-drfuse` Python kernel. The new notebooks are:

1. `01_synthetic_cxr_only.ipynb`
2. `02_weighted_70_30.ipynb`
3. `03_normal_concat.ipynb`

Each lists the available classifier run versions, displays the selected `best.ckpt` path and existence check, and shows training/cache settings. The initial selection is the latest numbered run; change `RUN` if the intended completed experiment is another version. The `best.ckpt` within that run was selected using validation AUROC, not test scores.

Running all cells performs only classifier-head inference on the shared cache. It shows macro AP/AUROC and eligible finding counts, per-finding metrics for all 14 targets, and full label counts in separate output cells. It does not resample diffusion, train any weights, or open raw modality arrays. CXR-only receives `features[:,1280:]`; concatenation and weighted heads receive all 2304 features.

Notebook reports go to `runs/synthetic_test_shared/{condition}/version_N/`. All reports record the same test-cache hash and generator hash. Every classifier's saved generator hash must match the cache generator. A concatenation checkpoint trained on real CXR or an ECG/labs baseline checkpoint is rejected; use the classifier trained with `--synthetic`.

## 3. Optional command-line evaluation

Instead of notebooks, these commands use the same evaluator and cache. Substitute your selected classifier versions:

```bash
python Evaluate_Synthetic_Test.py \
  --condition cxr_only \
  --checkpoint runs/prediction_synthetic_cxr_only/version_0/checkpoints/best.ckpt

python Evaluate_Synthetic_Test.py \
  --condition weighted_70_30 \
  --checkpoint runs/prediction_synthetic_weighted_70_30/version_0/checkpoints/best.ckpt

python Evaluate_Synthetic_Test.py \
  --condition concat \
  --checkpoint runs/prediction_synthetic_single/version_0/checkpoints/best.ckpt
```

CLI reports default to `runs/synthetic_test_shared/{condition}/`; an explicit `--output_dir` can keep multiple selected runs separate. Pass `--cache_dir` consistently if preparation used a custom path. Head evaluation defaults to CPU because cached features are small; diffusion generation uses CUDA when available.

Each evaluation writes `test_summary.csv`, `test_per_finding.csv`, `test_label_counts.csv`, `test_results.pt`, and `settings.json`. NaN/-1 labels remain masked; undefined per-finding metrics are excluded from their macro averages. Validation and test metrics must be kept separate when comparing results.

Only small synthetic fixture tests were executed during implementation, not clinical test generation or evaluation.
