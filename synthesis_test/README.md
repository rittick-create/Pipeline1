# Synthesized-CXR-only prediction experiment

This separate experiment trains a **new classifier on synthesized CXR embeddings**. Its only classifier input is a 1024-dimensional generated vector. ECG/labs condition the frozen diffusion generator but are never concatenated into the classifier. Real CXR images or real CXR embeddings are not loaded by these scripts.

The pretrained generator is the completed width-1024 Stage 1 checkpoint in `../pathgen/runs/diffusion_width1024/version_0/checkpoints/best.ckpt`. Nothing in PathGen is retrained or modified. This experiment tests whether generated representations support finding prediction after the classifier adapts to their distribution; it differs from substituting generated features into a classifier trained on real CXR embeddings.

## Commands

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/synthesis_test
```

Generate train/validation vectors once (three independent samples averaged per admission):

```bash
python prepare_embeddings.py --batch_size 4 --samples 3
```

This is expensive: 10,000 training admissions plus 750 validation admissions each undergo 3 × 1000 reverse steps. The generator's weights are fixed. Caches include labels, masks, IDs, source-checkpoint SHA256, and metadata fingerprints. Existing caches are not overwritten silently; use a new `--cache_dir` consistently if regeneration is desired. The previous PathGen validation results remain unchanged.

Train only the new MLP:

```bash
python train_classifier.py --batch_size 256 --epochs 50 --patience 5
```

Classifier: `Linear(1024,256) -> GELU -> Dropout(0.1) -> Linear(256,14)`. Masked BCE ignores -1/NaN; AdamW lr 0.001, weight decay .01. Select best checkpoint by validation macro AUROC, with patience 5 and maximum 50 epochs. This stage uses cached features, so batch 256 does not require 256 ECG forward passes. Best/last checkpoints and automatically computed best-checkpoint validation results are in `runs/classifier/version_N/`.

Inspect those validation results in `results.ipynb`. No generation command is needed again for the automatically saved validation tables.

Optional fresh validation generation (allows checking stability across random samples):

```bash
python evaluate.py \
  --classifier_checkpoint runs/classifier/version_0/checkpoints/best.ckpt \
  --split val
```

Only when ready for final testing:

```bash
python evaluate.py \
  --classifier_checkpoint runs/classifier/version_0/checkpoints/best.ckpt \
  --split test
```

Final test selects the same 464 unique aligned admissions and reads no CXR arrays/cache. Reports go to `runs/test_evaluation/`. Unknown labels remain masked; undefined AP/AUROC are excluded from their macro means. No image generation or claim of anatomical reconstruction is involved.

Resume the head with the original settings and total epoch limit:

```bash
python train_classifier.py --epochs 50 \
  --resume runs/classifier/version_0/checkpoints/last.ckpt
```

Source reuse: `../pathgen` supplies the frozen generator, SYMILE ECG/labs preprocessing, label masks, and metrics. See its `SOURCES.md` for source attribution and PathGen/ECGFounder/JF notices. The previously trained real-CXR probe is not used in this new experiment.
