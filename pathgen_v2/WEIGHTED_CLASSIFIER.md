# Separate 70/30 weighted-logit classifier

Reuse the already generated single-sample train/validation fusion caches. This new experiment uses two MLP branches. The previous concatenation source files, caches, checkpoints and results remain available:

- Synthesized CXR1024 → Linear1024,256 → GELU → Dropout0.1 → Linear256,14.
- ECG1024 + labs256 → Linear1280,256 → GELU → Dropout0.1 → Linear256,14.

The raw logits are combined as `final_logits = 0.7 * cxr_logits + 0.3 * ecg_labs_logits`. Existing masked BCEWithLogits is applied to the combined logits. Sigmoid is applied after fusion for probabilities. Both branch heads are trained jointly; no separate auxiliary losses are added. Encoders and diffusion remain frozen. These are fixed coefficients, not guaranteed fractions of predictive influence because branch logit magnitudes are learned.

Start a **fresh classifier run**, without `--resume` from a concatenation-head checkpoint. Diffusion retraining and cache regeneration are not needed:

```bash
python Stage2_Weighted_Prediction.py \
  --diffusion_checkpoint runs/diffusion/version_0/checkpoints/best.ckpt \
  --batch_size 256 --epochs 50 --patience 5
```

New checkpoints and validation reports go to `runs/prediction_synthetic_weighted_70_30/version_N/`. Use `notebooks/weighted_fusion_results.ipynb` to read them. The earlier concatenation experiment remains available under `runs/prediction_synthetic_single/`. The new architecture cannot resume a concatenation-head checkpoint. Resume only a weighted checkpoint with this new training script. Use the separate weighted evaluator so the correct class is restored.

For a later final evaluation:

```bash
python Evaluate_Weighted.py \
  --prediction_checkpoint runs/prediction_synthetic_weighted_70_30/version_0/checkpoints/best.ckpt \
  --baseline_checkpoint runs/baseline/version_0/checkpoints/best.ckpt \
  --output_dir runs/final_test_synthetic_weighted_70_30 \
  --batch_size 4 --samples 1
```

Use validation to compare the fixed-weight head with the concatenation head; a larger CXR coefficient does not guarantee higher AUROC. The real-CXR reference in this evaluator uses the same new weighted head, substituting real pooled CXR features only in its separately labelled reference branch.

Separate files:

- `Models/weighted_prediction.py`: two branch heads and fixed 70/30 logit equation.
- `Modules/weighted_prediction_lit.py`: subclass reusing established masked loss, metrics and frozen-encoder behavior.
- `Stage2_Weighted_Prediction.py`: training and saved validation reports.
- `Evaluate_Weighted.py`: final three-condition evaluation using the weighted head and original baseline class.
- `Predict_Weighted.py`: standalone generated-input inference with one sample.
- `notebooks/weighted_fusion_results.ipynb`: reads the new saved results.

Run from `/home/rittick-dutta/Desktop/Research/pathgen_v2` in the `symile-drfuse` environment. No extra embedding preparation is needed. No clinical training or generation was run during implementation.
