# Pipeline1 V2

JF Healthcare CXR teacher with fully trainable ECGFounder and labs students.

## Default experiment

The first stage reuses three saved checkpoints. It requires no pretraining run.

| Component | Initialization | Stage 2 behavior |
| --- | --- | --- |
| JF DenseNet-121 | `../jfhealthcare/reference/config/pre_train.pth` | Frozen, evaluation mode, no gradients |
| ECGFounder | `../ecgfounder/checkpoint/12_lead_ECGFounder.pth` | Entire ECG backbone trainable |
| Labs DAE encoder | `../pipeline1/runs/labs/version_0/checkpoints/best.ckpt` | Entire encoder trainable |

The JF architecture is copied from the existing official repository. Its weights are strictly loaded, including the original classifier parameters. The teacher forward pass extracts the DenseNet backbone's global-average-pooled 1024-dimensional features before the disease-specific attention/pooling/classifier heads. These are the regression targets. The original five finding probabilities are separate from this feature representation.

Stage 2 computes all embeddings during each batch. CXR features pass through a trainable 1024-to-256 projection. ECG and labs features pass through 1024-to-256 and 256-to-256 projections. Symmetric contrastive losses align each student's projection with CXR. Separate ECG-to-CXR and labs-to-CXR heads each predict the raw 1024-dimensional teacher embedding using cosine-distance regression. The pairwise losses are averaged, and total loss is `0.5 * contrastive + 1.0 * regression`.

The ECG backbone's base learning rate is `1e-5`. Labs, the projection/regression heads, and the learned temperature use `1e-4`. The inherited five-epoch warmup and cosine schedule scale both rates. AdamW uses weight decay 0.05. The maximum is 50 epochs with best validation total-loss checkpointing. There is no early stopping. Full ECG fine-tuning increases the memory required during training; batch size 4 is the initial setting.

Stage 3 loads the trained V2 ECG/labs encoders and freezes them. Their raw embeddings concatenate into 1280 dimensions. Only a new Linear(1280, 14) classifier trains, using masked BCEWithLogits, AdamW at 0.003 with weight decay 0.01, and a 40-epoch cosine schedule. Best validation macro AUROC selects the checkpoint, followed by final testing. The CXR teacher is absent from Stage 3.

## CXR preprocessing

`Data/cxr_preprocessing.py` implements the JF checkpoint-era sequence from commit `6fe16f2`. It performs histogram equalization on an 8-bit grayscale image, expands RGB and converts to float, resizes with aspect ratio preserved, pads to 512x512 with pixel value 128, then applies a 3x3 Gaussian blur and `(pixel - 128) / 64` normalization. This ordering reproduced the released classifier's CheXpert validation AUROCs within 0.0002 in our earlier check.

For SYMILE's `(3, 320, 320)` ImageNet-normalized arrays, the loader first reverses ImageNet normalization, clips and rounds back to 8-bit RGB, and converts to grayscale. It then applies the same JF sequence. SYMILE's prior resizing and cropping are retained and cannot be reversed. This adaptation does not recreate the original uncropped source image. The preprocessing protocol is recorded in V2 checkpoints.

ECG filtering, lead ordering, and record-level normalization match the previous Pipeline1 adapter. Lab inputs combine the 50 percentile values with 50 observation indicators. The indicator is 1 for observed and 0 for missing. Missing lab values are replaced by zero while their indicator is retained.

## Splits and labels

Stage 1 lab pretraining and Stage 2 load only SYMILE train and validation arrays. Test access is rejected before array loading in those stages. Stage 3 train and validation also use their corresponding existing splits. The final evaluation retains the positive matched retrieval rows from the test CSV, preserving their original array positions and yielding 464 clinical admissions. Patient separation and CSV/array admission order are checked.

All 14 targets include No Finding. Clinical label 0 or 1 contributes to the Stage 3 loss and metrics. Label -1 or NaN has mask False and a zero placeholder. AP is defined for findings with known positives; AUROC requires both known classes. Undefined scores remain NaN and are excluded from the relevant macro average. Positive, negative, uncertain, and unreported counts are saved.

## Run the default experiment

Use the existing environment. `Env/requirements.txt` also records the runtime dependencies for a new environment.

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/pipeline1_v2
```

Start at Stage 2. These initialization files already exist locally.

```bash
python Stage2_PACX.py \
    --cxr_checkpoint ../jfhealthcare/reference/config/pre_train.pth \
    --ecg_checkpoint ../ecgfounder/checkpoint/12_lead_ECGFounder.pth \
    --labs_checkpoint ../pipeline1/runs/labs/version_0/checkpoints/best.ckpt \
    --epochs 50 --batch_size 4 \
    --ecg_lr 0.00001 --lr 0.0001
```

Stage 2 prints its actual best checkpoint path. Substitute its run version below if necessary.

```bash
python Stage3_CL.py \
    --stage2_checkpoint runs/distillation/version_0/checkpoints/best.ckpt \
    --epochs 40 --batch_size 4
```

Stage 3 automatically tests the best classifier. It writes `test_summary.csv`, `test_per_finding.csv`, `test_results_student.pt`, label-count reports, metrics, hyperparameters, and best/last checkpoints under its classification run directory. To repeat evaluation of a saved classifier, run the following command with the appropriate classification version.

```bash
python Stage3_CL.py \
    --eval_checkpoint runs/classification/version_0/checkpoints/best.ckpt \
    --batch_size 4
```

Open `results_notebooks/training_results.ipynb`, select the symile-drfuse kernel, and set RUN_DIR to inspect the saved reports and checkpoint paths.

## Resume training

Keep the saved learning rates, weight decay, seed, sample limit, and Stage 2 loss weights. Use the same dataset and admission ordering; its directory can move. The maximum epoch count is the desired total across the run.

```bash
python Stage2_PACX.py \
    --resume runs/distillation/version_0/checkpoints/last.ckpt \
    --epochs 50 --batch_size 4

python Stage3_CL.py \
    --resume runs/classification/version_0/checkpoints/last.ckpt \
    --epochs 40 --batch_size 4
```

V2 stage checkpoints have a separate protocol identifier. Stage 3 rejects the earlier MAE/partial-ECG Stage 2 checkpoints. Resume and evaluation load the saved teacher/student parameters from the stage checkpoint, so the original initialization files are needed only for a fresh Stage 2 run. Classification checkpoints contain both frozen student encoders and the classifier.

## Optional training from random initialization

The following entry points and source are included for inspection and further experiments. They are optional in the default pretrained workflow.

### Train JF CXR and labs encoders

```bash
python Stage1_CXR.py --epochs 3 --batch_size 4
python Stage1_Labs.py --epochs 50 --batch_size 256
```

Stage1_CXR constructs the complete original JF classifier with random weights. Its Lightning wrapper reuses the original per-task batch-weighted BCE loss and the original uncertainty policy, where uncertain Edema/Atelectasis labels become positive and other uncertain labels become negative, and blank labels become negative. It uses the checkpoint-era JF preprocessing with random horizontal flipping for training, Adam, and a learning-rate drop after two epochs. It selects the best checkpoint using image-level validation macro AUROC. This is a local training adapter; augmentation, sampling, batch size, and validation frequency differ from the original multi-GPU training recipe. The original training file is preserved under `third_party/jfhealthcare/train_original.py` for comparison. It retains original repository imports and is reference material; the supported local entry point is Stage1_CXR.py.

Stage1_Labs reuses the existing mask-aware DAE architecture and training module. It trains on SYMILE train labs, validates with repeatable corruption on validation labs, and uses no test data. To use freshly trained CXR/labs checkpoints, pass their respective `runs/cxr/version_N/checkpoints/best.ckpt` and `runs/labs/version_N/checkpoints/best.ckpt` paths to Stage 2.

### Train students from random weights on our distillation task

```bash
python Stage2_PACX.py \
    --random_ecg_init --random_labs_init \
    --epochs 50 --batch_size 4
```

These flags initialize the ECG/labs encoders randomly before Stage 2 training. The CXR teacher still loads a trained checkpoint. Omit a flag to use that student's pretrained checkpoint. This supports training our students from scratch on our task. Reproducing ECGFounder's original over-ten-million-record pretraining requires its original data and training protocol. The full Net1D architecture is in `Models/net1d.py`; the official downstream training notebook and related source are preserved under `third_party/ecgfounder`. They require their original dataset paths and additional dependencies as described in the upstream README.

## Verification scope

This version was reviewed using syntax, import, source-consistency, CLI, checkpoint metadata/shape, and control-flow checks. No V2 model forward pass, training run, or evaluation run was launched during creation, following the requested workflow. Runtime execution and research performance remain to be verified when the commands are run.
