# JF Healthcare CheXpert evaluation

This folder holds the released JF Healthcare DenseNet-121 classifier and its source-based evaluation adapter. The local CheXpert dataset remains in `../chexpert`.

## Available evaluation split

The local download has `valid.csv` with 234 images from 200 patients. Its five competition findings have binary reference labels. There is no local test-label CSV. Default results therefore describe image-level validation performance. The Stanford leaderboard uses a separate hidden test evaluation, and the ensemble score is a separate result.

## Run yourself

```bash
conda activate symile-drfuse
cd /home/rittick-dutta/Desktop/Research/jfhealthcare
python -m pip install -r requirements.txt

python evaluate_chexpert.py --batch_size 4
```

The full official repository includes `reference/config/pre_train.pth` with both the encoder and five classification heads. The evaluator uses this checkpoint by default, so a separate weight download is unnecessary. Evaluation needs those heads to directly predict Cardiomegaly, Edema, Consolidation, Atelectasis, and Pleural Effusion. The checkpoint is loaded with strict key matching. The script disables the redundant initial ImageNet download.

The default `--preprocessing checkpoint-era` reproduces the sequence in commit `6fe16f2`, where the weights were released. It applies histogram equalization, RGB float conversion, aspect-preserving resize and mean-value border padding to 512x512, then Gaussian blur and `(pixel - 128) / 64` scaling. The later repository code moves Gaussian blur before resize and processes integer pixels. `--preprocessing current` retains that later sequence for comparison. It reads the original CheXpert image files. The full official Git repository is cloned under `reference`, including its training scripts, model code, configuration, documentation, and Git history. Its setup commit is recorded in `SOURCE.md`. The evaluation wrapper imports the original model and preprocessing files directly from this clone.

Evaluation writes `summary.csv`, `per_finding.csv`, `predictions.csv`, and `evaluation_settings.json` under `results/chexpert_validation`. It reports AP and AUROC for the five released heads and their macro averages. Only known 0/1 labels contribute to metrics. The other CheXpert findings would require training additional heads. No training happens in this evaluation.

Use `--device cpu` for CPU evaluation. `--csv`, `--data_dir`, `--checkpoint`, and `--output_dir` can be overridden for another labeled evaluation split. Checkpoint weights and evaluation outputs are excluded from Git tracking.

## Study-level README comparison

The evaluator also follows `reference/bin/roc.py` to combine views within each study. Cardiomegaly uses minimum probability, Edema maximum, and the other three findings mean probability. Labels use the maximum across views. These produce `study_per_finding.csv`, `study_predictions.csv`, and `study_summary.csv`. The per-finding report includes the README AUROCs and the observed differences. The original image-level reports remain separately labeled. Using study aggregation together with checkpoint-era preprocessing reproduces the README AUROCs to within 0.0002 for every finding. The earlier discrepancy came from using the later preprocessing sequence.

The checkpoint-era preprocessing check is saved separately under `results/chexpert_checkpoint_era` so the earlier current-code results remain available.
