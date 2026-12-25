"""Single-device local CLIs around the reference models and SYMILE adapters."""

from pathlib import Path
import argparse
import json
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from Data.data_modules import SymileDataModule
from Data.targets import TARGETS

PROJECT = Path(__file__).resolve().parents[1]
RESEARCH = PROJECT.parent


def parse_args(stage, argv=None):
    parser = argparse.ArgumentParser(description=f"Local reference PACX-MAE {stage}")
    parser.add_argument("--data_dir", type=Path, default=RESEARCH / "symile-mimic/symile-mimic-aws")
    parser.add_argument("--output_dir", type=Path, default=PROJECT / "runs" / stage)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_epochs", type=int, default=50 if stage == "distillation" else 40)
    parser.add_argument("--lr", type=float, default=1e-4 if stage == "distillation" else 3e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05 if stage == "distillation" else 0.01)
    parser.add_argument("--precision", default="16-mixed")
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_limit", type=int, help="Software checks only")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", type=Path)
    if stage == "distillation":
        parser.add_argument("--mae_checkpoint", type=Path, default=RESEARCH / "pipeline1/runs/mae/version_0/checkpoints/best.ckpt")
        parser.add_argument("--features_dir", type=Path, default=PROJECT / "features")
        parser.add_argument("--clip_weight", type=float, default=0.5)
        parser.add_argument("--regression_weight", type=float, default=1.0)
    else:
        parser.add_argument("--stage2_checkpoint", type=Path)
        action.add_argument("--eval_checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size < (2 if stage == "distillation" else 1):
        parser.error("Distillation needs a batch size of at least 2")
    if args.sample_limit is not None and args.sample_limit < args.batch_size:
        parser.error("sample_limit must cover at least one full batch")
    if stage == "classification" and not (args.stage2_checkpoint or args.resume or args.eval_checkpoint):
        parser.error("Provide --stage2_checkpoint, --resume, or --eval_checkpoint")
    return args


def run(stage, args):
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if stage == "distillation":
        from Modules.pacx_lit import CrossModalCXRDistillation
        manifests = [json.loads((args.features_dir / split / "manifest.json").read_text())
                     for split in ("train", "val")]
        if any(m["data_dir"] != str(args.data_dir.resolve()) for m in manifests):
            raise ValueError("Feature cache was created from another dataset directory")
        for key in ("ecg_sha256", "labs_sha256", "preprocessing_sha256"):
            if manifests[0][key] != manifests[1][key]:
                raise ValueError("Train and validation feature provenance differs")
        model = CrossModalCXRDistillation(
            mae_checkpoint_path=str(args.mae_checkpoint.resolve()), ablate_mode=None,
            tuning_strategy="lora", cxr_dim=768, ecg_dim=1024, labs_dim=256,
            clip_weight=args.clip_weight, regression_weight=args.regression_weight,
            learning_rate=args.lr, weight_decay=args.weight_decay,
            max_epochs=args.max_epochs, batch_size=args.batch_size)
        monitor, mode = "val/loss_total", "min"
        model.hparams["feature_provenance"] = manifests
    else:
        from Modules.symile_cl_lit import ClassificationLightningModule
        source = args.resume or args.eval_checkpoint
        if source:
            saved = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
            if saved["hyper_parameters"].get("comparison_stage") != "classification":
                raise ValueError("Expected a local PACX SYMILE classifier checkpoint")
            model = ClassificationLightningModule.load_from_checkpoint(source, map_location="cpu")
        else:
            model = ClassificationLightningModule(
                stage2_checkpoint=str(args.stage2_checkpoint.resolve()), lr=args.lr,
                weight_decay=args.weight_decay, max_epochs=args.max_epochs)
        monitor, mode = "val/auroc_macro", "max"
    model.hparams.update({"comparison_stage": stage, "seed": args.seed,
                         "data_dir": str(args.data_dir.resolve()),
                         "sample_limit": args.sample_limit, "targets": TARGETS})
    data = SymileDataModule(args.data_dir, stage,
                            features_dir=getattr(args, "features_dir", None),
                            batch_size=args.batch_size, num_workers=args.num_workers,
                            seed=args.seed, sample_limit=args.sample_limit)
    logger = CSVLogger(str(args.output_dir), name="")
    checkpoint = ModelCheckpoint(monitor=monitor, mode=mode, save_top_k=1,
                                 save_last=True, filename="best")
    trainer = pl.Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator,
                         devices=1, precision=args.precision, logger=logger,
                         callbacks=[checkpoint, LearningRateMonitor("epoch")],
                         gradient_clip_val=1.0 if stage == "distillation" else None,
                         deterministic=True, check_val_every_n_epoch=1, log_every_n_steps=1)
    if getattr(args, "eval_checkpoint", None):
        best = str(args.eval_checkpoint.resolve())
    else:
        trainer.fit(model, datamodule=data, ckpt_path=args.resume)
        best = checkpoint.best_model_path
        if not best:
            raise RuntimeError("No best checkpoint was saved")
    print("Best checkpoint:", best)
    print("Run directory:", logger.log_dir)
    if stage == "classification":
        trainer.test(model, datamodule=data, ckpt_path=best)
        results = model.test_results
        results.update({"checkpoint": best, "inputs": ["cxr"],
                        "sample_limit": args.sample_limit})
        output = Path(logger.log_dir)
        torch.save(results, output / "test_results_cxr.pt")
        counts = data.datasets["test"].label_counts(args.sample_limit)
        counts["AP"] = results["ap_per_finding"].numpy()
        counts["AUROC"] = results["auroc_per_finding"].numpy()
        counts.to_csv(output / "test_per_finding.csv", index=False)
        pd.DataFrame([{"method": "reference_pacx_cxr", "admissions": len(results["hadm_ids"]),
                       "macro_AP": results["macro_ap"], "macro_AUROC": results["macro_auroc"],
                       "AP_findings": int(results["ap_per_finding"].isfinite().sum()),
                       "AUROC_findings": int(results["auroc_per_finding"].isfinite().sum()),
                       "checkpoint": best, "sample_limit": args.sample_limit}]).to_csv(
                           output / "test_summary.csv", index=False)
        for split, dataset in data.datasets.items():
            dataset.label_counts(args.sample_limit).to_csv(output / f"label_counts_{split}.csv", index=False)
