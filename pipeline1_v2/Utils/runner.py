"""V2 CLIs with pretrained initialization and optional encoder pretraining."""

import argparse
from pathlib import Path
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from Data.data_modules import PipelineDataModule
from Data.targets import TARGETS
from Models.models import read_checkpoint, PROTOCOL, CXR_PREPROCESSING
from Models.ecg_founder import DEFAULT_ECG
from Models.jf_encoder import DEFAULT_JF
from Modules.cxr_lit import CXRLightningModule
from Modules.labs_lit import LabsDAELightning
from Modules.pacx_lit import CrossModalDistillation
from Modules.cl_lit import ClassificationLightningModule

PROJECT = Path(__file__).resolve().parents[1]


def parse_args(stage, argv=None):
    parser = argparse.ArgumentParser(description=f"Pipeline1_v2 {stage}")
    default_root = (
        PROJECT.parent / "chexpert/chexpertchestxrays-u20210408"
        if stage == "cxr"
        else PROJECT.parent / "symile-mimic/symile-mimic-aws"
    )
    parser.add_argument("--data_dir", type=Path, default=default_root)
    parser.add_argument("--output_dir", type=Path, default=PROJECT / "runs" / stage)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--epochs",
        type=int,
        default={"cxr": 3, "labs": 50, "distillation": 50, "classification": 40}[stage],
    )
    parser.add_argument(
        "--lr",
        type=float,
        default={
            "cxr": 1e-4,
            "labs": 3e-4,
            "distillation": 1e-4,
            "classification": 3e-3,
        }[stage],
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default={
            "cxr": 0.0,
            "labs": 0.01,
            "distillation": 0.05,
            "classification": 0.01,
        }[stage],
    )
    parser.add_argument("--ecg_lr", type=float, default=1e-5)
    parser.add_argument("--clip_weight", type=float, default=0.5)
    parser.add_argument("--regression_weight", type=float, default=1.0)
    parser.add_argument("--cxr_checkpoint", type=Path, default=DEFAULT_JF)
    parser.add_argument(
        "--labs_checkpoint",
        type=Path,
        default=PROJECT.parent / "pipeline1/runs/labs/version_0/checkpoints/best.ckpt",
    )
    parser.add_argument(
        "--random_ecg_init",
        action="store_true",
        help="Stage 2 ECG training from random weights",
    )
    parser.add_argument(
        "--random_labs_init",
        action="store_true",
        help="Stage 2 labs training from random weights",
    )
    parser.add_argument("--ecg_checkpoint", type=Path, default=DEFAULT_ECG)
    parser.add_argument("--stage2_checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", default="32-true")
    parser.add_argument("--accelerator", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--cpu_threads", type=int, default=2)
    parser.add_argument(
        "--sample_limit",
        type=int,
        help="Limit each cohort for an implementation check; leave unset for research runs.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--eval_checkpoint", type=Path, help="Stage 3 evaluation only")
    args = parser.parse_args(argv)
    if (
        args.batch_size < 1
        or args.epochs < 1
        or (stage in ("cxr", "distillation") and args.batch_size < 2)
    ):
        parser.error(
            "Use positive epochs and batches; CXR training and Stage 2 need batch_size >= 2"
        )
    if args.sample_limit is not None and args.sample_limit < args.batch_size:
        parser.error("sample_limit must cover at least one full batch")
    if args.lr <= 0 or args.ecg_lr <= 0 or args.weight_decay < 0:
        parser.error("Use positive learning rates and nonnegative weight decay")
    if args.num_workers < 0 or args.cpu_threads < 1:
        parser.error("Use nonnegative workers and positive CPU thread count")
    if (
        min(args.clip_weight, args.regression_weight) < 0
        or args.clip_weight + args.regression_weight == 0
    ):
        parser.error("Loss weights must be nonnegative with at least one positive")
    if args.eval_checkpoint and stage != "classification":
        parser.error("Testing is reserved for Stage 3")
    if not args.resume and not args.eval_checkpoint:
        required = []
        if stage == "distillation":
            required = ["cxr_checkpoint"]
            if not args.random_ecg_init:
                required.append("ecg_checkpoint")
            if not args.random_labs_init:
                required.append("labs_checkpoint")
        elif stage == "classification":
            required = ["stage2_checkpoint"]
        for name in required:
            path = getattr(args, name)
            if path is None or not path.is_file():
                parser.error(f"--{name} must point to an existing checkpoint")
    return args


def make_model(stage, args):
    if stage == "cxr":
        model = CXRLightningModule(lr=args.lr, weight_decay=args.weight_decay)
        monitor, mode = "val/auroc_macro", "max"
    elif stage == "labs":
        model = LabsDAELightning(
            input_dim=50, lr=args.lr, weight_decay=args.weight_decay
        )
        monitor, mode = "val/denoising_mse", "min"
    elif stage == "distillation":
        model = CrossModalDistillation(
            lr=args.lr,
            ecg_lr=args.ecg_lr,
            weight_decay=args.weight_decay,
            max_epochs=args.epochs,
            clip_weight=args.clip_weight,
            regression_weight=args.regression_weight,
        )
        if not args.resume:
            model.initialize_encoders(
                args.cxr_checkpoint.resolve(),
                None if args.random_ecg_init else args.ecg_checkpoint.resolve(),
                None if args.random_labs_init else args.labs_checkpoint.resolve(),
            )
        monitor, mode = "val/loss_total", "min"
    else:
        model = ClassificationLightningModule(
            lr=args.lr, weight_decay=args.weight_decay, max_epochs=args.epochs
        )
        if not args.resume and not args.eval_checkpoint:
            model.model.load_students(args.stage2_checkpoint)
        monitor, mode = "val/auroc_macro", "max"
    model.save_hyperparameters(
        {
            "stage": stage,
            "protocol": PROTOCOL,
            "seed": args.seed,
            "sample_limit": args.sample_limit,
            "data_dir": str(args.data_dir.resolve()),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "precision": args.precision,
            "targets": list(TARGETS) if stage == "classification" else [],
            "stage2_checkpoint": str(args.stage2_checkpoint.resolve())
            if args.stage2_checkpoint
            else None,
            "cxr_preprocessing": CXR_PREPROCESSING,
        }
    )
    return model, monitor, mode


def validate_checkpoint(stage, args):
    source = args.resume or args.eval_checkpoint
    if source:
        saved = read_checkpoint(source)
        h = saved["hyper_parameters"]
        if h.get("stage") != stage or h.get("protocol") != PROTOCOL:
            raise ValueError("Checkpoint belongs to a different stage/protocol")
        if args.resume:
            for key in ("lr", "weight_decay", "seed", "sample_limit"):
                if h[key] != getattr(args, key):
                    raise ValueError(
                        f"Checkpoint setting differs for {key}; use its saved value {h[key]}"
                    )
            if stage == "distillation":
                for key in ("clip_weight", "regression_weight", "ecg_lr"):
                    if h[key] != getattr(args, key):
                        raise ValueError(f"Resume with saved {key}")
        if h.get("cxr_preprocessing") != CXR_PREPROCESSING:
            raise ValueError("Checkpoint CXR preprocessing protocol differs")
        if stage == "classification" and h.get("targets", TARGETS) != TARGETS:
            raise ValueError("Checkpoint targets or target order differ")
        del saved
    return source, h if source else {}


def run(stage, argv=None):
    args = parse_args(stage, argv)
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    source, h = validate_checkpoint(stage, args)
    data = PipelineDataModule(
        stage,
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.seed,
        args.sample_limit,
    )
    model, monitor, mode = make_model(stage, args)
    if source:
        # Retain initialization provenance when resuming or evaluating.
        provenance = {
            key: h[key]
            for key in ("encoder_sources", "encoder_source_sha256", "stage2_checkpoint")
            if key in h
        }
        model.save_hyperparameters(provenance)
    logger = CSVLogger(str(args.output_dir), name="")
    checkpoint = ModelCheckpoint(
        monitor=monitor, mode=mode, save_top_k=1, save_last=True, filename="best"
    )
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=1,
        max_epochs=args.epochs,
        precision=args.precision,
        logger=logger,
        callbacks=[checkpoint, LearningRateMonitor("epoch")],
        log_every_n_steps=1,
        deterministic=True,
    )
    run_dir = Path(logger.log_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_checkpoint:
        best = str(args.eval_checkpoint.resolve())
    else:
        trainer.fit(
            model, datamodule=data, ckpt_path=str(args.resume) if args.resume else None
        )
        best = checkpoint.best_model_path
        if not best:
            raise RuntimeError("No best checkpoint saved; inspect validation metrics")
    print("Best checkpoint:", best)
    if stage == "classification":
        # This is the first point at which any stage can open SYMILE test data.
        trainer.test(model, datamodule=data, ckpt_path=best)
        result = model.test_results
        result["checkpoint"] = best
        result["inputs"] = ["ecg", "labs"]
        result["sample_limit"] = args.sample_limit
        torch.save(result, run_dir / "test_results_student.pt")
        counts = data.datasets["test"].label_counts(args.sample_limit)
        counts["AP"] = result["ap_per_finding"].numpy()
        counts["AUROC"] = result["auroc_per_finding"].numpy()
        counts.to_csv(run_dir / "test_per_finding.csv", index=False)
        pd.DataFrame(
            [
                {
                    "method": "jf_teacher_full_ecg_labs_student",
                    "admissions": len(result["hadm_ids"]),
                    "macro_AP": result["macro_ap"],
                    "macro_AUROC": result["macro_auroc"],
                    "AP_findings": int(result["ap_per_finding"].isfinite().sum()),
                    "AUROC_findings": int(result["auroc_per_finding"].isfinite().sum()),
                    "sample_limit": args.sample_limit,
                    "data_dir": str(args.data_dir.resolve()),
                    "batch_size": args.batch_size,
                    "num_workers": args.num_workers,
                    "precision": args.precision,
                    "targets": list(TARGETS) if stage == "classification" else [],
                    "checkpoint": best,
                }
            ]
        ).to_csv(run_dir / "test_summary.csv", index=False)
        for split, ds in data.datasets.items():
            ds.label_counts(args.sample_limit).assign(split=split).to_csv(
                run_dir / f"label_counts_{split}.csv", index=False
            )
    print("Run directory:", run_dir)
