"""Extract frozen Stage 1 ECG/lab targets for train and validation only."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from Models.ecg_founder import ECGFounderEncoder, DEFAULT_ECG
from Models.labs_dae import LabsDenoisingAE
from Data.ecg_preprocessing import preprocess_ecg

PROJECT = Path(__file__).resolve().parents[1]
RESEARCH = PROJECT.parent


def checkpoint_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PhysiologyDataset(Dataset):
    def __init__(self, root, split):
        if split not in ("train", "val"):
            raise ValueError("Feature extraction is restricted to train and validation")
        folder = Path(root) / "data_npy" / split
        self.ecg = np.load(folder / f"ecg_{split}.npy", mmap_mode="r")
        self.labs = np.load(folder / f"labs_percentiles_{split}.npy", mmap_mode="r")
        self.mask = np.load(folder / f"labs_missingness_{split}.npy", mmap_mode="r")
        self.ids = np.load(folder / f"hadm_id_{split}.npy", mmap_mode="r").reshape(-1)
        if not (len(self.ecg) == len(self.labs) == len(self.mask) == len(self.ids)):
            raise ValueError("Input array lengths differ")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        x = torch.tensor(self.labs[index], dtype=torch.float32)
        m = torch.tensor(self.mask[index], dtype=torch.float32)
        return torch.from_numpy(preprocess_ecg(self.ecg[index])), torch.cat([
            torch.where(m.bool(), x, 0.0), m])


def main(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ecg = ECGFounderEncoder()
    ecg.initialize(args.ecg_checkpoint)
    labs = LabsDenoisingAE(50).encoder
    saved = torch.load(args.labs_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if saved["hyper_parameters"].get("stage") != "labs":
        raise ValueError("Expected the Pipeline1 Stage 1 labs checkpoint")
    labs.load_state_dict({k.removeprefix("model.encoder."): v
                          for k, v in saved["state_dict"].items()
                          if k.startswith("model.encoder.")}, strict=True)
    ecg.to(device).eval().requires_grad_(False)
    labs.to(device).eval().requires_grad_(False)
    provenance = {"ecg_checkpoint": str(args.ecg_checkpoint.resolve()),
                  "labs_checkpoint": str(args.labs_checkpoint.resolve()),
                  "ecg_sha256": checkpoint_digest(args.ecg_checkpoint),
                  "labs_sha256": checkpoint_digest(args.labs_checkpoint),
                  "data_dir": str(args.data_dir.resolve()),
                  "preprocessing_sha256": checkpoint_digest(PROJECT / "Data/ecg_preprocessing.py")}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        destination = args.output_dir / split
        if destination.exists():
            raise FileExistsError(f"Feature cache already exists: {destination}. Use a new output directory.")
        dataset = PhysiologyDataset(args.data_dir, split)
        temporary = Path(tempfile.mkdtemp(prefix=f".{split}-", dir=args.output_dir))
        try:
            ecg_array = np.lib.format.open_memmap(temporary / "ecg_features.npy", mode="w+",
                                                 dtype=np.float32, shape=(len(dataset), 1024))
            labs_array = np.lib.format.open_memmap(temporary / "labs_features.npy", mode="w+",
                                                  dtype=np.float32, shape=(len(dataset), 256))
            offset = 0
            with torch.inference_mode():
                for signals, labs_input in DataLoader(dataset, batch_size=args.batch_size,
                                                      num_workers=args.num_workers):
                    end = offset + len(signals)
                    ecg_array[offset:end] = ecg(signals.to(device)).cpu().numpy()
                    labs_array[offset:end] = labs(labs_input.to(device)).cpu().numpy()
                    offset = end
                    print(f"{split}: {offset}/{len(dataset)}", end="\r", flush=True)
            ecg_array.flush()
            labs_array.flush()
            del ecg_array, labs_array
            np.save(temporary / "hadm_ids.npy", dataset.ids)
            (temporary / "manifest.json").write_text(json.dumps(
                {**provenance, "split": split, "admissions": len(dataset)}, indent=2))
            os.rename(temporary, destination)
            print(f"\nSaved {destination}")
        except BaseException:
            shutil.rmtree(temporary)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=RESEARCH / "symile-mimic/symile-mimic-aws")
    parser.add_argument("--ecg_checkpoint", type=Path, default=DEFAULT_ECG)
    parser.add_argument("--labs_checkpoint", type=Path, default=RESEARCH / "pipeline1/runs/labs/version_0/checkpoints/best.ckpt")
    parser.add_argument("--output_dir", type=Path, default=PROJECT / "features")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args())
