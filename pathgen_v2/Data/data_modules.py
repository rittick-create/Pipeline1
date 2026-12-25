from torch.utils.data import DataLoader
from .datasets import SymileDataset


def training_loaders(
    root, cache_dir, batch_size=4, workers=0, labels=False, use_cxr=True
):
    datasets = [
        SymileDataset(
            root, split, cache_dir / f"{split}.pt" if use_cxr else None, labels=labels
        )
        for split in ("train", "val")
    ]
    if not set(datasets[0].metadata.subject_id).isdisjoint(
        set(datasets[1].metadata.subject_id)
    ):
        raise ValueError("Training and validation patients overlap.")
    return [
        DataLoader(
            data,
            batch_size=batch_size,
            shuffle=i == 0,
            num_workers=workers,
            pin_memory=True,
        )
        for i, data in enumerate(datasets)
    ]
