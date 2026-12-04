import random

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import zarr
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def load_prediction_values(csv_path, downstream_heads):
    """Min–max scale selected targets over the CSV, in CSV column order."""
    frame = pd.read_csv(csv_path)
    columns = sorted(set(downstream_heads))
    if not columns or len(columns) != len(downstream_heads) or not (
        0 <= columns[0] <= columns[-1] < frame.shape[1]
    ):
        raise ValueError("downstream_heads must contain unique, valid CSV column positions")
    values = frame.iloc[:, columns].to_numpy(dtype=np.float64)
    shifted = values - values.min(axis=0)
    spans = shifted.max(axis=0)
    if not np.isfinite(values).all() or (spans == 0).any():
        raise ValueError("Selected target columns must be finite and have nonzero ranges")
    return torch.from_numpy((shifted / spans).astype(np.float32))


class ZarrBucketDataset(Dataset):
    """Read density grids and their molecule indices from one Zarr split."""

    def __init__(self, zarr_path, chunk_size=128, shuffle=True, seed=42):
        root = zarr.open(zarr_path, mode="r")
        self.global_bucket = root["global_bucket"][:]
        self.global_index = root["global_index"][:]
        self.indices = root["indices"][:]
        data_group = root["data"]
        self.buckets = [data_group[key] for key in root.attrs["bucket_keys"]]
        self.chunk_size = chunk_size
        self.shuffle = shuffle
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        if not self.shuffle:
            self.order = np.arange(len(self))
            return

        order = np.random.default_rng(self.seed + epoch).permutation(len(self))
        for start in range(0, len(self), self.chunk_size):
            chunk = order[start:start + self.chunk_size]
            chunk[:] = chunk[np.argsort(self.global_bucket[chunk], kind="stable")]
        self.order = order

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        row = self.order[idx]
        array = self.buckets[self.global_bucket[row]][self.global_index[row]]
        return torch.from_numpy(array), torch.tensor(self.indices[row])


class ANNEEDataModule(pl.LightningDataModule):
    def __init__(self, train_path, val_path, batch_size, kernel_size, predict_path=None):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.predict_path = predict_path
        self.batch_size = batch_size
        self.kernel_size = kernel_size

    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = ZarrBucketDataset(self.train_path)
        if stage in (None, "fit", "validate"):
            self.val_dataset = ZarrBucketDataset(self.val_path)
        if stage == "predict" or (stage is None and self.predict_path is not None):
            self.predict_dataset = ZarrBucketDataset(self.predict_path or self.val_path)
        elif stage is None:
            self.predict_dataset = self.val_dataset

    def _dataloader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=12,
            pin_memory=True,
            prefetch_factor=8,
            collate_fn=self.pad_collate_fn_3d,
        )

    def train_dataloader(self):
        return self._dataloader(self.train_dataset)

    def val_dataloader(self):
        return self._dataloader(self.val_dataset)

    def predict_dataloader(self):
        if not hasattr(self, "predict_dataset"):
            self.setup("predict")
        return self._dataloader(self.predict_dataset)

    def pad_collate_fn_3d(self, batch):
        """Apply a shared random offset, then centre-pad to a patch-aligned cube."""
        densities, indices = zip(*batch)
        offsets = tuple(round(random.random() * (self.kernel_size - 1)) for _ in range(3))
        padding = tuple(value for offset in offsets for value in (offset, 0))
        shifted = [F.pad(density, padding) for density in densities]
        max_size = max(max(density.shape) for density in shifted)
        size = max_size + (-max_size % self.kernel_size)
        result = densities[0].new_zeros((len(batch), 1, size, size, size))

        for row, density in enumerate(shifted):
            region = tuple(
                slice((size - length) // 2, (size - length) // 2 + length)
                for length in density.shape
            )
            result[row, 0][region] = density

        return result, [index.item() for index in indices]
