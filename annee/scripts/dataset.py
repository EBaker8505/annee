import torch
from torch.utils.data import IterableDataset, Dataset
import random
import itertools
import zarr
import numpy as np

class EDDataset(IterableDataset):

    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.indices = []

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            seed = self.seed
        else:
            seed = (self.seed or 0) + worker_info.id

        rng = random.Random(seed)
        buffer = []

        for sample in self.dataset:
            buffer.append(sample)

            if len(buffer) >= self.buffer_size:
                idx = rng.randrange(len(buffer))
                yield buffer.pop(idx)

        while buffer:
            idx = rng.randrange(len(buffer))
            yield buffer.pop(idx)

class IndexedDataset(IterableDataset):
    def __init__(self, data_paths, indices_path,pre_load : bool = False):
        self.data_paths = data_paths
        self.indices_path = indices_path
        self.pre_load = pre_load
        if pre_load:
            tensors = []
            indices = []
            paths = sorted(self.data_paths.iterdir())
            indices_paths = sorted(self.indices_path.iterdir())

            for data_path, index_path in zip(paths, indices_paths):
                file = torch.load(data_path)
                index_file = torch.load(index_path)

                for tensor, idx in zip(file, index_file):
                    tensors.append(tensor.to(torch.bfloat16))
                    indices.append(idx)
            self.tensors = tensors
            self.indices = indices
            print("LOADED"+str(len(indices)),flush=True)

    def __iter__(self):
        # NO worker sharding here
        if not self.pre_load:
            paths = sorted(self.data_paths.iterdir())
            indices_paths = sorted(self.indices_path.iterdir())

            for data_path, index_path in zip(paths, indices_paths):
                file = torch.load(data_path)
                index_file = torch.load(index_path)

                for tensor, idx in zip(file, index_file):
                    yield tensor, idx

                del file
                del index_file
        else:
            for tensor, idx in zip(self.tensors, self.indices):
                yield tensor, idx

class ShuffleBufferDataset(IterableDataset):
    def __init__(self, dataset, buffer_size=16384, seed=0):
        self.dataset = dataset
        self.buffer_size = buffer_size
        self.seed = seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        # -----------------------------
        # 1. Worker-aware sharding
        # -----------------------------
        if worker_info is None:
            dataset_iter = iter(self.dataset)
            seed = self.seed
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

            # Each worker takes every Nth element
            dataset_iter = itertools.islice(
                iter(self.dataset),
                worker_id,
                None,
                num_workers
            )

            seed = self.seed + worker_id

        rng = random.Random(seed)

        # -----------------------------
        # 2. Shuffle buffer
        # -----------------------------
        buffer = []

        for sample in dataset_iter:
            buffer.append(sample)

            if len(buffer) >= self.buffer_size:
                idx = rng.randrange(len(buffer))
                yield buffer.pop(idx)

        # Drain remainder
        while buffer:
            idx = rng.randrange(len(buffer))
            yield buffer.pop(idx)

    def set_seed(self, seed):
        self.seed = seed

class NonIterableDataset(Dataset):
    def __init__(self, data_paths, indices_path):
        self.data_paths = data_paths
        self.indices_path = indices_path
        tensors = []
        indices = []
        paths = sorted(self.data_paths.iterdir())
        indices_paths = sorted(self.indices_path.iterdir())

        for data_path, index_path in zip(paths, indices_paths):
            file = torch.load(data_path)
            index_file = torch.load(index_path)

            for tensor, idx in zip(file, index_file):
                tensors.append(tensor.to(torch.bfloat16))
                indices.append(idx)
        self.tensors = tensors
        self.indices = indices
        print("LOADED"+str(len(indices)),flush=True)

    def __getitem__(self, idx):
        return self.tensors[idx], self.indices[idx]

    def __len__(self):
        return len(self.indices)

import numpy as np
import torch
from torch.utils.data import Dataset
import zarr


class ZarrBucketDataset(Dataset):
    def __init__(
        self,
        zarr_path,
        allowed_indices=None,
        preferred_weight=5.0,
        chunk_size=128,
        shuffle=True,
        seed=42,
    ):
        self.root = zarr.open(zarr_path, mode="r")

        self.data_group = self.root["data"]
        self.global_bucket = self.root["global_bucket"][:]
        self.global_index = self.root["global_index"][:]
        self.indices = self.root["indices"][:]

        self.bucket_keys = list(self.root.attrs["bucket_keys"])

        self.weighted_sampling = allowed_indices is not None

        self.buckets = {
            i: self.data_group[key]
            for i, key in enumerate(self.bucket_keys)
        }

        # ------------------------------------------------
        # WEIGHTED SAMPLING SETUP
        # ------------------------------------------------

        self.N = len(self.indices)

        # Default weight = 1 for every molecule
        self.sample_weights = np.ones(self.N, dtype=np.float32)

        # Increase probability for preferred molecules
        if allowed_indices is not None:
            allowed_indices = set(allowed_indices)

            preferred_mask = np.array([
                idx in allowed_indices
                for idx in self.indices
            ])

            self.sample_weights[preferred_mask] = preferred_weight

        # Normalize into probabilities
        self.sample_probs = (
            self.sample_weights / self.sample_weights.sum()
        )

        self.chunk_size = chunk_size
        self.shuffle = shuffle
        self.seed = seed

        self.order = np.arange(self.N)

        self._reshuffle(epoch=0)

    def _reshuffle(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)

        if not self.shuffle:
            self.order = np.arange(self.N)
            return

        # --------------------------------------------
        # WEIGHTED SAMPLING
        # --------------------------------------------

        # Sample WITH replacement according to weights
        if self.weighted_sampling:
            order = rng.choice(
                self.N,
                size=self.N,
                replace=True,
                p=self.sample_probs,
            )
        else:
            order = rng.permutation(self.N)

        # --------------------------------------------
        # BUCKET-AWARE LOCAL SORTING
        # --------------------------------------------

        chunked = []

        for i in range(0, self.N, self.chunk_size):
            chunk = order[i:i + self.chunk_size]

            chunk = sorted(
                chunk,
                key=lambda x: self.global_bucket[x]
            )

            chunked.extend(chunk)

        self.order = np.array(chunked)

    def set_epoch(self, epoch):
        self._reshuffle(epoch)

    def __len__(self):
        return self.N

    def __getitem__(self, idx):

        real_idx = self.order[idx]

        bucket_id = self.global_bucket[real_idx]
        local_idx = self.global_index[real_idx]

        array = self.buckets[bucket_id][local_idx]
        index = self.indices[real_idx]

        tensor = torch.from_numpy(array)

        return tensor, torch.tensor(index)