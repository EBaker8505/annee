import torch
from torch.utils.data import IterableDataset
import random
import itertools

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
    def __init__(self, data_paths, indices_path):
        self.data_paths = data_paths
        self.indices_path = indices_path

    def __iter__(self):
        # NO worker sharding here
        paths = sorted(self.data_paths.iterdir())
        indices_paths = sorted(self.indices_path.iterdir())

        for data_path, index_path in zip(paths, indices_paths):
            file = torch.load(data_path)
            index_file = torch.load(index_path)

            for tensor, idx in zip(file, index_file):
                yield tensor, idx

            del file
            del index_file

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

