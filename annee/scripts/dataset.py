import torch
from torch.utils.data import IterableDataset
import random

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


class IndexedDataset(torch.utils.data.IterableDataset):
    def __init__(self, data_paths, indices_path):
        self.data_paths = data_paths
        self.indices_path = indices_path

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            paths = sorted(self.data_paths.iterdir())
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            paths = sorted(self.data_paths.iterdir())
            total = len(paths)
            paths = [
                p for i, p in enumerate(paths)
                if i / total >= worker_id / num_workers
                and i / total < (worker_id + 1) / num_workers
            ]

        for p, data_path in enumerate(paths):
            file = torch.load(data_path)
            index_file = torch.load(sorted(self.indices_path.iterdir())[p])
            for j, tensor in enumerate(file):
                yield tensor, index_file[j]
            del file
            del index_file

class ShuffleBufferDataset(IterableDataset):
    def __init__(self, dataset, buffer_size=16384, seed=0):
        self.dataset = dataset        
        self.buffer_size = buffer_size
        self.seed = seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        # Ensure different RNG per worker
        if worker_info is None:
            seed = self.seed
        else:
            seed = self.seed + worker_info.id

        rng = random.Random(seed)
        buffer = []

        for sample in self.dataset:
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

