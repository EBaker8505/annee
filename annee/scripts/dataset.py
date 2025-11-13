import torch
from torch.utils.data import IterableDataset
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torch.nn import functional as f
import math
import numpy as np
import bisect
import json
import math

class EDDataset(IterableDataset):

    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.indices = []

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info == None:
            for data_path in self.data_paths.iterdir():
                file = torch.load(data_path)
                print(data_path.name)
                for t, tensor in enumerate(file):
                    yield tensor
                del file
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            total = 0
            for data_path in self.data_paths.iterdir():
                total+=1
            for p, data_path in enumerate(self.data_paths.iterdir()):
                if p/total >= worker_id/num_workers and (p/total < (worker_id+1)/num_workers):
                    file = torch.load(data_path)
                    for t, tensor in enumerate(file):
                        yield tensor
                    del file

class IndexedDataset(IterableDataset):

    def __init__(self, data_paths, indices_path):
        self.data_paths = data_paths
        self.indices_path = indices_path
    def __len__(self):
        return len(self.data)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info == None:
            for p, data_path in enumerate(sorted(self.data_paths.iterdir())):
                file = torch.load(data_path)
                index_file = torch.load(sorted(self.indices_path.iterdir())[p])
                for j, tensor in enumerate(file):
                    yield [tensor, index_file[j]]
                del file
                del index_file
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            total = 0
            for data_path in self.data_paths.iterdir():
                total+=1
            for p, data_path in enumerate(sorted(self.data_paths.iterdir())):
                if p/total >= worker_id/num_workers and (p/total < (worker_id+1)/num_workers):
                    file = torch.load(data_path)
                    index_file = torch.load(sorted(self.indices_path.iterdir())[p])
                    for j, tensor in enumerate(file):
                        yield [tensor, index_file[j]]
                    del file

