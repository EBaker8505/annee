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

class EDDataset(IterableDataset):

    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.indices = []

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for data_path in self.data_paths.iterdir():
            file = torch.load(data_path)
            print(data_path.name, flush=True)
            for tensor in file:
                yield tensor
            del file


