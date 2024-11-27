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

class DipoleDataset(IterableDataset):

    def __init__(self, data_paths, indices_path):
        self.data_paths = data_paths
        self.indices_path = indices_path

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for i, data_path in enumerate(sorted(self.data_paths.iterdir())):
            file = torch.load(data_path)
            index_file = torch.load(sorted(self.indices_path.iterdir())[i])
            for j, tensor in enumerate(file):
                yield [tensor, index_file[j]]
            del file
            del index_file


