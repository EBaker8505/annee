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
        # lens = []
        # self.envs = []
        # self.data_paths = data_paths
        # for data_path in self.data_paths:
        #     self.envs.append(data_path)
        #     lens.append(len(torch.load(data_path)))
        # self.keylencumulative = np.cumsum(lens).tolist()
        self.data_paths = data_paths

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        # file_index = bisect.bisect(self.keylencumulative, index)
        # if file_index == 0:
        #     element_index = index
        # else:
        #     element_index = index-self.keylencumulative[file_index-1]
        # tensor_list = torch.load(self.data_paths[file_index])
        # ret_tensor = tensor_list[element_index]
        for data_path in self.data_paths.iterdir():
            print("LOADING FILE", flush=True)
            file = torch.load(data_path)
            print("LOADED FILE", flush=True)
            for tensor in file:
                yield tensor


