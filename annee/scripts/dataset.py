import torch
from torch.utils.data import Dataset
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torch.nn import functional as f
import math
import numpy as np
import bisect
import json

class EDDataset(Dataset):

    def __init__(self, data_paths, mat_dim):
        lens = []
        self.envs = []
        self.data_paths = data_paths
        self.mat_dim = mat_dim
        for data_path in self.data_paths:
            self.envs.append(data_path)
            lens.append(len(torch.load(data_path)))
        self.keylencumulative = np.cumsum(lens).tolist()

    def __len__(self):
        return self.keylencumulative[-1]

    def __getitem__(self, index):
        file_index = bisect.bisect(self.keylencumulative, index)
        if file_index == 0:
            element_index = index
        else:
            element_index = index-self.keylencumulative[file_index-1]
        tensor_list = torch.load(self.data_paths[file_index])
        tensor = tensor_list[element_index]
        error = False
        pad_dims = [0,0,0,0,0,0]
        dims = tensor.size()
        for i, dim in enumerate(dims):
            if dim >= self.mat_dim:
                print("Matrix too large, interpolating...")
                error = True
            else:
                pad_dims[2*i] = math.ceil((self.mat_dim-dim)/2)
                pad_dims[2*i+1] = math.floor((self.mat_dim-dim)/2)
                pad_dims.reverse()
        if not error:
            ret_tensor = f.pad(tensor, tuple(pad_dims))
        else:
            tensor.unsqueeze_(0)
            tensor.unsqueeze_(0)
            ret_tensor = f.interpolate(tensor, (self.mat_dim,self.mat_dim,self.mat_dim))[0][0]
        return ret_tensor

