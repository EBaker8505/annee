from pathlib import Path
import bisect
import pickle
import numpy as np
import lmdb
import torch
from torch.utils.data import Dataset
from torch.utils.data import Subset
from scdp.common.pyg import DataLoader
from scdp.common.typing import assert_is_instance as aii
from scdp.data.datamodule import worker_init_fn
from scdp.data.dataset import LmdbDataset
import argparse
import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",)
parser.add_argument("--out_path",
                    type=Path,
                    help="Where to write sizes to.",)
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
out_path = args.out_path


##LOOPS THROUGH DATASETS IN LMDB AND APPLIES ABOVE FUNCTION##

def CalculateOnLmdb(file_path, freqs):
    dataset = LmdbDataset(file_path)
    for i, batch in enumerate(dataset):
        if i%1== 0:
            #print(str(i/1)+"/"+str(len(dataset)/1))
            #for dim in matrix_dimensions_scaled:
                #write_file.write(str(dim.item())+",")
            for j, index in enumerate(batch.grid_size):
                freqs[j][index]+=1
    return freqs


##LOOPS THROUGH LMDB DIRECTORIES AND APPLIES ALL ABOVE FUNCTIONS##

def LoopThroughDir(data_path, out_path):
    freqx = np.zeros(1000)
    freqy = np.zeros(1000)
    freqz = np.zeros(1000)
    freqs = np.array([freqx,freqy,freqz])
    write_file = open(out_path, "wb")
    now = datetime.datetime.now()
    print(now.time())
    print("Began sampling...")
    for lmdb_dir in data_path.iterdir():
        if (lmdb_dir.name).split(".")[-1] == "lmdb":
            print("LMDB Found: ", lmdb_dir)
            freqs = CalculateOnLmdb(lmdb_dir, freqs)
    np.save(write_file,freqs)
    write_file.close()
    now = datetime.datetime.now()
    print(now.time())
    print("FINISHED")
    return freqs
freqs = LoopThroughDir(data_path, out_path)
