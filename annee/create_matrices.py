from pathlib import Path
import bisect
import pickle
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
import multiprocessing
import math

parser = argparse.ArgumentParser()
parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",)
parser.add_argument("--out_path",
                    type=Path,
                    help="Where to write sizes to.",)
parser.add_argument("--skip_amount",
                    type=int,
                    help="The number of molecules to skip from each file, 1 means reading every molecule, 2 would mean every other molecule...",)
parser.add_argument("--core_number",
                    type=int,
                    help="The number of cores to run the process on",)
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
out_path = args.out_path
#mat_dim = torch.full((1,3),args.mat_dim)[0]
skip_amount = args.skip_amount
core_number = args.core_number

##FUNCTION TO CONVERT PROBES TO 3D MATRIX##

def make3D(chg_data,grid_size):
    return chg_data.view(grid_size[0],grid_size[1],grid_size[2])

##LOOPS THROUGH DATASETS IN LMDB AND APPLIES ABOVE FUNCTION##

def CalculateOnLmdb(file_path, out_path):
    dataset = LmdbDataset(file_path)
    save_list = []
    out_string = file_path.name.split(".")[1]+"matrices.pt"
    write_file = out_path / out_string
    for i, batch in enumerate(dataset):
        if i%skip_amount == 0:
            print(str(i/1)+"/"+str(len(dataset)/1))
            write_mat = make3D(batch.chg_labels, batch.grid_size[0])
            save_list.append(write_mat)
    torch.save(save_list,write_file)


##LOOPS THROUGH LMDB DIRECTORIES AND APPLIES ALL ABOVE FUNCTIONS##

def LoopThroughDir(data_list, out_path):
    for lmdb_dir in data_list:
        if (lmdb_dir.name).split(".")[-1] == "lmdb":
            CalculateOnLmdb(lmdb_dir, out_path)
    now = datetime.datetime.now()
    print(now.time())
    print("Finished sampling for: ", data_list)

def SplitDataSet(data_path):
    file_list =[]
    for p in data_path.iterdir():
        if (p.name).split(".")[-1] == "lmdb":
            file_list.append(p)

    step = math.floor(len(file_list)/core_number)
    if step == 0:
        step = 1
    split_file_list = []
    for i in range(core_number):
        split_file_list.append([])
    index = 0
    for i, file in enumerate(file_list):
        if index == core_number:
            index = 0
        split_file_list[index].append(file)
        index+=1
    return split_file_list



processes = []
now = datetime.datetime.now()
print(now.time())
file_list = SplitDataSet(data_path)
print(file_list)
for file_snap in file_list:
    print("Began sampling for: ", file_snap)
    p = multiprocessing.Process(target=LoopThroughDir,args=(file_snap, out_path))
    processes.append(p)
    p.start()
for p in processes:
    p.join()
    now = datetime.datetime.now()
    print(now.time())
    print("FINISHED")

