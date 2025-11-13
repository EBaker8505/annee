import torch
from pathlib import Path
import argparse
from lmdbdataset import LmdbDataset
import json
import math
from torch.nn import functional as f

parser = argparse.ArgumentParser()

parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9"))
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/datasplits.json"))
parser.add_argument("--out_path",
                    type=Path,
                    help="Location of where to store large data files.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_raw"))
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
splits_path = args.splits_path
out_path = args.out_path
train_no = 0
test_no = 0
validation_no = 0

index = 0
json_file = open(splits_path, "r")
splits_file = json.load(json_file)
train_splits = splits_file['train']
test_splits = splits_file['test']
validation_splits = splits_file['validation']
test_list = []
train_list = []
validation_list = []
test_indices = []
train_indices = []
validation_indices = []

size_list = []
def make3DTensor(chg_data,grid_size):
    tensor = chg_data.view(grid_size[0],grid_size[1],grid_size[2])
    pad_dims = [0,0,0,0,0,0]
    dims = torch.tensor(tensor.size())
    max_dim = torch.max(dims).item()
    tensor = torch.abs(tensor)
    value = torch.min(tensor)/2
    for i, dim in enumerate(dims):
        if dim < max_dim:
            pad_dims[2*i] = math.ceil((max_dim-dim)/2)
            pad_dims[2*i+1] = math.floor((max_dim-dim)/2)
            pad_dims.reverse()
    ret_tensor = f.pad(tensor, tuple(pad_dims), mode='constant', value=value.item())
    tensor.unsqueeze_(0)
    tensor.unsqueeze_(0)
    ret_tensor = f.interpolate(tensor, (64,64,64), mode="trilinear")[0][0]
    return ret_tensor

def make3DTensor_size_consistent(chg_data,grid_size):
    tensor = chg_data.view(grid_size[0],grid_size[1],grid_size[2])
    print(tensor.shape)
    return tensor

def CalculateOnLmdb(lmdb_dir,index):
    return index

if __name__ == "__main__":
    for lmdb_dir in sorted(data_path.iterdir()):
        if (lmdb_dir.name).split(".")[-1] == "lmdb":
            print(index, flush=True)
            dataset = LmdbDataset(lmdb_dir)   
            for data in dataset:
                size_list.append(data.grid_size[0])
                write_mat = make3DTensor_size_consistent(data.chg_labels, data.grid_size[0])
                if index in test_splits:
                    test_list.append(write_mat)
                    test_indices.append(index)
                    if len(test_list) > 6000:
                        add_string = "testmats"+str(test_no)+".pt"
                        torch.save(test_list,out_path / add_string)
                        add_string = "testmatsinds"+str(test_no)+".pt"
                        torch.save(test_indices,out_path / add_string)
                        test_list = []
                        test_indices = []
                        test_no += 1
                if index in train_splits:
                    train_list.append(write_mat)
                    train_indices.append(index)
                    if len(train_list) > 6000:
                        add_string = "trainmats"+str(train_no)+".pt"
                        torch.save(train_list,out_path / add_string)
                        add_string = "trainmatsinds"+str(train_no)+".pt"
                        torch.save(train_indices,out_path / add_string)
                        train_list = []
                        train_indices = []
                        train_no += 1
                if index in validation_splits:
                    validation_list.append(write_mat)
                    validation_indices.append(index)
                    if len(validation_list) > 6000:
                        add_string = "validationmats"+str(validation_no)+".pt"
                        torch.save(validation_list,out_path / add_string)
                        add_string = "validationmatinds"+str(validation_no)+".pt"
                        torch.save(validation_indices,out_path / add_string)
                        validation_list = []
                        validation_indices = []
                        validation_no += 1
                index += 1
    # torch.save(size_list, out_path)
    torch.save(test_list,out_path / "testmatsfinal.pt")
    torch.save(test_indices,out_path / "testindsfinal.pt")
    torch.save(train_list,out_path / "trainmatsfinal.pt")
    torch.save(train_indices,out_path / "trainmatindsfinal.pt")
    torch.save(validation_list,out_path / "validationmatsfinal.pt")
    torch.save(validation_indices,out_path / "validationmatindsfinal.pt")
