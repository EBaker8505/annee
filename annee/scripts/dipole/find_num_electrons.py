import torch
from pathlib import Path
import argparse
from scdp.data.dataset import LmdbDataset
import json
import math
from torch.nn import functional as f



parser = argparse.ArgumentParser()

parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/qm9"))
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/datasplits.json"))
parser.add_argument("--out_path",
                    type=Path,
                    help="Location of where to store large data files.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64"))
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
num_els = []

if __name__ == "__main__":
    for lmdb_dir in sorted(data_path.iterdir()):
        if (lmdb_dir.name).split(".")[-1] == "lmdb":
            print(index, flush=True)
            dataset = LmdbDataset(lmdb_dir)   
            for data in dataset:
                num_els.append(torch.sum(data.chg_labels)*(torch.linalg.det(data.cell[0])/data.grid_size[0].prod()))

    torch.save(num_els,"Number_Electrons.pt")