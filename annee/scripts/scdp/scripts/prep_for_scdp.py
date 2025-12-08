import os
import lmdb
import pickle
import torch
from tqdm import tqdm

def write_to_lmdb(dataset, lmdb_path, map_size=int(1e9)):
    env = lmdb.open(lmdb_path, map_size=map_size)
    with env.begin(write=True) as txn:
        for idx, data in enumerate(tqdm(dataset)):
            key = f"{idx:06d}".encode("ascii")
            txn.put(key, pickle.dumps(data))
        # store metadata (num samples)
        txn.put(b'__len__', pickle.dumps(len(dataset)))
    env.close()
    print(f"[✓] Wrote {len(dataset)} entries to {lmdb_path}")

def example_sample():
    # Replace these with your actual arrays
    atomic_numbers = torch.tensor([6, 8, 1, 1], dtype=torch.long)       # e.g. CH2O
    positions = torch.tensor([
        [0.0, 0.0, 0.0],
        [1.2, 0.0, 0.0],
        [-0.6, 0.9, 0.0],
        [-0.6, -0.9, 0.0]
    ])  # shape [4, 3]
    grid = torch.randn(1, 32, 32, 32)  # e.g., charge density (1 channel)

    return {
        "z": atomic_numbers,
        "pos": positions,
        "grid": grid,
        "name": "CH2O"  # optional
    }

if __name__ == "__main__":
    # Build your dataset as a list of dicts
    dataset = [example_sample() for _ in range(100)]  # Or your actual data
    write_to_lmdb(dataset, "scdp_formatted_data.lmdb")