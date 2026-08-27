import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import zarr
from tqdm import tqdm

import argparse

def shape_to_key(shape):
    return "x".join(map(str, shape))


def round_up_to_multiple(value, multiple):
    return int(math.ceil(value / multiple) * multiple)


def pad_tensor_to_multiple(
    tensor,
    multiple=12,
    pad_value=0.0,
):
    """
    Pad a 3D tensor so each dimension is a multiple of `multiple`.
    """

    padded_shape = [
        round_up_to_multiple(dim, multiple)
        for dim in tensor.shape
    ]

    pad_width = []

    for original, padded in zip(tensor.shape, padded_shape):

        total_pad = padded - original

        pad_before = total_pad // 2
        pad_after = total_pad - pad_before

        pad_width.append((pad_before, pad_after))

    return np.pad(
        tensor,
        pad_width=pad_width,
        mode="constant",
        constant_values=pad_value,
    )


def write_split_to_zarr(
    samples,
    output_path,
    chunk_size=128,
):
    """
    samples: list[(tensor, idx)]
    """

    buckets = defaultdict(list)

    for tensor, idx in samples:
        buckets[shape_to_key(tensor.shape)].append((tensor, idx))

    print(f"Writing {len(samples)} samples to {output_path}")
    print(f"Total buckets: {len(buckets)}")

    root = zarr.open(output_path, mode="w")
    data_group = root.create_group("data")

    global_map_bucket = []
    global_map_index = []
    global_indices = []

    for bucket_id, (key, bucket_samples) in enumerate(buckets.items()):

        print(
            f"Bucket {bucket_id}: "
            f"{key} "
            f"({len(bucket_samples)} samples)"
        )

        tensors, indices = zip(*bucket_samples)

        tensors = np.stack(tensors)
        indices = np.asarray(indices, dtype=np.int32)

        shape = tensors.shape

        zarr_array = data_group.create_dataset(
            key,
            shape=shape,
            chunks=(min(chunk_size, shape[0]), *shape[1:]),
            dtype=tensors.dtype,
        )

        zarr_array[:] = tensors

        for local_idx in range(len(tensors)):
            global_map_bucket.append(bucket_id)
            global_map_index.append(local_idx)
            global_indices.append(indices[local_idx])

    root.create_array(
        "global_bucket",
        data=np.asarray(global_map_bucket, dtype=np.int32),
        chunks=True,
    )

    root.create_array(
        "global_index",
        data=np.asarray(global_map_index, dtype=np.int32),
        chunks=True,
    )

    root.create_array(
        "indices",
        data=np.asarray(global_indices, dtype=np.int32),
        chunks=True,
    )

    root.attrs["bucket_keys"] = list(buckets.keys())

    print(f"Finished writing {output_path}")
    print(f"Total samples: {len(global_indices)}")


def build_zarr_datasets_from_smiles_npy(
    density_dir,
    splits_json,
    train_output_path,
    val_output_path,
    chunk_size=128,
    pad_multiple=12,
):
    """
    Parameters
    ----------
    density_dir
        Directory containing files:

            CCO.npy
            CCN.npy
            c1ccccc1.npy
            ...

    smiles_to_index_json
        JSON mapping smiles -> dataset index

        {
            "CCO": 0,
            "CCN": 1,
            ...
        }

    splits_json
        Same split file as before:

        {
            "train": [...],
            "validation": [...]
        }
    """

    density_dir = Path(density_dir)

    with open(splits_json, "r") as f:
        splits = json.load(f)


    train_indices = set(splits["train"])
    val_indices = set(splits["validation"])

    print(f"Train indices: {len(train_indices)}")
    print(f"Validation indices: {len(val_indices)}")

    train_samples = []
    val_samples = []

    npy_files = sorted(density_dir.glob("*.npy"))

    print(f"Found {len(npy_files)} density files")

    for i, npy_file in tqdm(enumerate(npy_files)):

        try:
            idx = int(npy_file.stem)
        except:
            idx = i
        
        tensor = np.load(npy_file)

        tensor = np.asarray(tensor, dtype=np.float32)

        tensor = pad_tensor_to_multiple(
            tensor,
            multiple=pad_multiple,
            pad_value=0.0,
        )

        if idx in train_indices:
            train_samples.append((tensor, idx))

        elif idx in val_indices:
            val_samples.append((tensor, idx))

    print(f"Collected {len(train_samples)} train samples")
    print(f"Collected {len(val_samples)} validation samples")

    write_split_to_zarr(
        train_samples,
        train_output_path,
        chunk_size=chunk_size,
    )

    write_split_to_zarr(
        val_samples,
        val_output_path,
        chunk_size=chunk_size,
    )

parser = argparse.ArgumentParser()
parser.add_argument("--out_path",
                    type=str)
parser.add_argument("--densities_path",
                    type=str)
parser.add_argument("--splits_path",
                    type=str)
args: argparse.Namespace = parser.parse_args()

out_path = args.out_path
densities_path = args.densities_path
splits_path = args.splits_path

train_output_path = out_path + "/train_data"
val_output_path = out_path + "/val_data"

# Example usage
build_zarr_datasets_from_smiles_npy(
    density_dir=densities_path,
    splits_json=splits_path,
    train_output_path=train_output_path,
    val_output_path=val_output_path,
    chunk_size=128,
    pad_multiple=12,
)