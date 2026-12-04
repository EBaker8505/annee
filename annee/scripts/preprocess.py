"""Convert DTU QM9-VASP tar archives to ANNEE's bucketed Zarr datasets."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
import warnings

import lz4.frame
import numpy as np
import zarr


SPLIT_NAMES = ("train", "val", "test")
CHGCAR_NAME = re.compile(r"([0-9]+)\.CHGCAR(\.lz4)?", re.IGNORECASE)
MAX_INDEX = np.iinfo(np.int32).max


def load_splits(path):
    with path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("splits.json must contain an object with train, validation and test lists")
    if "val" in raw and "validation" in raw:
        raise ValueError("Use either 'val' or 'validation' in splits.json")

    split_by_index = {}
    for split in SPLIT_NAMES:
        key = "validation" if split == "val" and "validation" in raw else split
        indices = raw.get(key)
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"Split '{key}' must be a nonempty list of zero-based molecule indices")
        for index in indices:
            if type(index) is not int or not 0 <= index <= MAX_INDEX:
                raise ValueError(f"Invalid molecule index in split '{key}': {index!r}")
            if index in split_by_index:
                raise ValueError(f"Repeated molecule index {index} in split '{key}'")
            split_by_index[index] = split
    return split_by_index


def read_chgcar(payload):
    """Read the first CHGCAR grid as electrons per cubic angstrom in x, y, z order."""
    with BytesIO(payload) as stream:
        stream.readline()  # POSCAR comment
        scale = np.array(stream.readline().split(), dtype=np.float64)
        cell = np.array([stream.readline().split() for _ in range(3)], dtype=np.float64)
        if cell.shape != (3, 3) or scale.size not in (1, 3):
            raise ValueError("Invalid CHGCAR lattice header")
        determinant = abs(float(np.sum(cell[0] * np.cross(cell[1], cell[2]))))
        if not np.isfinite(determinant) or determinant == 0:
            raise ValueError("Invalid CHGCAR cell volume")
        if scale.size == 1 and scale[0] < 0:
            volume = -float(scale[0])  # Negative scalar specifies the target cell volume.
        else:
            if (scale <= 0).any():
                raise ValueError("CHGCAR lattice scale must be nonzero")
            volume = determinant * float(np.prod(np.broadcast_to(scale, (3,))))
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("Invalid CHGCAR cell volume")

        species_or_counts = stream.readline().split()
        counts = species_or_counts
        if not all(token.isdigit() for token in species_or_counts):
            counts = stream.readline().split()
        counts = list(map(int, counts))
        atoms = sum(counts)
        if atoms <= 0 or any(count < 0 for count in counts):
            raise ValueError("Invalid CHGCAR atom counts")

        coordinate_mode = stream.readline().strip().lower()
        if coordinate_mode.startswith(b"s"):
            coordinate_mode = stream.readline().strip().lower()
        if coordinate_mode[:1] not in (b"d", b"c", b"k"):
            raise ValueError("Missing CHGCAR coordinate mode")
        for _ in range(atoms):
            if len(stream.readline().split()) < 3:
                raise ValueError("Incomplete CHGCAR atom positions")

        grid_line = stream.readline()
        while grid_line and not grid_line.strip():
            grid_line = stream.readline()
        shape = tuple(map(int, grid_line.split()))
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError(f"Invalid CHGCAR grid dimensions: {shape}")
        start = stream.tell()

    end = payload.find(b"augmentation occupancies", start)
    body = payload[start:] if end == -1 else payload[start:end]
    if b"D" in body or b"d" in body:
        body = body.replace(b"D", b"E").replace(b"d", b"e")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            values = np.fromstring(body, sep=" ", dtype=np.float64)
        except DeprecationWarning as exc:
            raise ValueError("Malformed number in CHGCAR density grid") from exc
    expected = math.prod(shape)
    if values.size != expected:
        raise ValueError(f"CHGCAR grid {shape} requires {expected} values, found {values.size}")
    values /= volume
    density = values.astype(np.float32)
    if not np.isfinite(density).all():
        raise ValueError("CHGCAR grid contains nonfinite densities")
    return density.reshape(shape, order="F")


def pad_density(density, multiple):
    padding = []
    for size in density.shape:
        total = -size % multiple
        padding.append((total // 2, (total + 1) // 2))
    return np.pad(density, padding)


def create_array(group, name, shape, chunks, dtype):
    create = group.create_array if hasattr(group, "create_array") else group.create_dataset
    return create(name, shape=shape, chunks=chunks, dtype=dtype)


class BucketWriter:
    def __init__(self, path):
        self.root = zarr.open_group(str(path), mode="w-")
        self.data = self.root.create_group("data")
        self.buckets = {}
        self.rows = defaultdict(list)

    def add(self, index, density):
        key = "x".join(map(str, density.shape))
        if key not in self.buckets:
            self.buckets[key] = create_array(
                self.data, key, (0, *density.shape), (1, *density.shape), np.float32,
            )
        bucket = self.buckets[key]
        local_index = bucket.shape[0]
        bucket.append(density[np.newaxis, ...], axis=0)
        self.rows[key].append((index, local_index))

    def finish(self):
        # Match the LMDB converter's logical ordering after it sorts by molecule index.
        keys = sorted(self.rows, key=lambda key: min(self.rows[key])[0])
        records = [
            (bucket_id, local_index, index)
            for bucket_id, key in enumerate(keys)
            for index, local_index in sorted(self.rows[key])
        ]
        table = np.asarray(records, dtype=np.int32)
        for name, column in zip(("global_bucket", "global_index", "indices"), table.T):
            create_array(self.root, name, column.shape, (min(len(column), 8192),), column.dtype)[:] = column
        self.root.attrs["bucket_keys"] = keys
        return len(records), len(keys)


def read_archives(archives, split_by_index, writers, pad_multiple):
    seen = set()
    for number, archive_path in enumerate(archives, start=1):
        print(f"[{number}/{len(archives)}] Reading {archive_path.name}", flush=True)
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive:
                match = CHGCAR_NAME.fullmatch(PurePosixPath(member.name).name)
                if not member.isfile() or match is None:
                    continue
                index = int(match[1]) - 1
                if index not in split_by_index:
                    continue
                if index in seen:
                    raise ValueError(f"Duplicate molecule index {index} in {archive_path.name}: {member.name}")
                try:
                    with archive.extractfile(member) as stream:
                        payload = stream.read()
                    if match[2]:
                        payload = lz4.frame.decompress(payload)
                    density = pad_density(read_chgcar(payload), pad_multiple)
                except (EOFError, OSError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"{archive_path.name}: {member.name}: {exc}") from exc
                writers[split_by_index[index]].add(index, density)
                seen.add(index)
    return seen


def build_dataset(tar_dir, splits_path, out_path, pad_multiple=12, allow_missing=False):
    archives = sorted(path for path in tar_dir.glob("*.tar") if path.is_file())
    if not archives:
        raise FileNotFoundError(f"No .tar files found in {tar_dir}")
    if pad_multiple < 1:
        raise ValueError("pad_multiple must be positive")
    split_by_index = load_splits(splits_path)

    destinations = {split: out_path / f"{split}_data" for split in SPLIT_NAMES}
    out_path.mkdir(parents=True, exist_ok=True)
    for path in destinations.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")

    with TemporaryDirectory(prefix=".annee-zarr-", dir=out_path) as temp:
        staged = {split: Path(temp) / path.name for split, path in destinations.items()}
        writers = {split: BucketWriter(path) for split, path in staged.items()}
        seen = read_archives(archives, split_by_index, writers, pad_multiple)
        messages = []
        for split, writer in writers.items():
            missing = sorted(index for index, name in split_by_index.items() if name == split and index not in seen)
            if missing:
                messages.append(f"{split}: {len(missing)} missing indices (first 10: {missing[:10]})")
            if not writer.rows:
                raise ValueError(f"No densities found for the '{split}' split. " + " | ".join(messages))
        if messages:
            detail = " | ".join(messages)
            if not allow_missing:
                raise ValueError(f"Missing requested CHGCAR files. {detail}")
            print(f"Warning: {detail}", file=sys.stderr)

        counts = {split: writer.finish() for split, writer in writers.items()}
        published = []
        try:
            for split, path in destinations.items():
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"Output already exists: {path}")
                staged[split].rename(path)
                published.append(split)
        except OSError:
            for split in reversed(published):
                destinations[split].rename(staged[split])
            raise

    for split, (samples, buckets) in counts.items():
        print(f"{destinations[split]}: {samples} densities in {buckets} shape buckets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar_dir", "--densities_path", type=Path, required=True, help="Directory of DTU .tar files.")
    parser.add_argument("--splits_path", type=Path, required=True, help="JSON with train, validation, and test indices.")
    parser.add_argument("--out_path", type=Path, required=True, help="Parent directory for the three Zarr splits.")
    parser.add_argument("--pad_multiple", type=int, default=12, help="Round each grid axis up to this multiple.")
    parser.add_argument("--allow_missing", action="store_true", help="Report and omit missing indices from nonempty splits.")
    args = parser.parse_args()
    try:
        build_dataset(args.tar_dir, args.splits_path, args.out_path, args.pad_multiple, args.allow_missing)
    except (OSError, tarfile.TarError, ValueError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")


if __name__ == "__main__":
    main()
