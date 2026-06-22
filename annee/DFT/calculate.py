from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm

from ase.io import read
from gpaw import GPAW, PW

import pandas as pd
import numpy as np
import traceback
import multiprocessing as mp
import os

ctx = mp.get_context("spawn")

# ============================================================
# Configuration
# ============================================================

N_WORKERS = 24

OUTPUT_DIR = Path("densities").resolve()
OUTPUT_DIR.mkdir(exist_ok=True)

METADATA_DIR = OUTPUT_DIR / "metadata"
METADATA_DIR.mkdir(exist_ok=True)

FLUSH_EVERY = 10000

VALENCE_ELECTRONS = {
    1: 1,
    5: 3,
    6: 4,
    7: 5,
    8: 6,
    9: 7,
    14: 4,
    15: 5,
    16: 6,
    17: 7,
    35: 7,
    53: 7,
}

def flush_metadata(rows, shard_idx):
    if not rows:
        return

    df = pd.DataFrame(rows)

    output_path = (
        METADATA_DIR
        / f"metadata_{shard_idx:06d}.parquet"
    )

    df.to_parquet(
        output_path,
        index=False,
    )

# ============================================================
# Worker
# ============================================================

def run_single_xyz(xyz_path):

    xyz_path = Path(xyz_path)
    conf_id = xyz_path.stem
    mol_id = xyz_path.parents[0].stem

    index = mol_id+"_"+conf_id

    try:
        with TemporaryDirectory(prefix="gpaw_") as tmpdir:

            old_cwd = os.getcwd()
            os.chdir(tmpdir)

            try:

                # ====================================================
                # Read XYZ
                # ====================================================

                atoms = read(xyz_path)

                atoms.center(vacuum=2.0)

                # ====================================================
                # Count valence electrons
                # ====================================================

                target_valence_electrons = 0

                for atom in atoms:

                    Z = atom.number

                    if Z not in VALENCE_ELECTRONS:
                        raise ValueError(
                            f"No valence electron definition "
                            f"for Z={Z}"
                        )

                    target_valence_electrons += (
                        VALENCE_ELECTRONS[Z]
                    )

                # ====================================================
                # GPAW
                # ====================================================

                calc = GPAW(
                    mode=PW(500),
                    xc="PBE",
                    kpts=(1, 1, 1),
                    spinpol=False,
                    symmetry="off",
                    eigensolver="dav",
                    txt=None,
                    occupations={
                        "name": "fermi-dirac",
                        "width": 0.1,
                    },
                    convergence={
                        "energy": 1e-6,
                        "density": 1e-6,
                        "eigenstates": 1e-8,
                    },
                )

                atoms.calc = calc

                energy = atoms.get_potential_energy()

                dipole = calc.get_dipole_moment()

                # e·Å -> Debye
                dipole_debye = dipole * 4.80320427

                density = calc.get_pseudo_density(
                    gridrefinement=2
                )

                dv = (
                    atoms.get_volume()
                    / np.prod(density.shape)
                )

                integrated_density = (
                    density.sum() * dv
                )

                density *= (
                    target_valence_electrons
                    / integrated_density
                )

                output_file = (
                    OUTPUT_DIR
                    / f"{index}.npy"
                )

                density = density.astype(np.float32)

                np.save(output_file, density)

                calc.write("tmp.gpw", mode="all")
                calc = None
                atoms.calc = None

                gc.collect()

                return {
                    "smiles": smiles,
                    "energy": float(energy),
                    "dipole_x": float(dipole_debye[0]),
                    "dipole_y": float(dipole_debye[1]),
                    "dipole_z": float(dipole_debye[2]),
                    "dipole_magnitude": float(
                        np.linalg.norm(dipole_debye)
                    ),
                    "target_valence_electrons":
                        target_valence_electrons,
                    "homo": float(homo),
                    "lumo": float(lumo),
                    "gap" : float(homo-lumo),
                    "success": True,
                }

            finally:
                os.chdir(old_cwd)

    except Exception:

        return {
            "xyz_file": str(xyz_path),
            "success": False,
            "traceback": traceback.format_exc(),
        }


# ============================================================
# Main
# ============================================================

from pathlib import Path
import json


def load_xyz_files(root):

    root = Path(root)

    xyz_files = []

    for dir in root.iterdir():
        for file in dir.iterdir():
            xyz_files.append(file.absolute())


    return xyz_files

def main(root):

    xyz_files = load_xyz_files(root)

    print(
        f"Loaded {len(xyz_files)} xyz files"
    )

    metadata_rows = []
    shard_idx = 0

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx
    ) as pool:

        futures = {
            pool.submit(
                run_single_xyz,
                xyz_file
            ): xyz_file
            for xyz_file in xyz_files
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="DFT calculations"
        ):

            result = future.result()

            if result["success"]:

                metadata_rows.append(
                    {
                        k: v
                        for k, v in result.items()
                        if k != "success"
                    }
                )

                if len(metadata_rows) >= FLUSH_EVERY:

                    flush_metadata(
                        metadata_rows,
                        shard_idx
                    )

                    shard_idx += 1
                    metadata_rows.clear()

            else:

                print(
                    f"\n✗ {result['xyz_file']}"
                )

                print(
                    result["traceback"]
                )

    if metadata_rows:

        flush_metadata(
            metadata_rows,
            shard_idx
        )


if __name__ == "__main__":
    main(
        "/projects/u6ec/ellis/annee/annee/data/SPICE/conformers",
    )