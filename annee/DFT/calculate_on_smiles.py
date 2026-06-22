from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import Chem
from rdkit.Chem import AllChem

from tqdm import tqdm

import gc

from ase import Atoms
from gpaw import GPAW, PW

import pandas as pd

import numpy as np
import json
import csv
import os
import traceback
import multiprocessing as mp

from xtb.ase.calculator import XTB
from ase.optimize import BFGS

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
    # H
    1: 1,

    # Group 1
    3: 1,    # Li
    11: 1,   # Na
    19: 1,   # K
    37: 1,   # Rb
    55: 1,   # Cs

    # Group 2
    4: 2,    # Be
    12: 2,   # Mg
    20: 2,   # Ca
    38: 2,   # Sr
    56: 2,   # Ba

    # Group 13
    5: 3,    # B
    13: 3,   # Al
    31: 3,   # Ga
    49: 3,   # In
    81: 3,   # Tl

    # Group 14
    6: 4,    # C
    14: 4,   # Si
    32: 4,   # Ge
    50: 4,   # Sn
    82: 4,   # Pb

    # Group 15
    7: 5,    # N
    15: 5,   # P
    33: 5,   # As
    51: 5,   # Sb
    83: 5,   # Bi

    # Group 16
    8: 6,    # O
    16: 6,   # S
    34: 6,   # Se
    52: 6,   # Te
    84: 6,   # Po

    # Group 17
    9: 7,    # F
    17: 7,   # Cl
    35: 7,   # Br
    53: 7,   # I
    85: 7,   # At

    # Group 18
    2: 8,    # He
    10: 8,   # Ne
    18: 8,   # Ar
    36: 8,   # Kr
    54: 8,   # Xe
    86: 8,   # Rn

    # Common transition metals
    21: 3,   # Sc
    22: 4,   # Ti
    23: 5,   # V
    24: 6,   # Cr
    25: 7,   # Mn
    26: 8,   # Fe
    27: 9,   # Co
    28: 10,  # Ni
    29: 11,  # Cu
    30: 12,  # Zn

    39: 3,   # Y
    40: 4,   # Zr
    41: 5,   # Nb
    42: 6,   # Mo
    43: 7,   # Tc
    44: 8,   # Ru
    45: 9,   # Rh
    46: 10,  # Pd
    47: 11,  # Ag
    48: 12,  # Cd

    72: 4,   # Hf
    73: 5,   # Ta
    74: 6,   # W
    75: 7,   # Re
    76: 8,   # Os
    77: 9,   # Ir
    78: 10,  # Pt
    79: 11,  # Au
    80: 12,  # Hg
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

def run_single_smiles(smiles, index):
    """
    Executes one DFT calculation in an isolated temporary directory.
    """

    try:
        with TemporaryDirectory(prefix="gpaw_") as tmpdir:

            old_cwd = os.getcwd()
            os.chdir(tmpdir)

            try:

                # ====================================================
                # RDKit: generate conformer ensemble
                # ====================================================

                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    raise ValueError(f"Invalid SMILES: {smiles}")

                mol = Chem.AddHs(mol)

                params = AllChem.ETKDGv3()
                params.randomSeed = 42

                n_atoms = mol.GetNumAtoms()

                if n_atoms < 20:
                    n_confs = 50
                elif n_atoms < 40:
                    n_confs = 25
                else:
                    n_confs = 10

                conf_ids = AllChem.EmbedMultipleConfs(
                    mol,
                    numConfs=n_confs,
                    params=params,
                )

                if len(conf_ids) == 0:
                    raise RuntimeError(
                        f"Conformer generation failed: {smiles}"
                    )

                # ====================================================
                # MMFF optimize all conformers
                # ====================================================

                best_conf = None
                best_energy = float("inf")

                if AllChem.MMFFHasAllMoleculeParams(mol):

                    AllChem.MMFFOptimizeMoleculeConfs(
                        mol,
                        numThreads=1,   # see OOM section
                    )

                    props = AllChem.MMFFGetMoleculeProperties(mol)

                    for conf_id in conf_ids:

                        ff = AllChem.MMFFGetMoleculeForceField(
                            mol,
                            props,
                            confId=conf_id,
                        )

                        if ff is None:
                            continue

                        energy = ff.CalcEnergy()

                        if energy < best_energy:
                            best_energy = energy
                            best_conf = conf_id

                else:

                    # fallback to UFF

                    AllChem.UFFOptimizeMoleculeConfs(
                        mol,
                        numThreads=1,
                    )

                    for conf_id in conf_ids:

                        ff = AllChem.UFFGetMoleculeForceField(
                            mol,
                            confId=conf_id,
                        )

                        if ff is None:
                            continue

                        energy = ff.CalcEnergy()

                        if energy < best_energy:
                            best_energy = energy
                            best_conf = conf_id

                    if energy < best_energy:
                        best_energy = energy
                        best_conf = conf_id

                if best_conf is None:
                    raise RuntimeError(
                        f"Unable to select conformer: {smiles}"
                    )

                # ====================================================
                # Build ASE atoms from lowest-energy MMFF conformer
                # ====================================================

                conf = mol.GetConformer(best_conf)

                symbols = []
                positions = []

                for atom in mol.GetAtoms():

                    pos = conf.GetAtomPosition(atom.GetIdx())

                    symbols.append(atom.GetSymbol())

                    positions.append([
                        pos.x,
                        pos.y,
                        pos.z,
                    ])

                atoms = Atoms(
                    symbols=symbols,
                    positions=positions,
                )

                atoms.center(vacuum=2.0)

                # ====================================================
                # GFN2-xTB geometry optimisation
                # ====================================================

                # atoms.calc = XTB(
                #     method="GFN2-xTB"
                # )

                # opt = BFGS(
                #     atoms,
                #     logfile=None,
                # )

                # opt.run(
                #     fmax=0.05,
                #     steps=200,
                # )

                # remove xTB calculator before GPAW
                atoms.calc = None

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
                    txt=None,          # important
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

                homo, lumo = calc.get_homo_lumo()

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
            "smiles": smiles,
            "success": False,
            "traceback": traceback.format_exc(),
        }


# ============================================================
# Main
# ============================================================

def load_smiles(smiles_path, split):

    with open(
        split,
        "r",
    ) as f:

        splits = json.load(f)

    val_split = set(splits["validation"])

    smiles = []

    with open(smiles_path, "r") as f:

        reader = csv.reader(f)

        for i, row in enumerate(reader):

            # if i in val_split:
            smiles.append("".join(row))

    return smiles


def main(smiles, split):

    smiles_list = load_smiles(smiles, split)

    print(f"Loaded {len(smiles_list)} molecules")

    metadata_rows = []
    shard_idx = 0

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx
    ) as pool:

        futures = {
            pool.submit(run_single_smiles, smi, i): smi
            for i, smi in enumerate(smiles_list)
        }
        successes = 0
        failures = 0
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="DFT calculations"
        ):
            print("Failures: ",failures)
            print("Successes: ",successes)
            result = future.result()

            if result["success"]:
                successes += 1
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
                failures += 1
                print(
                    f"\n✗ {result['smiles']}"
                )

                print(
                    result["traceback"]
                )

    # final partial shard
    if metadata_rows:

        flush_metadata(
            metadata_rows,
            shard_idx
        )


if __name__ == "__main__":
    main("/projects/u6ec/ellis/FundChem.csv", "/projects/u6ec/ellis/annee/annee/data/FundChem/splits.json")