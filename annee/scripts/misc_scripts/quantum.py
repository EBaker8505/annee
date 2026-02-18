import os
import random
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
import csv
import argparse

import numpy as np
import psi4
 
file_list = sorted(Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_positions").iterdir())

parser = argparse.ArgumentParser()
parser.add_argument("--array_index",
                    type=int)
parser.add_argument("--batch_index",
                    type=int)
args: argparse.Namespace = parser.parse_args()
array_index = args.array_index
batch_index = args.batch_index

def get_my_files(array_index, batch_index, files):
    total_num = len(files)
    batch_num = total_num // 7 + 1
    array_num = batch_num // 32 + 1
    start = batch_num*batch_index + array_num*array_index
    if array_index != 31:
        my_files = file_list[start:start+array_num]
    else:
        my_files = file_list[start:batch_num*(batch_index+1)]
    return my_files, batch_num, array_num
#psi4.core.be_quiet()
psi4.set_num_threads(4)
psi4.set_memory("128 GB")
 
psi4.set_options({
    "basis": "6-31G**",
    "reference": "rhf",
    "scf_type": "df",
    "e_convergence": 1e-6,
    "d_convergence": 1e-6,
    "damping_percentage": 20
})

def is_float(string):
    try:
        float(string)
        return True
    except ValueError:
        return False

def load_data(filepath):
    with open(filepath, "r") as f:
        lines = [l.strip() for l in f.readlines()]
    # --- 1. number of atoms ---
    N = int(lines[0].strip())
    # --- 2. atom block (starts at line index 2) ---
    atom_types = []
    coords = []

    for i in range(2, 2 + N):
        parts = lines[i].split()
        atom = parts[0]
        s = parts[1:4]
        for i, string in enumerate(s):
            if "*^" in string:
                s[i] = s[i].replace("*^","e")
        x, y, z = map(float,s)
        atom_types.append(atom)
        coords.append((x, y, z))

    # --- 3. After atoms come frequencies, then SMILES, InChI ---
    remaining = lines[2 + N :]

    smiles_line = None
    for line in remaining:
        if is_float(line[0]):
            continue
        else:
            smiles_line = line
            break

    first_smiles = smiles_line.split("\t")[0].strip()

    return atom_types, coords, first_smiles

def clean_cubeprop_directory(directory="."):
    """
    Deletes Da.cube, Db.cube, and Ds.cube inside the given directory.
    Leaves Dt.cube and geom.xyz untouched.
    """
    to_delete = ["Da.cube", "Db.cube", "Ds.cube"]

    for filename in to_delete:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            os.remove(path)

def get_charge_mult (smiles):
 
    # Copied from http://www.mayachemtools.org/docs/modules/html/code/RDKitUtil.py.html
 
    """Calculate spin multiplicity of a molecule. The spin multiplicity is calculated
    from the number of free radical electrons using Hund"s rule of maximum
    multiplicity defined as 2S + 1 where S is the total electron spin. The
    total spin is 1/2 the number of free radical electrons in a molecule.
 
    Arguments:
    Mol (object): RDKit molecule object.
    434
    Returns:
    int : Spin multiplicity.
    int : Charge
    """
    mol = Chem.MolFromSmiles(smiles)
    # Calculate spin multiplicity using Hund"s rule of maximum multiplicity...
    NumRadicalElectrons = 0
    for Atom in mol.GetAtoms():
        NumRadicalElectrons += Atom.GetNumRadicalElectrons()
 
    TotalElectronicSpin = NumRadicalElectrons/2
    SpinMultiplicity = 2 * TotalElectronicSpin + 1
 
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())

    return int(charge), int(SpinMultiplicity)
 
def calculate_orbitals(atomic_symbols,atomic_coordinates,charge,multiplicity):

    lines = []
    lines.append(str(int(charge))+" "+str(int(multiplicity)))
    for symbol, (x, y, z) in zip(atomic_symbols, atomic_coordinates):
        # EXACT formatting:
        # Element, 5 spaces, x formatted to 6 decimals in width >10,
        # 4 spaces between columns (matching given sample: total 5 spaces after element)
        line = f"{symbol}     {x: .6f}    {y: .6f}    {z: .6f}"
        # Remove sign space before negative values to fully match sample formatting
        # (Python's format adds a leading space for positive numbers unless we strip)
        line = line.replace(" -", "-").replace("  ", " ")
        # Re-insert correct spacing pattern
        parts = line.split()
        # symbol, x, y, z
        line = f"{parts[0]}     {parts[1]:>10}   {parts[2]:>10}   {parts[3]:>10}"
        lines.append(line)

    lines.append("symmetry c1")
    reformatted_xyz = "\n".join(lines)

    mol = psi4.geometry(reformatted_xyz)
    energy, wavefunction = psi4.energy("B3LYP", molecule=mol, return_wfn=True)
 
    # Since restricted HF is used, no diff between
    # alpha and beta orbitals
 
    orbitals = wavefunction.Ca()
 
    # wavefunction.to_file("wavefunction.wfn.numpy")
 
    return wavefunction, orbitals.nph[0]

psi4.set_options({
        'cubeprop_tasks': ['density'],   # ONLY density
        'CUBIC_GRID_SPACING' : [0.2,0.2,0.2],
        'CUBIC_GRID_OVERAGE' : [4.0,4.0,4.0]})

my_files, batch_num, array_num = get_my_files(array_index,batch_index,file_list)

def calculate_on_file(file,identifier):
    atom_types, coords, smiles = load_data(file)
    charge, mult = get_charge_mult(smiles)
    #directory = "/rds/project/rds-LhjZoPz1e9s/hilbert/ellis/QM9-DFT/"+str(identifier+array_index*array_num+batch_num*batch_index)
    directory = "/rds/project/rds-LhjZoPz1e9s/hilbert/ellis/QM9-DFT0.2/"+str(identifier+array_index*array_num+batch_num*batch_index)
    if Path(directory).exists() and 1 == 2:
        print("EXISTS SKIPPING")
    else:
        psi4.set_options({'CUBEPROP_FILEPATH' : directory})
        Path(directory).mkdir(parents=False,exist_ok=True)
        wavefunction, orbitals = calculate_orbitals(atom_types, coords, charge, mult)
        psi4.cubeprop(wavefunction)
        clean_cubeprop_directory(directory)
for j, dir in enumerate(my_files):
    calculate_on_file(dir,j)
# file = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_positions/dsgdb9nsd_012344.xyz"
# spacings = np.linspace(0.05,0.2,30)
# for i, spacing in enumerate(spacings):
#     psi4.set_options({'CUBIC_GRID_SPACING' : [spacing,spacing,spacing]})
#     calculate_on_file(file,i)