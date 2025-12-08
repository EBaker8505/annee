from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms
import numpy as np
import torch
device = "cuda"
def smiles_to_3d_mol(smiles: str, optimize: bool = True):
    """
    Convert a SMILES string to a 3D molecule with coordinates.

    Args:
        smiles (str): The SMILES representation of the molecule.
        optimize (bool): Whether to perform geometry optimization.

    Returns:
        mol (rdkit.Chem.Mol): The molecule object with 3D coordinates.
    """
    # Convert SMILES to a molecule
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string")

    # Add hydrogens
    mol = Chem.AddHs(mol)

    # Embed molecule in 3D
    success = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    if success != 0:
        raise ValueError("Embedding failed")

    # Optimize geometry
    if optimize:
        AllChem.UFFOptimizeMolecule(mol)

    return mol

# Example usage
def get_coords(smiles,tolerance):
    mol3d = smiles_to_3d_mol(smiles)
    # Print 3D coordinates
    conf = mol3d.GetConformer()
    min_x = 0
    min_y = 0
    min_z = 0
    for atom in mol3d.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        if pos.x < min_x:
            min_x = pos.x
        if pos.y < min_y:
            min_y = pos.y
        if pos.z < min_z:
            min_z = pos.z
    max_x = 0
    max_y = 0
    max_z = 0
    atom_coords = []
    atom_types = []
    for atom in mol3d.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        pos.x-=min_x
        pos.y-=min_y
        pos.z-=min_z
        if pos.x > max_x:
            max_x = pos.x
        if pos.y > max_y:
            max_y = pos.y
        if pos.z > max_z:
            max_z = pos.z
        atom_coords.append([pos.x+tolerance/2,pos.y+tolerance/2,pos.z+tolerance/2])
        atom_types.append(atom.GetAtomicNum())
    max_x+=tolerance
    max_y+=tolerance
    max_z+=tolerance
    max_dim = max(max_x,max_y,max_z)
    mult = 64/max_dim
    dim_x = round(max_x*mult)
    dim_y = round(max_y*mult)
    dim_z = round(max_z*mult)
    coords = generate_3d_grid(dim_x,dim_y,dim_z,max_x,max_y,max_z)
    return coords.to(device), torch.tensor([dim_x,dim_y,dim_z]).to(device), torch.tensor(atom_coords).to(device), torch.tensor(atom_types).to(device)
def generate_3d_grid(i,j,k,maxx,maxy,maxz):
    x, y, z = np.meshgrid(np.arange(0,maxx,maxx/i), np.arange(0,maxy,maxy/j), np.arange(0,maxz,maxz/k), indexing='ij')
    coords = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    return torch.tensor(coords)

def main(SMILES):
    coords, cell, atom_coords, atom_types = get_coords(SMILES,2)
    return coords.to(device), cell.to(device), atom_coords.to(device), atom_types.to(device)
if __name__ == "__main__":
    SMILES = "c1ccccc1"
    coords, cell, atom_coords, atom_types = main(SMILES)
    print(atom_coords)
    print(cell)
    print(coords)