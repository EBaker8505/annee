import torch
from pathlib import Path
from rdkit import Chem
index = 0

good_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/InferenceData/Good_Molecules21.pt")
bad_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/InferenceData/Bad_Molecules39.pt")
mol_data_bad = []
mol_data_good = []

supply = Chem.SDMolSupplier('/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/gdb9.sdf') # name the path of the SDF file 
for index in good_list:
    weights = []
    for atom in supply[index].GetAtoms():
        weights.append(atom.GetAtomicNum())
    mol_data_good.append(weights)
for index in bad_list:
    weights = []
    for atom in supply[index].GetAtoms():
        weights.append(atom.GetAtomicNum())
    mol_data_bad.append(weights)

torch.save(mol_data_good,"Mol_Data_Good.pt")
torch.save(mol_data_bad,"Mol_Data_Bad.pt")