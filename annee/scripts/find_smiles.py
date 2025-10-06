import torch
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw
import csv
from rdkit.Chem.MolStandardize import rdMolStandardize

DIPOLEPATH = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt"
SDFPATH = '/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/gdb9.sdf'  # name the path of the SDF file 

dipoles = torch.load(DIPOLEPATH)
supply = Chem.SDMolSupplier(SDFPATH)
total = 0
with open('dipoles.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile,delimiter=',')
    for i, molecule in enumerate(supply):
        if i == 422:
            img = Draw.MolToImage(molecule)
            img.save("Molecule.png")
            print(rdMolStandardize.StandardizeSmiles(Chem.MolToSmiles(molecule)))
            e = d
        # if molecule != None:
        #     SMILES = rdMolStandardize.StandardizeSmiles(Chem.MolToSmiles(molecule))
        #     DIPOLE = dipoles[i]
        #     writer.writerow([SMILES] + [str(DIPOLE)])