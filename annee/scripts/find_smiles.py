import torch
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw
import csv
from rdkit.Chem.MolStandardize import rdMolStandardize

# SDFPATH = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_molnet/gdb9.sdf"  # name the path of the SDF file 

# supply = Chem.SDMolSupplier(SDFPATH)
# with open('SMILES.csv', 'w', newline='') as csvfile:
#     writer = csv.writer(csvfile,delimiter=',')
#     for i, molecule in enumerate(supply):
#         if molecule != None:
#             SMILES = rdMolStandardize.StandardizeSmiles(Chem.MolToSmiles(molecule))
#             writer.writerow([SMILES])

with open("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/SMILES.csv", "r") as csvfile:
    SMILES = []
    reader = csv.reader(csvfile, delimiter= ",",quotechar='"')
    for line in reader:
        SMILES.append(line[0])

smiles_with_solu = []
indices = []
with open("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/curated-solubility-dataset.csv","r") as csvfile:
    reader = csv.reader(csvfile, delimiter= ",",quotechar='"')
    for line in reader:
        if line[4] in SMILES:
            smiles_with_solu.append([line[4],line[5]])
            indices.append(SMILES.index(line[4]))

with open("solubilities.csv", "w") as csvfile:
    writer = csv.writer(csvfile,delimiter=',')
    for entry in smiles_with_solu:
        writer.writerow(entry)

torch.save(indices,"solubility_indices.pt")