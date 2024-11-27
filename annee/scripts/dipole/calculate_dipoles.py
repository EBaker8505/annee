import numpy as np 
from scdp.data.dataset import LmdbDataset
import argparse
from pathlib import Path
import csv
import torch
parser = argparse.ArgumentParser()

parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/qm9"))
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/datasplits.json"))
parser.add_argument("--out_path",
                    type=Path,
                    help="Location of where to store large data files.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/dipoles"))
args: argparse.Namespace = parser.parse_args()
data_paths = args.data_path
out_path = args.out_path
splits_path = args.splits_path

import pickle
ITALIAN_PATH = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/italian_dipoles.pkl"
with open(ITALIAN_PATH, "rb") as file:
    f = pickle.load(file)

string_front = "dsgdb9nsd_"

def get_atomic_weight(num):
  if num == 1:
    return 1.00783
  if num == 6:
    return 12
  if num == 7:
    return 14.003074
  if num == 8:
    return 18.998403

def get_centre_of_mass(atom_coords,atom_charges):
  COM = np.zeros(3)
  mass = 0
  for i, atom_coord in enumerate(atom_coords):
    atom_mass=get_atomic_weight(atom_charges[i])
    COM += atom_mass*atom_coord
    mass+=atom_mass
  COM/=mass
  return COM

def dipole(atom_coords, atom_charges, electronic_charges, electronic_grid_size, cell_vectors, electronic_coords, index):
  ang=1
  e_ang2D=0.2081943
  r0=get_centre_of_mass(atom_coords,atom_charges)
  dV = np.linalg.det(cell_vectors)/electronic_grid_size.prod()
  for charge in atom_charges:
    if charge != 1:
      charge -= 2
  charge = np.sum(atom_charges)
  electronic_charges = (electronic_charges/np.sum(electronic_charges))*(charge/dV)
  electronic_charges = electronic_charges.reshape((electronic_grid_size[0],electronic_grid_size[1],electronic_grid_size[2]))
  atomic_dipole=np.tensordot(atom_coords*ang-r0*ang,atom_charges,axes=((0,),(0,)))
  print('dipole nuclei, D',atomic_dipole*e_ang2D)
  #index grid
  coords = electronic_coords.reshape((electronic_grid_size[0],electronic_grid_size[1],electronic_grid_size[2],3))*ang - r0*ang
  el_dipole=np.sum((coords)*electronic_charges[...,None], axis=(0,1,2))*dV
  #dipole
  print('dipole electrons, D', el_dipole*e_ang2D)
  dipole_total=(-el_dipole + atomic_dipole)*e_ang2D
  print(index)
  print(np.linalg.norm(dipole_total))
  string = string_front + str(index).zfill(6)
  print(f[string]["computed_italian_dipole_total_norm"])
  index += 1
  return dipole_total, index

if __name__ == "__main__":
  # index = 1
  # for data_path in sorted(data_paths.iterdir()):
  #   dataset = LmdbDataset(data_path)
  #   for data in dataset:
  #     print(data.atom_types)
  #     dipole_calc, index = dipole(data.coords.detach().numpy(), data.atom_types.detach().numpy(), data.chg_labels.detach().numpy(), data.grid_size[0].detach().numpy(), data.cell[0].detach().numpy(), data.probe_coords.detach().numpy(), index)

  with open('/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/gdb9.sdf.csv', newline='\n') as csvfile:
    reader = csv.reader(csvfile, delimiter=",")
    array = []
    for i, row in enumerate(reader):
      if i == 0:
        continue
      array.append(float(row[4]))
    torch.save(array, "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/dipole_moments.pt")

      