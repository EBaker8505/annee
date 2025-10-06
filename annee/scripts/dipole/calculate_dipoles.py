import numpy as np 
from scdp.data.dataset import LmdbDataset
import argparse
from pathlib import Path
import csv
import torch
from torch.nn import functional as F
from multiprocessing import Process
import math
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
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/My_dipoles/dipole_moments_interpolated"))
parser.add_argument("--num_cores",
                    type=int,
                    help="Number of CPU cores to use",
                    default=60)
args: argparse.Namespace = parser.parse_args()
big_data_paths = args.data_path
out_path = args.out_path
splits_path = args.splits_path
num_cores = args.num_cores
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
    return 15.999
  if num == 9:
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

def dipole(atom_coords, atom_charges, electronic_charges, electronic_grid_size, cell_vectors, electronic_coords, interpolate_factor):
  ang=1
  e_ang2D=0.2081943
  r0=get_centre_of_mass(atom_coords,atom_charges)
  dV = np.linalg.det(cell_vectors)/electronic_grid_size.prod()
  for charge in atom_charges:
    if charge != 1:
      charge -= 2
  charge = np.sum(atom_charges)
  electronic_charges = electronic_charges.reshape((electronic_grid_size[0],electronic_grid_size[1],electronic_grid_size[2]))
  electronic_charges = F.interpolate(torch.from_numpy(electronic_charges).unsqueeze(0).unsqueeze(0),scale_factor=interpolate_factor,mode='trilinear').squeeze(0).squeeze(0).detach().numpy()

  electronic_charges = (electronic_charges/np.sum(electronic_charges))*(charge/dV)
  atomic_dipole=np.tensordot(atom_coords*ang-r0*ang,atom_charges,axes=((0,),(0,)))
  # print('dipole nuclei, D',atomic_dipole*e_ang2D)
  #index grid
  electronic_coords = F.interpolate(torch.from_numpy(electronic_coords).unsqueeze(0).unsqueeze(0),size=(electronic_coords.shape[0]*interpolate_factor**3,3),mode='bilinear').squeeze(0).squeeze(0).detach().numpy()
  coords = electronic_coords.reshape((electronic_grid_size[0]*interpolate_factor,electronic_grid_size[1]*interpolate_factor,electronic_grid_size[2]*interpolate_factor,3))*ang - r0*ang
  el_dipole=np.sum((coords)*electronic_charges[...,None], axis=(0,1,2))*dV
  #dipole
  # print('dipole electrons, D', el_dipole*e_ang2D)
  dipole_total=(-el_dipole + atomic_dipole)*e_ang2D
  # print(index)
  # print(np.linalg.norm(dipole_total))
  # string = string_front + str(index).zfill(6)
  # print(f[string]["computed_italian_dipole_total_norm"])
  # index += 1
  return np.linalg.norm(el_dipole)

def chunk(list, num_chunks):
    for i in range(0, len(list), num_chunks):
        yield list[i:i + num_chunks]

def main(data_paths, i, out_path):
  dipoles = []
  string = str(i)+".pt"
  out_path = out_path / string
  for data_path in data_paths:
    print(data_path.name)
    if data_path.name.split(".")[-1] == "lmdb":
      dataset = LmdbDataset(data_path)
      for data in dataset:
        dipole_calc = dipole(data.coords.detach().numpy(), data.atom_types.detach().numpy(), data.chg_labels.detach().numpy(), data.grid_size[0].detach().numpy(), data.cell[0].detach().numpy(), data.probe_coords.detach().numpy(),1)
        dipoles.append(dipole_calc)
  torch.save(dipoles,out_path)
if __name__ == "__main__":
  dir_length = 0
  for i in big_data_paths.iterdir():
    dir_length+=1
  data_paths = chunk(sorted(big_data_paths.iterdir()),math.ceil(dir_length/num_cores))
  for i, data_path in enumerate(data_paths):
    p = Process(target=main, args=([data_path, i, out_path]))
    p.start()
  p.join()
  dipoles = []
  for data_path in sorted(out_path.iterdir()):
    dipole_list = torch.load(data_path)
    for dipole_val in dipole_list:
      dipoles.append(dipole_val)
  final_path = out_path / "final.pt"
  torch.save(dipoles,final_path)
  # with open('/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/gdb9.sdf.csv', newline='\n') as csvfile:
  #   reader = csv.reader(csvfile, delimiter=",")
  #   array = []
  #   for i, row in enumerate(reader):
  #     if i == 0:
  #       continue
  #     array.append(float(row[4]))
  #   torch.save(array, "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/dipole_moments.pt")

      