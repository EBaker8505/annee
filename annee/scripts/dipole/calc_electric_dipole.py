import torch
from torch import functional as F
from pathlib import Path

dV = 10

y = torch.arange(64)
electronic_coords = torch.cartesian_prod(y,y,y).view(64,64,64,3)

DIR = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data")

for file in DIR.iterdir():
    electronic_charges = torch.load(file)
    name = file.name.split("mats")[1].split(".")[0]
    save_name = "el_dipoles"+name+".pt"
    el_dipoles = []
    for i, tensor in enumerate(electronic_charges):
        tensor = tensor.unsqueeze(3).repeat(1,1,1,3)*dV
        centre_of_charge = (torch.sum((electronic_coords)*tensor, axis=(0,1,2))/torch.sum(tensor))*3
        coords = (electronic_coords - centre_of_charge)
        el_dipole = torch.sum((coords)*tensor, axis=(0,1,2))
        el_dipoles.append(el_dipole)
    torch.save(el_dipoles,save_name)
    print("PASS")