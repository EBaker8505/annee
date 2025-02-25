import torch
from pathlib import Path
dipole_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt")

out_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_dipoles")
load_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_inds")

pre_string = "valdipoles"

for path in load_path.iterdir():
    suffix = path.name.split("inds")[1]
    out_string = pre_string+suffix
    save_path = out_path / out_string
    indices = torch.load(path)
    dipoles = [dipole for i,dipole in enumerate(dipole_list) if i in indices]
    print(save_path.name)
    torch.save(dipoles,save_path)
