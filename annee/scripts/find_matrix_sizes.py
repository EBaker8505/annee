from pathlib import Path
from natsort import natsorted
import numpy as np
import torch
matrix_sizes = []
for i in range(140000):
    matrix_sizes.append([])
def read_vec():
    p = f.readline().split()
    n = int(p[0])
    v = np.array(list(map(float, p[1:4])))
    return n, v
for i, mat in enumerate(list(natsorted(Path("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/QM9-DFT0.2").iterdir()))[0:-7]):
    if i % 1000 == 0:
        print(i/1000,flush=True)
    cube_path = mat / "Dt.cube"
    if not cube_path.exists():
        continue
    with open(cube_path, "r") as f:
        f.readline()  # title
        f.readline()  # comment
        f.readline() # matrix vector stuff
        matrix_sizes[int(mat.name.split("/")[-1])] = [read_vec()[0],read_vec()[0],read_vec()[0]]

torch.save(matrix_sizes,"matrix_sizes.pt")

