import torch
from pathlib import Path
import argparse
import json
import numpy as np
from multiprocessing import Pool
from natsort import natsorted

def read_cube(filename):
    """
    Read a Gaussian cube file.
    Returns:
        atoms: list of (Z, [x,y,z]) with coordinates in Bohr
        origin: array(3)
        nx, ny, nz
        ax, ay, az: grid step vectors (each shape (3,))
        rho: density array shape (nx,ny,nz)
    """
    with open(filename, "r") as f:
        f.readline()  # title
        f.readline()  # comment

        # Number of atoms, origin
        parts = f.readline().split()
        natoms = int(parts[0])
        origin = np.array(list(map(float, parts[1:4])))

        # Grid info
        def read_vec():
            p = f.readline().split()
            n = int(p[0])
            v = np.array(list(map(float, p[1:4])))
            return n, v

        nx, ax = read_vec()
        ny, ay = read_vec()
        nz, az = read_vec()

        # Atoms
        atoms = []
        for _ in range(natoms):
            Z, _, x, y, z = f.readline().split()
            atoms.append((int(Z), np.array([float(x), float(y), float(z)])))
        # Density values
        values = []
        for line in f:
            values.extend(line.split())
        rho = np.array(list(map(float, values))).reshape((nx, ny, nz))

    return atoms, origin, nx, ny, nz, ax, ay, az, rho

def compute_dipole(atoms, origin, nx, ny, nz, ax, ay, az, rho):
    # Convert to numpy arrays
    ax = np.array(ax)
    ay = np.array(ay)
    az = np.array(az)

    # --- Compute center of nuclear charge (CNC) ---
    Z_total = sum(Z for Z, _ in atoms)
    R_CNC = sum(Z * R for Z, R in atoms) / Z_total

    nuc_dip = sum(Z * (R - R_CNC) for Z, R in atoms)
    nuc_dip = np.array(nuc_dip)

    # numeric magnitude
    nuc_dip_norm = np.linalg.norm(nuc_dip)

    # --- Build grid coordinates ---
    xs = origin[0] + np.arange(nx)[:, None, None] * ax[0] + \
         np.arange(ny)[None, :, None] * ay[0] + \
         np.arange(nz)[None, None, :] * az[0]

    ys = origin[1] + np.arange(nx)[:, None, None] * ax[1] + \
         np.arange(ny)[None, :, None] * ay[1] + \
         np.arange(nz)[None, None, :] * az[1]

    zs = origin[2] + np.arange(nx)[:, None, None] * ax[2] + \
         np.arange(ny)[None, :, None] * ay[2] + \
         np.arange(nz)[None, None, :] * az[2]

    # Volume element
    dV = abs(np.linalg.det(np.column_stack([ax, ay, az])))



    # Position vectors relative to center of nuclear charge
    Rx = xs - R_CNC[0]
    Ry = ys - R_CNC[1]
    Rz = zs - R_CNC[2]

    # μ = - ∫ r ρ(r) dV
    mu_x = -np.sum(Rx * rho) * dV
    mu_y = -np.sum(Ry * rho) * dV
    mu_z = -np.sum(Rz * rho) * dV

    Ne = np.sum(rho)*dV

    # Convert to Debye
    mu = np.array([mu_x, mu_y, mu_z]) * DEBYE
    mu_tot = np.linalg.norm(mu)

    return mu, mu_tot, R_CNC, Ne

#/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/QM9-DFT
#/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/folder
parser = argparse.ArgumentParser()

parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",
                    default=Path("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/QM9-DFT"))
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",
                    default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/datasplits.json"))
parser.add_argument("--out_path",
                    type=Path,
                    help="Location of where to store large data files.",
                    default=Path("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/tensors"))
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
splits_path = args.splits_path
out_path = args.out_path
train_no = 0
test_no = 0
validation_no = 0
DEBYE = 2.541746

def compute_on_tensors(list_of_dirs_and_pool_index):
    index = 0
    list_of_dirs = list_of_dirs_and_pool_index[0]
    pool_index = list_of_dirs_and_pool_index[1]
    test_list = []
    train_list = []
    validation_list = []
    test_indices = []
    train_indices = []
    validation_indices = []
    atoms_total = []
    dipoles_total = []
    for dir in enumerate(natsorted(list_of_dirs,key=lambda p:p.name)):
        dir = dir[-1]
        i = int(dir.name.split("/")[-1])
        if not (i in train_splits or i in test_splits or i in validation_splits):
            continue
        else:
            found = False
            for file in dir.iterdir():
                if file.name == "Dt.cube":
                    cube_file = file
                    found = True
                    break
            if found:
                atoms, origin, nx, ny, nz, ax, ay, az, rho = read_cube(cube_file)
                write_mat = torch.tensor(rho,dtype=torch.float32)
                if i in test_splits:
                    test_list.append(write_mat)
                    test_indices.append(i)
                    if len(test_list) > 6000:
                        add_string = "testmats"+str(test_no)+".pt"
                        torch.save(test_list,out_path / add_string)
                        add_string = "testmatsinds"+str(test_no)+".pt"
                        torch.save(test_indices,out_path / add_string)
                        test_list = []
                        test_indices = []
                        test_no += 1
                if i in train_splits:
                    train_list.append(write_mat)
                    train_indices.append(i)
                    if len(train_list) > 6000:
                        add_string = "trainmats"+str(train_no)+".pt"
                        torch.save(train_list,out_path / add_string)
                        add_string = "trainmatsinds"+str(train_no)+".pt"
                        torch.save(train_indices,out_path / add_string)
                        train_list = []
                        train_indices = []
                        train_no += 1
                if i in validation_splits:
                    validation_list.append(write_mat)
                    validation_indices.append(i)
                    if len(validation_list) > 6000:
                        add_string = "validationmats"+str(validation_no)+".pt"
                        torch.save(validation_list,out_path / add_string)
                        add_string = "validationmatinds"+str(validation_no)+".pt"
                        torch.save(validation_indices,out_path / add_string)
                        validation_list = []
                        validation_indices = []
                        validation_no += 1
        index += 1
    torch.save(test_list,test_mat_path / str("testmat"+str(pool_index)+".pt"))
    torch.save(test_indices,test_ind_path / str("testinds"+str(pool_index)+".pt"))
    torch.save(train_list,train_mat_path / str("trainmats"+str(pool_index)+".pt"))
    torch.save(train_indices,train_ind_path / str("traininds"+str(pool_index)+".pt"))
    torch.save(validation_list,val_mat_path / str("validationmats"+str(pool_index)+".pt"))
    torch.save(validation_indices,val_ind_path / str("validationinds"+str(pool_index)+".pt"))

if __name__ == "__main__":
    test_ind_path = out_path / "test_inds"
    test_mat_path = out_path / "test_data"
    val_ind_path = out_path / "val_inds"
    val_mat_path = out_path / "val_data"
    train_ind_path = out_path / "train_inds"
    train_mat_path = out_path / "train_data"
    json_file = open(splits_path, "r")
    splits_file = json.load(json_file)
    train_splits = splits_file['train']
    test_splits = splits_file['test']
    validation_splits = splits_file['validation']
    global_list_of_dirs = list(sorted(data_path.iterdir()))
    global_list_of_dirs = natsorted(global_list_of_dirs,key=lambda p:p.name)[0:-7]
    for batch in range(0,100):
        print("----------------------------------------"+str(batch)+"------------------------------------",flush=True)
        mini_list_of_dirs = global_list_of_dirs[batch*1000:(batch+1)*1000]
        list_of_dirs_and_index = []
        for j in range(50):
            list_of_dirs_and_index.append([mini_list_of_dirs[j*20:(j+1)*20],j])
        with Pool(50) as p:
            p.map(compute_on_tensors, list_of_dirs_and_index)

        output_dirs = [train_mat_path,train_ind_path,test_mat_path,test_ind_path,val_mat_path,val_ind_path]
        print("Collating Files...",flush=True)
        for dir in output_dirs:
            save_list = []
            for k, file in enumerate(sorted(dir.iterdir())):
                if len(file.name.split("full")) == 1:
                    tensor_file = torch.load(file,weights_only=False)
                    for val in tensor_file:
                        save_list.append(val)
            string_to_append = "full"+str(batch)+".pt"
            save_dir = dir / string_to_append
            torch.save(save_list,save_dir)



    