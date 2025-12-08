import numpy as np
from pyscf import gto, tools
from pyscf.dft.numint import NumInt


def load_density_matrix(npz_file):
    """Load density matrix from density.npz"""
    with np.load(npz_file) as loaded_data:
        dens_vector = loaded_data['orca.scfp']

    # Re-inflate the symmetric matrix
    n = int((np.sqrt(8 * len(dens_vector) + 1) - 1) // 2)
    mat = np.zeros((n,n))
    mat[np.triu_indices(n)] = dens_vector
    mat = mat + mat.T - np.diag(mat.diagonal())
    return mat

def orthonormalize(C, S, occ, tol=1e-12):
    """
    Orthonormalize MO coefficients C using overlap S.
    Works with corrupted Molden files.
    """
    # Build MO overlap M = C^T S C
    M = C.T @ S @ C
    M = 0.5 * (M + M.T)

    w, v = np.linalg.eigh(M)

    # Clamp bad eigenvalues
    negative = w < -1e-12
    if np.any(negative):
        print("[warn] Negative eigenvalues:", w[negative])

    w_clamped = np.clip(w, tol, None)

    # M^{-1/2}
    inv_sqrt = v @ np.diag(1.0 / np.sqrt(w_clamped)) @ v.T

    C_orth = C @ inv_sqrt

    # Check orthonormality
    dev = np.max(np.abs(C_orth.T @ S @ C_orth - np.eye(C_orth.shape[1])))
    print(f"[info] Orthonormality deviation = {dev:.3e}")

    return C_orth

def generate_density_matrix(mol, mo_coeff, mo_occ, tol=1e-12):
    C = np.array(mo_coeff)
    occ = np.array(mo_occ, dtype=float)
    # Compute S and show C^T S C eigenvalues
    S = mol.intor('int1e_ovlp')
    if S.ndim == 2:
        S_alpha = S
        S_beta = S
    if S.ndim == 3:
        S_alpha = S[0]
        S_beta = S[1]
    # -------------------------------
    # Case 1 — Restricted (RHF/ROHF)
    # -------------------------------
    if C.ndim == 2:
        C = mo_coeff
        occ = mo_occ

        # Orthonormalize
        C_orth = orthonormalize(C, S_alpha, occ)

        # Build restricted density
        P = C_orth @ np.diag(occ) @ C_orth.T

        # Compute total electron count
        Ne = np.trace(P @ S_alpha)

        print(f"[RHF] Ne = {Ne:.6f}")
        return P, Ne

    # -------------------------------
    # Case 2 — Unrestricted (UHF/UKS)
    # -------------------------------
    elif C.ndim == 3:
        C_alpha, C_beta = mo_coeff
        occ_alpha, occ_beta = mo_occ

        print("[UHF] Orthonormalising alpha block…")
        Ca_orth = orthonormalize(C_alpha, S_alpha, occ_alpha)

        print("[UHF] Orthonormalising beta block…")
        Cb_orth = orthonormalize(C_beta, S_beta, occ_beta)

        # Build spin-resolved densities
        Pa = Ca_orth @ np.diag(occ_alpha) @ Ca_orth.T
        Pb = Cb_orth @ np.diag(occ_beta) @ Cb_orth.T

        # Total density
        P = Pa + Pb

        # Electron count
        Ne = np.trace(Pa @ S_alpha) + np.trace(Pb @ S_beta)

        print(f"[UHF] Ne = {Ne:.6f}")
        return P, Ne

    else:
        raise ValueError("Unsupported mo_coeff format.")

def load_molecule_from_wfn(wfn_file):
    """
    Load ORCA .wfn (Molden format) using PySCF.
    """
    mol, mo_energy, mo_coeff, mo_occ, irrep_labels, spins = tools.molden.load(wfn_file, verbose=0)
    return mol, mo_coeff, mo_occ


def compute_density(mol, P, grid):
    """
    Compute electron density ρ(r) on a grid of points.
    """
    ao = NumInt().eval_ao(mol, grid)   # (Npoints, nao)
    rho = np.einsum("pi,ij,pj->p", ao, P, ao)  # Scalar density
    return rho


def write_cube(filename, mol, rho, X, Y, Z):
    """
    Write Gaussian .cube file from density array and grid.
    """
    natoms = mol.natm
    nx, ny, nz = X.shape

    # Grid origin
    origin = np.array([X[0,0,0], Y[0,0,0], Z[0,0,0]])

    # Grid spacing vectors
    ax = (X[1,0,0] - X[0,0,0], Y[1,0,0] - Y[0,0,0], Z[1,0,0] - Z[0,0,0])
    ay = (X[0,1,0] - X[0,0,0], Y[0,1,0] - Y[0,0,0], Z[0,1,0] - Z[0,0,0])
    az = (X[0,0,1] - X[0,0,0], Y[0,0,1] - Y[0,0,0], Z[0,0,1] - Z[0,0,0])

    with open(filename, "w") as f:
        f.write("Electron density cube file\n")
        f.write("Generated from ORCA wfn + density matrix\n")

        # Origin
        f.write(f"{natoms:5d} {origin[0]:12.6f} {origin[1]:12.6f} {origin[2]:12.6f}\n")

        # Grid layout
        f.write(f"{nx:5d} {ax[0]:12.6f} {ax[1]:12.6f} {ax[2]:12.6f}\n")
        f.write(f"{ny:5d} {ay[0]:12.6f} {ay[1]:12.6f} {ay[2]:12.6f}\n")
        f.write(f"{nz:5d} {az[0]:12.6f} {az[1]:12.6f} {az[2]:12.6f}\n")

        # Atoms
        for ia in range(natoms):
            Z = mol.atom_charge(ia)
            x, y, z = mol.atom_coord(ia)
            f.write(f"{int(Z):5d} {0.0:12.6f} {x:12.6f} {y:12.6f} {z:12.6f}\n")

        # Density values
        rho_flat = rho.ravel()
        for i, v in enumerate(rho_flat):
            f.write(f"{v:13.5e}")
            if (i+1) % 6 == 0:
                f.write("\n")
        f.write("\n")

    print(f"Wrote cube file: {filename}")


def main():
    wfn_file = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/datasets/OMol25/QM9_Like_Mols/ehtanol/orca.molden.input"

    print("Loading wavefunction...")
    mol, mo_coeff, mo_occ = load_molecule_from_wfn(wfn_file)

    print("Loading density matrix...")
    # P = load_density_matrix(density_file)

    P, Ne = generate_density_matrix(mol, mo_coeff, mo_occ)
    # Choose grid size

    coords = mol.atom_coords()
    center = coords.mean(axis=0)

    grid_sizes = np.arange(10,400,10)


    spans = [6]  # Å to each side
    for grid_size in grid_sizes:
        # Build grid around molecule
        nx = ny = nz = grid_size
        for span in spans:
            x = np.linspace(center[0]-span, center[0]+span, nx)
            y = np.linspace(center[1]-span, center[1]+span, ny)
            z = np.linspace(center[2]-span, center[2]+span, nz)

            X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
            grid = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

            print("Computing density...")
            rho = compute_density(mol, P, grid)
            rho_tensor = rho.reshape((nx, ny, nz))

            print("Writing density.cube ...")
            write_cube("density_g"+str(grid_size)+"s_"+str(span)+".cube", mol, rho_tensor, X, Y, Z)
        



if __name__ == "__main__":
    main()
