import numpy as np
from lmdbdataset import LmdbDataset
from pathlib import Path
import torch
import yaml
from utils import get_padding_mask
from pyscf import gto, tools
from natsort import natsorted
import math
# Physical constants
E_CHARGE = 1.602176634e-19              # Coulomb
DEBYE_CONV = 3.33564095198152e-30       # 1 Debye = 3.33564e-30 C·m

def compute_dipole_moments(
    density,
    spacing,
    nuclear_coords,
    nuclear_Z,
    density_units="e_per_m3",
    include_electron_charge=True,
):
    """
    Compute electronic dipole from an electron density grid,
    nuclear dipole from point charges, and the total dipole.
    The origin is automatically set to the center of nuclear charge.

    All dipoles are returned in Debye and SI units.

    Parameters
    ----------
    density : ndarray (H,W,D)
        Electron number density (electrons per volume).
    spacing : (dx, dy, dz)
        Grid spacing in meters.
    nuclear_coords : ndarray (N,3)
        Nuclear positions in meters.
    nuclear_Z : ndarray (N,)
        Atomic numbers.
    density_units : str
        "e_per_m3" recommended. Others can be added as needed.
    include_electron_charge : bool
        Whether to multiply electron density by charge -e.

    Returns
    -------
    dict with:
        origin
        electronic_debye, nuclear_debye, total_debye
        electronic_SI, nuclear_SI, total_SI
    """

    density = np.asarray(density, float)
    nuclear_coords = np.asarray(nuclear_coords, float)
    nuclear_Z = np.asarray(nuclear_Z, float)

    # ----------------------------------------------------------
    # 1. Compute center of nuclear charge (origin)
    # ----------------------------------------------------------
    # origin = Σ Z_i r_i / Σ Z_i
    Z_total = np.sum(nuclear_Z)
    origin = np.sum(nuclear_coords * nuclear_Z[:, None], axis=0) / Z_total

    # Shift nuclear coordinates so origin = center of nuclear charge
    shifted_nuc_coords = nuclear_coords - origin

    # ----------------------------------------------------------
    # 2. Electronic dipole from density
    # ----------------------------------------------------------
    dx, dy, dz = spacing
    voxel_vol = dx * dy * dz

    H, W, D = density.shape

    # Build coordinate grid relative to new origin
    xs = (np.arange(H) * dx) - origin[0]
    ys = (np.arange(W) * dy) - origin[1]
    zs = (np.arange(D) * dz) - origin[2]

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Raw integral (electron_number * meters)
    raw_dipole = np.array([
        np.sum(X * density) * voxel_vol,
        np.sum(Y * density) * voxel_vol,
        np.sum(Z * density) * voxel_vol
    ])

    if include_electron_charge:
        electronic_SI = -E_CHARGE * raw_dipole
    else:
        electronic_SI = raw_dipole

    electronic_debye = electronic_SI / DEBYE_CONV

    # ----------------------------------------------------------
    # 3. Nuclear dipole
    # ----------------------------------------------------------
    # Nuclear dipole = Σ Z_i * e * (r_i - origin)
    nuclear_SI = np.sum((shifted_nuc_coords * (nuclear_Z * E_CHARGE)[:, None]), axis=0)
    nuclear_debye = nuclear_SI / DEBYE_CONV

    # ----------------------------------------------------------
    # 4. Total dipole
    # ----------------------------------------------------------
    total_SI = nuclear_SI - electronic_SI
    total_debye = total_SI / DEBYE_CONV

    return {
        "origin": origin,
        "electronic_debye": np.linalg.norm(electronic_debye),
        "nuclear_debye": np.linalg.norm(nuclear_debye),
        "total_debye": np.linalg.norm(total_debye),
        "electronic_SI": electronic_SI,
        "nuclear_SI": nuclear_SI,
        "total_SI": total_SI,
    }

def main_from_density_pt():
    angstrom = 1e-10

    orig_dipoles = []
    recons_dipoles = []
    inf_values = []
    for j, lmdb_dir in enumerate(sorted(Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9").iterdir())):
        print(j,flush=True)
        if (lmdb_dir.name).split(".")[-1] == "lmdb":
            dataset = LmdbDataset(lmdb_dir) 
            for i, data in enumerate(dataset):
                print("________________________________PASS____________________________:",i)
                cell = data.cell.numpy()
                grid_size = data.grid_size.numpy()
                coords = data.coords.numpy()
                atom_types = data.atom_types.numpy()
                rho = data.chg_labels
                for a, atom in enumerate(atom_types):
                    if atom > 1:
                        #rho = add_gaussian(rho,coords[a],data.probe_coords)
                        atom_types[a] -= 2
                spacing=(cell[0][0][0]/grid_size[0][0], cell[0][1][1]/grid_size[0][1], cell[0][2][2]/grid_size[0][2])
                density_grid = rho.view((grid_size[0][0],grid_size[0][1],grid_size[0][2])).numpy()
                result_orig = compute_dipole_moments(
                    density=density_grid*1e30,
                    spacing=[spacing[0]*1e-10,spacing[1]*1e-10,spacing[2]*1e-10],
                    nuclear_coords=[coord*angstrom for coord in coords],
                    nuclear_Z=atom_types
                )
                #write_cube("density.cube",nuclear_coords=coords,density=density_grid,atomic_numbers=atom_types,voxel_size=spacing,origin=result_orig["origin"])
                print("Electronic dipole (D):", result_orig["electronic_debye"])
                print("Nuclear dipole (D):",    result_orig["nuclear_debye"])
                print("Total dipole (D):",      result_orig["total_debye"])
                print("Origin (metres):", result_orig["origin"])
                print(atom_types,flush=True)
                orig_dipoles.append(result_orig["total_debye"])
                torch.save(orig_dipoles,"/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_mymats/orig_dipoles.pt")
                if i == 99:
                    break
            break
DEBYE = 2.541746  # 1 e·Bohr to Debye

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

def compute_dipole_from_cube(cube_file):
    atoms, origin, nx, ny, nz, ax, ay, az, rho = read_cube(cube_file)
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
    print("NUCLEAR:", nuc_dip_norm)

    # --- Build grid coordinates ---
    xs = origin[0] + np.arange(nx)[:, None, None] * ax[0] + ax[0]/2 + \
         np.arange(ny)[None, :, None] * ay[0] + ay[0] / 2 + \
         np.arange(nz)[None, None, :] * az[0] + az[0] / 2

    ys = origin[1] + np.arange(nx)[:, None, None] * ax[1] + ax[1]/2 + \
         np.arange(ny)[None, :, None] * ay[1] + ay[1] / 2 + \
         np.arange(nz)[None, None, :] * az[1] + az[1] / 2

    zs = origin[2] + np.arange(nx)[:, None, None] * ax[2] + ax[2]/2 + \
         np.arange(ny)[None, :, None] * ay[2] +ay[2] / 2 + \
         np.arange(nz)[None, None, :] * az[2] + az[2] / 2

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

def center_of_nuclear_charge(mol):
    """
    Compute the center of nuclear charge (CNC):
        R_CNC = sum_A Z_A R_A / sum_A Z_A
    mol.atom_coords() returns coordinates in Angstrom by default in PySCF's Mole?
    BUT PySCF Mole created from molden.load should already have coords in Bohr.
    We will treat coordinates as given in the mol object (PySCF uses Bohr internally).
    """
    coords = mol.atom_coords()
    zs = np.array([mol.atom_charge(i) for i in range(mol.natm)])
    Zsum = zs.sum()
    R_cnc = np.sum(zs[:,None] * coords, axis=0) / Zsum
    return R_cnc

def compute_dipole_from_density(mol, P, origin_CNC=None):
    """
    Compute electronic dipole from density matrix P and molecule mol.
    origin_CNC: if provided, shift dipole integrals so dipole is computed about origin_CNC.
    Returns dipole components in atomic units (e * Bohr).
    """
    # Get dipole integrals: int1e_r returns shape (3, nao, nao) with components (x,y,z)
    # In some PySCF versions, use mol.intor('int1e_r', comp=3)
    try:
        R_int = mol.intor('int1e_r', comp=3)  # shape (3, nao, nao)
    except Exception:
        # alternate name
        R_int = mol.intor('int1e_rp', comp=3)

    S = mol.intor('int1e_ovlp')

    if origin_CNC is None:
        # default origin at zero (so nuclear dipole might be nonzero)
        origin_CNC = np.zeros(3)

    # Shift R integrals: R_shift = R_int - origin * S
    R_shift = np.empty_like(R_int)
    for k in range(3):
        R_shift[k] = R_int[k] - origin_CNC[k] * S

    # μ_elec (au) = - sum_{μν} P_{μν} R_shift[k]_{μν}
    mu_au = np.array([-np.einsum('ij,ij->', P, R_shift[k]) for k in range(3)])
    return mu_au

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

def load_molden6_and_fix_cart(molden_file, verbose=0):
    """
    Load molden (6-value API) and if the basis appears to be Cartesian
    while mol.cart is False, rebuild a mol object with cart=True so
    integrals match MO coefficients ordering.
    Returns: mol_fixed, mo_energy, mo_coeff, mo_occ, irrep_labels, spins
    """
    mol, mo_energy, mo_coeff, mo_occ, irrep_labels, spins = tools.molden.load(molden_file, verbose=verbose)
    # Inspect internal basis flags
    bas = mol._bas  # array of shell descriptors
    # bas rows: (atom_index, ang, cart_flag, nprim, ...)
    cart_flags = [bool(int(row[2])) for row in bas]  # True means cartesian shell
    any_cart = any(cart_flags)
    all_cart = all(cart_flags)

    print("mol.cart (original) =", mol.cart)
    print(f"Detected cart flags in mol._bas: any_cart={any_cart}, all_cart={all_cart}")
    # If molden data are cartesian but mol.cart is False (spherical), rebuild as cartesian
    if any_cart and not mol.cart:
        print("[info] Basis shells appear Cartesian but mol.cart is False — rebuilding mol with cart=True")
        # Reconstruct mol with same atom/basis but set cart=True
        mol_cart = gto.Mole()
        mol_cart.atom = mol.atom  # atom list from loaded mol
        mol_cart.basis = mol._basis  # raw user basis (string/dict) -- use mol._basis if present
        # If mol._basis isn't the user-format basis, try mol._basis or mol.basis
        # Ensure we set cart True BEFORE build
        mol_cart.cart = True
        mol_cart.verbose = 0
        mol_cart.unit = mol.unit if hasattr(mol, 'unit') else 'Bohr'
        # If mol has charge/spin set, copy them:
        try:
            mol_cart.charge = mol.charge
            mol_cart.spin = mol.spin
        except Exception:
            pass
        # If mol.basis is a dict rather than _basis variable
        # prefer using mol.basis attribute if _basis not suitable:
        try:
            # mol.basis is typically a dict mapping atom->basis; prefer it if exists
            if hasattr(mol, 'basis') and mol.basis:
                mol_cart.basis = mol.basis
        except Exception:
            pass

        # Build the new mol:
        mol_cart.build()

        # Sanity check: shapes should match
        print("mol_cart.nao_nr() =", mol_cart.nao_nr())
        # Note: mo_coeff should be used as provided from tools.molden; no change to mo_coeff
        return mol_cart, mo_energy, mo_coeff, mo_occ, irrep_labels, spins

    else:
        # No mismatch detected; return original mol
        return mol, mo_energy, mo_coeff, mo_occ, irrep_labels, spins

def main_from_wavefunction():
    wfn_file = "orca.molden.input"
    mol, mo_energy, mo_coeff, mo_occ, irrep_labels, spins = load_molden6_and_fix_cart(wfn_file)

    # prints whether PySCF expects Cartesian shells
    print("mol.cart =", mol.cart)
    # show basis info: (atom, shell angular momentum, number of primitives, cart flag)
    for ib, b in enumerate(mol._bas):
        atom_idx = int(b[0])
        ang = int(b[1])
        nprim = int(b[3])
        cart = bool(b[2])   # 1 -> cartesian, 0 -> spherical in PySCF internal repr
        print(ib, atom_idx, "ang", ang, "nprim", nprim, "cart?", cart)

    print("Molecule read. Number of atoms:", mol.natm)
    print("Number of AOs:", mol.nao_nr())

    # Build density matrix
    P, Ne = generate_density_matrix(mol,mo_coeff,mo_occ)
    print("Density matrix built.")

    # Compute CNC
    R_cnc = center_of_nuclear_charge(mol)
    print("Center of Nuclear Charge (Bohr):", R_cnc)

    # Compute dipole about CNC
    mu_au = compute_dipole_from_density(mol, P, origin_CNC=R_cnc)

    mu_debye = mu_au * DEBYE
    mu_tot = np.linalg.norm(mu_debye)

    print("\nElectronic dipole (about CNC):")
    print(f"  μ_x = {mu_debye[0]:12.6f} Debye")
    print(f"  μ_y = {mu_debye[1]:12.6f} Debye")
    print(f"  μ_z = {mu_debye[2]:12.6f} Debye")
    print(f"  |μ|  = {mu_tot:12.6f} Debye")

    # Show that nuclear dipole about CNC is zero (numerical tiny residual)
    # μ_nuc = sum_A Z_A (R_A - R_cnc)
    coords = mol.atom_coords()
    zs = np.array([mol.atom_charge(i) for i in range(mol.natm)])
    mu_nuc_au = np.sum(zs[:,None] * (coords - R_cnc), axis=0)
    print("\nNuclear dipole about CNC (should be ~0):", mu_nuc_au * DEBYE)

def main_from_cube():
    dipoles = []
    spans = []
    spacings = []
    dipole_folder = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/spacing0.1")
    for folder in natsorted(dipole_folder.iterdir()):
        for file in folder.iterdir():
            if file.name == "Dt.cube":
                calc_file = file
                break
        mu, mu_total, R_CNC, Ne = compute_dipole_from_cube(file)
        print(mu)
        dipoles.append(mu_total)
    torch.save(dipoles,"/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_mymats/dipoles.pt")     

def write_cube(
    filename: str,
    nuclear_coords: np.ndarray,
    density: np.ndarray,
    atomic_numbers,
    origin = [0.0, 0.0, 0.0],
    voxel_size = [1.0, 1.0, 1.0],
    axis_order = "zyx",
    comment_lines = ("Generated by write_cube.py", "Density in e / Å^3"),
) -> None:
    """
    Write a .cube file.

    Parameters
    ----------
    filename :
        Output filename, e.g. "density.cube"
    nuclear_coords :
        ndarray shape (N,3) in Angstroms
    density :
        3D ndarray containing grid values. Default assumed shape (Nz, Ny, Nx) so index as density[z,y,x]
    atom_types :
        sequence length N: element symbols ("C","H",...) or atomic numbers (6,1,...)
    origin :
        origin of the volumetric grid in Angstroms (x0,y0,z0). Default (0,0,0).
    voxel_size :
        (dx, dy, dz) step sizes in Angstroms (spacing along x,y,z)
    axis_order :
        String containing permutation of 'x','y','z' describing how array axes map to Cartesian axes.
        Default "zyx" means density axis 0 -> z, axis 1 -> y, axis 2 -> x (i.e. density[z,y,x]).
        If your density is ordered (nx,ny,nz) pass axis_order="xyz".
    comment_lines :
        Two comment lines written at top of file.
    """
    nuclear_coords = np.asarray(nuclear_coords, dtype=float)
    if nuclear_coords.ndim != 2 or nuclear_coords.shape[1] != 3:
        raise ValueError("nuclear_coords must be shape (N,3)")

    density = np.asarray(density, dtype=float)
    if density.ndim != 3:
        raise ValueError("density must be a 3D array")

    N = nuclear_coords.shape[0]

    # Determine grid dimensions (nx, ny, nz) as counts along x,y,z
    # axis_order defines mapping from density axes to cartesian x/y/z.
    # e.g. axis_order='zyx' (default) means density.shape == (nz, ny, nx)
    axis_order = axis_order.lower()
    if set(axis_order) != set("xyz") or len(axis_order) != 3:
        raise ValueError("axis_order must be a permutation of 'x','y','z', e.g. 'zyx' or 'xyz'")

    # Build a mapping from cartesian axes to density axes
    # cart_to_arr[i] gives the density axis index corresponding to cartesian axis order [x,y,z]
    cart_axes = ['x','y','z']
    cart_to_arr = [axis_order.index(ax) for ax in cart_axes]  # example: [2,1,0] for 'zyx'
    # Number of voxels along x,y,z:
    nx, ny, nz = (density.shape[cart_to_arr[0]],
                  density.shape[cart_to_arr[1]],
                  density.shape[cart_to_arr[2]])

    dx, dy, dz = voxel_size


    # Prepare density flat array in order required by cube: iterate z, then y, then x.
    # That requires axes ordered as (nz, ny, nx) in memory order.
    # We'll reorder the density accordingly.
    reorder = (cart_to_arr[2], cart_to_arr[1], cart_to_arr[0])  # (z_axis, y_axis, x_axis)
    dens_reorder = np.transpose(density, reorder)  # now shape (nz, ny, nx)
    # Flatten in C-order (z major, then y, then x)
    flat = dens_reorder.ravel(order='C')

    # Write file
    with open(filename, 'w') as f:
        # Two comment lines
        f.write(f"{comment_lines[0]}\n")
        f.write(f"{comment_lines[1]}\n")

        # Third line: number of atoms, origin (origin provided in Angstroms)
        # convention: integer natoms (can be negative in some variants) -> we use positive natoms
        f.write(f"{N:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")

        # Grid specification lines:
        # Each line: number_of_voxels  vx  vy  vz
        # We'll assume axes aligned with Cartesian axes, so vectors are step along axis
        # x-axis: nx voxels, vector (dx, 0, 0)
        f.write(f"{nx:5d}{dx:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        # y-axis: ny voxels, vector (0, dy, 0)
        f.write(f"{ny:5d}{0.0:12.6f}{dy:12.6f}{0.0:12.6f}\n")
        # z-axis: nz voxels, vector (0, 0, dz)
        f.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{dz:12.6f}\n")

        # Atom lines: atomic_number, nuclear_charge (we put 0.0 for valence count placeholder), and coordinates x y z
        # Common convention: second value is "charge" or effective core charge; we put 0.0 if unknown.
        for Z, coord in zip(atomic_numbers, nuclear_coords):
            f.write(f"{Z:5d}{0.000000:12.6f}{coord[0]:12.6f}{coord[1]:12.6f}{coord[2]:12.6f}\n")

        # Now write density values: 6 values per line, format %13.5e (common in cube files)
        vals_per_line = 6
        fmt = "{:13.5e}"
        for i in range(0, flat.size, vals_per_line):
            chunk = flat[i:i+vals_per_line]
            line = "".join(fmt.format(v) for v in chunk)
            f.write(line + "\n")

    # done
    return None

def add_gaussian(rho, centre, probe_coords):
    a = 1
    probe_coords_r = a*torch.FloatTensor([torch.norm(probe_coord-centre) for probe_coord in probe_coords])
    func_eval = 2*math.sqrt(a/math.pi) * exponential_func(probe_coords_r,1)
    return rho + func_eval

def exponential_func(r,cutoff):
    density = torch.where(r<cutoff, torch.exp(-r), 0)
    return density
#main_from_cube()
main_from_density_pt()