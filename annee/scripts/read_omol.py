import torch
import signal
import multiprocessing as mp
from functools import partial
from rdkit.Chem import MolToSmiles
from xyz2mol import xyz2mol
from fairchem.core.datasets import AseDBDataset
from pathlib import Path

# ============================================================
# 1. Load dataset
# ============================================================

dataset_path = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/datasets/OMol25/train_4M"
dataset = AseDBDataset({"src": dataset_path})
out_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee")

# ============================================================
# 2. Timeout-safe wrapper using multiprocessing (cross-platform)
# ============================================================

def run_xyz2mol_once(symbols, coords, charge):
    """Run xyz2mol for one molecule (simple isolated call)."""
    return xyz2mol(symbols, coords=coords, charge=charge)


def safe_xyz2mol(symbols, coords, charge, timeout=0.05):
    """Run xyz2mol safely with timeout protection."""
    with mp.get_context("spawn").Pool(1) as pool:
        res = pool.apply_async(run_xyz2mol_once, (symbols, coords, charge))
        try:
            return res.get(timeout=timeout)
        except mp.TimeoutError:
            pool.terminate()
            raise TimeoutError("xyz2mol timed out")


# ============================================================
# 3. Worker function for each dataset index
# ============================================================

def process_index(i):
    """Processes one ASE structure → SMILES list. Returns tuple (i, smiles_list or error)."""
    try:
        atoms = dataset.get_atoms(i)
        atomic_nums = atoms.get_atomic_numbers().tolist()
        coords = atoms.get_positions().tolist()
        charge = atoms.info.get("charge", 0)

        # Run xyz2mol with timeout
        mol_list = safe_xyz2mol(atomic_nums, coords, charge, timeout=0.05)
        if mol_list is None:
            return (i, None, "timeout")

        # Convert all molecules to SMILES
        smiles_list = [MolToSmiles(m, canonical=True) for m in mol_list if m is not None]
        return (i, smiles_list, None)

    except TimeoutError:
        return (i, None, "timeout")
    except ValueError as e:
        # xyz2mol connectivity errors
        return (i, None, "connectivity")
    except Exception as e:
        # Catch everything else to avoid process crashes
        return (i, None, f"other:{type(e).__name__}")


# ============================================================
# 4. Parallel processing loop
# ============================================================

def parallel_process_xyz2mol(num_samples=10000, nproc=None, chunksize=200):
    """
    Process a large ASE dataset in parallel.
    Skips molecules that fail xyz2mol conversion.
    """
    if nproc is None:
        nproc = max(1, mp.cpu_count() - 1)

    indices = range(num_samples)
    smiles_all = []
    timeout_errors = 0
    connectivity_errors = 0
    other_errors = 0

    with mp.get_context("spawn").Pool(processes=nproc) as pool:
        for idx, smiles_list, err in pool.imap_unordered(process_index, indices, chunksize):
            if err is None and smiles_list:
                smiles_all.append(smiles_list)
            elif err == "timeout":
                timeout_errors += 1
            elif err == "connectivity":
                connectivity_errors += 1
            else:
                other_errors += 1

            if idx % 1000 == 0:
                pct = round(100 * idx / num_samples, 2)
                print(f"{pct}% done ({idx}/{num_samples})", flush=True)
                print(f"Timeout errors: {timeout_errors}")
                print(f"Connectivity errors: {connectivity_errors}")
                print(f"Other errors: {other_errors}")
                print(f"Success rate: {round((len(smiles_all) / (idx + 1)) * 100, 2)}%\n")

    print("Processing complete.")
    print(f"✅ Total success: {len(smiles_all)} / {num_samples}")
    print(f"⏱️ Timeout errors: {timeout_errors}")
    print(f"🔗 Connectivity errors: {connectivity_errors}")
    print(f"⚠️ Other errors: {other_errors}")

    return smiles_all


# ============================================================
# 5. Run main (HPC-safe entry point)
# ============================================================

if __name__ == "__main__":
    smiles = parallel_process_xyz2mol(num_samples=3986750, nproc=64, chunksize=250)
    torch.save(smiles, "smiles.pt")
    print("Saved smiles.pt ✅")


