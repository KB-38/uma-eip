#!/usr/bin/env python3
"""
Extract DFT TS geometries and compare with MLP TS guesses.

Handles two types of DFT TS references:
  1. Gaussian .log output files — extract final optimized geometry
  2. .xyz files (converted from .gjf) — read directly

For comparison, computes RMSD after optimal alignment (Kabsch algorithm).
"""

import os
import sys
import numpy as np

# 体系目录(下面 PAIRS 里各子目录的父目录), 可用 EIP_BASE 环境变量覆盖。
# PAIRS 是当年 Co-催化项目的一组示例, 换体系时按同样格式改这里即可。
BASE = os.environ.get("EIP_BASE", os.getcwd())

# Define all complete pairs with their DFT TS references
PAIRS = [
    # (pair_dir, reactant_xyz, product_xyz, dft_ts_file, dft_ts_type, label)
    ("Ph/R", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Ph_R"),
    ("Bu/R", "A2.xyz", "A3.xyz", "TSA2-3.xyz", "xyz", "Bu_R"),
    ("Bu/S", "A2.xyz", "A3.xyz", "TSA2-3.xyz", "xyz", "Bu_S"),
    ("Me/R", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Me_R"),
    ("Me/S", "A2.xyz", "A3.xyz", "TSA2-3.log", "gaussian_log", "Me_S"),
    ("Ph_PhCl/oS", "2.xyz", "3.xyz", "TS2-3.log", "gaussian_log", "PhPhCl_oS"),
    ("Ph_PhCl/oR", "2-R.xyz", "3-R.xyz", "TS2-3.log", "gaussian_log", "PhPhCl_oR"),
]


def parse_xyz(xyz_path):
    """Parse an XYZ file. Returns (elements, coords_angstrom, charge, spin)."""
    with open(xyz_path, 'r') as f:
        lines = f.readlines()
    natoms = int(lines[0].strip())
    comment = lines[1].strip()
    charge = 0
    spin = 1
    if 'charge=' in comment.lower():
        import re
        cm = re.search(r'charge[=\s]+(-?\d+)', comment, re.IGNORECASE)
        if cm:
            charge = int(cm.group(1))
        sm = re.search(r'spin[=\s]+(\d+)', comment, re.IGNORECASE)
        if sm:
            spin = int(sm.group(1))

    elements = []
    coords = []
    for i in range(natoms):
        parts = lines[2 + i].split()
        elements.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    return elements, np.array(coords), charge, spin


def extract_gaussian_final_geometry(log_path):
    """
    Extract the final optimized geometry from a Gaussian .log file.

    Gaussian prints geometry blocks like:
      Center     Atomic      Atomic             Coordinates (Angstroms)
      Number     Number       Type             X           Y           Z
      ---------------------------------------------------------------------
         1          1           0        2.389656   -1.912081    0.070704
         ...

    We find the LAST such block and extract all atoms.
    """
    with open(log_path, 'r') as f:
        lines = f.readlines()

    # Find all line numbers with "Coordinates (Angstroms)"
    header_indices = []
    for i, line in enumerate(lines):
        if 'Coordinates (Angstroms)' in line:
            header_indices.append(i)

    if not header_indices:
        print(f"  WARNING: No 'Coordinates (Angstroms)' blocks found in {log_path}")
        return None, None

    # Use the last block
    start = header_indices[-1]
    # Skip header lines: "Center ...", "Number ...", "----..."
    # Find the dashed line
    dash_idx = None
    for j in range(start, min(start + 5, len(lines))):
        if lines[j].strip().startswith('----'):
            dash_idx = j
            break
    if dash_idx is None:
        dash_idx = start + 2

    elements_map = {
        1: 'H', 6: 'C', 7: 'N', 8: 'O', 15: 'P', 16: 'S', 17: 'Cl',
        27: 'Co', 26: 'Fe', 28: 'Ni', 29: 'Cu', 35: 'Br', 53: 'I',
        9: 'F', 14: 'Si', 5: 'B', 44: 'Ru', 45: 'Rh', 46: 'Pd',
        77: 'Ir', 78: 'Pt',
    }

    elements = []
    coords = []
    for line in lines[dash_idx + 1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith('----'):
            break
        parts = stripped.split()
        if len(parts) >= 6:
            try:
                center = int(parts[0])
                atomic_num = int(parts[1])
                elem = elements_map.get(atomic_num, f'X{atomic_num}')
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
                elements.append(elem)
                coords.append([x, y, z])
            except (ValueError, IndexError):
                continue

    if not elements:
        print(f"  WARNING: Could not extract atoms from last geometry block in {log_path}")
        return None, None

    return elements, np.array(coords)


def kabsch_rmsd(P, Q):
    """
    Compute RMSD between two point sets after optimal alignment.
    P, Q: (N, 3) numpy arrays.
    """
    # Center both point sets
    P_centroid = P.mean(axis=0)
    Q_centroid = Q.mean(axis=0)
    P_centered = P - P_centroid
    Q_centered = Q - Q_centroid

    # Covariance matrix
    H = P_centered.T @ Q_centered

    # SVD
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return float('inf')

    # Rotation matrix
    R = Vt.T @ U.T

    # Ensure proper rotation (det = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Apply rotation
    P_aligned = P_centered @ R.T
    Q_aligned = Q_centered  # renamed for clarity (centered = aligned to origin)

    diff = P_aligned - Q_aligned
    rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    return rmsd


def compare_structures(dft_elements, dft_coords, mlp_elements, mlp_coords):
    """Compare two structures. Returns RMSD and max displacement."""
    if dft_elements != mlp_elements:
        # Check if they're the same set but different order
        print(f"    WARNING: Element mismatch! DFT has {len(dft_elements)} atoms, MLP has {len(mlp_elements)} atoms")
        # Try to compare anyway if same number of atoms
        if len(dft_elements) != len(mlp_coords):
            return None

    rmsd = kabsch_rmsd(dft_coords, mlp_coords)
    # Per-atom displacement
    n = len(dft_coords)
    P_centroid = dft_coords.mean(axis=0)
    Q_centroid = mlp_coords.mean(axis=0)
    H = (dft_coords - P_centroid).T @ (mlp_coords - Q_centroid)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    P_aligned = (dft_coords - P_centroid) @ R.T
    displacements = np.sqrt(np.sum((P_aligned - (mlp_coords - Q_centroid))**2, axis=1))
    max_disp = np.max(displacements)
    return rmsd, max_disp


def main():
    print("=" * 70)
    print("  COMPARING DFT TS vs MLP TS GUESSES")
    print("=" * 70)

    results = []

    for pair_dir, r_xyz, p_xyz, ts_file, ts_type, label in PAIRS:
        ref_path = os.path.join(BASE, pair_dir, ts_file)
        if not os.path.exists(ref_path):
            print(f"\n[{label}] SKIP: DFT TS file not found: {ref_path}")
            continue

        print(f"\n{'='*70}")
        print(f"  {label} ({pair_dir})")
        print(f"  DFT TS: {ts_file} ({ts_type})")
        print(f"{'='*70}")

        # Load DFT TS reference
        if ts_type == 'xyz':
            dft_elements, dft_coords, _, _ = parse_xyz(ref_path)
        elif ts_type == 'gaussian_log':
            dft_elements, dft_coords = extract_gaussian_final_geometry(ref_path)
        else:
            print(f"  Unknown TS type: {ts_type}")
            continue

        if dft_elements is None:
            print(f"  FAILED to extract DFT TS geometry!")
            continue

        print(f"  DFT TS: {len(dft_elements)} atoms")

        # Find TS guess files
        def find_ts_guesses(base_dir, model):
            """Find TS guess XYZ files. Each model checks:
               - its own model_eip/ subdirectory
               - parent directory (only for UMA legacy job 61)"""
            found = []
            # Primary: model-specific subdirectory
            model_dir = os.path.join(base_dir, f"{model}_eip")
            if os.path.isdir(model_dir):
                for f in os.listdir(model_dir):
                    if f.startswith('ts_') and 'guess.xyz' in f:
                        found.append((os.path.join(model_dir, f),
                                      f"[{model}] {f}"))
            # Fallback: parent directory (for early UMA jobs submitted before
            # we created uma_eip/ subdirs; MACE never wrote to parent dir)
            if model == "uma":
                for f in os.listdir(base_dir):
                    if f.startswith('ts_') and 'guess.xyz' in f:
                        parent_path = os.path.join(base_dir, f)
                        # Skip if already found in model subdir
                        if parent_path not in [x[0] for x in found]:
                            found.append((parent_path, f"[{model}] {f}"))
            return found

        base_dir = os.path.join(BASE, pair_dir)

        # Compare UMA
        uma_ts_files = find_ts_guesses(base_dir, "uma")
        if uma_ts_files:
            for ts_path, ts_f in uma_ts_files:
                mlp_elements, mlp_coords, _, _ = parse_xyz(ts_path)
                result = compare_structures(dft_elements, dft_coords,
                                           mlp_elements, mlp_coords)
                if result:
                    rmsd, max_disp = result
                    print(f"  UMA  ({ts_f}): RMSD = {rmsd:.4f} Å, max disp = {max_disp:.4f} Å")
                    results.append((label, "UMA", rmsd, max_disp))
        else:
            print(f"  UMA:  No TS guess found yet (job still running?)")

        # Compare MACE
        mace_ts_files = find_ts_guesses(base_dir, "mace")
        if mace_ts_files:
            for ts_path, ts_f in mace_ts_files:
                mlp_elements, mlp_coords, _, _ = parse_xyz(ts_path)
                result = compare_structures(dft_elements, dft_coords,
                                           mlp_elements, mlp_coords)
                if result:
                    rmsd, max_disp = result
                    print(f"  MACE ({ts_f}): RMSD = {rmsd:.4f} Å, max disp = {max_disp:.4f} Å")
                    results.append((label, "MACE", rmsd, max_disp))
        else:
            print(f"  MACE: No TS guess found yet (job still running?)")

    # Summary
    print("\n" + "=" * 70)
    print("  SUMMARY: RMSD (Å) between MLP TS guess and DFT TS")
    print("=" * 70)
    if results:
        print(f"  {'Label':<15s} {'Model':<6s} {'RMSD (Å)':<12s} {'Max Disp (Å)':<14s}")
        print(f"  {'-'*15} {'-'*6} {'-'*12} {'-'*14}")
        for label, model, rmsd, max_disp in results:
            print(f"  {label:<15s} {model:<6s} {rmsd:<12.4f} {max_disp:<14.4f}")
    else:
        print("  No results yet — jobs still running.")

    return results


if __name__ == "__main__":
    main()
