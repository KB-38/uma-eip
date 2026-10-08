#!/usr/bin/env python3
"""
Convert Gaussian .gjf files to XYZ format for use with iEIP-MLP.

Usage:
  python3 gjf2xyz.py input.gjf -o output.xyz
  python3 gjf2xyz.py input.gjf           (writes to input.xyz)

The XYZ comment line includes charge and spin multiplicity
extracted from the charge/spin line in the Gaussian input.

Handles both 4-field (element x y z) and 5-field
(element isotope x y z) coordinate formats.
"""

import sys
import os
import re


def gjf_to_xyz(gjf_path, xyz_path=None):
    """Convert Gaussian .gjf to .xyz format."""
    if xyz_path is None:
        xyz_path = gjf_path.replace('.gjf', '.xyz')
        if xyz_path == gjf_path:
            xyz_path = gjf_path + '.xyz'

    with open(gjf_path, 'r') as f:
        lines = f.readlines()

    elements = []
    coords = []
    charge = 0
    mult = 1
    in_coord = False

    for line in lines:
        stripped = line.strip()

        # Skip Gaussian header lines
        if stripped.startswith('%') or stripped.startswith('#'):
            continue

        # Skip the title line
        if stripped.startswith('Title') or stripped == '':
            continue

        # Look for charge/spin line (two integers on a line by themselves)
        parts = stripped.split()
        if len(parts) == 2 and not in_coord:
            try:
                c = int(parts[0])
                m = int(parts[1])
                charge = c
                mult = m
                in_coord = True
                continue
            except ValueError:
                pass

        if in_coord:
            parts = stripped.split()
            if len(parts) >= 4:
                elem = parts[0]
                # Validate element: should start with a letter
                if not elem[0].isalpha():
                    continue
                # Check if there's an isotope field (5 fields)
                if len(parts) == 5:
                    # element isotope x y z
                    try:
                        coords.append([float(x) for x in parts[2:5]])
                        elements.append(elem)
                    except ValueError:
                        continue
                elif len(parts) >= 4:
                    # Try: element x y z
                    try:
                        coords.append([float(x) for x in parts[1:4]])
                        elements.append(elem)
                    except ValueError:
                        continue

    natoms = len(elements)
    if natoms == 0:
        print(f"ERROR: No atoms found in {gjf_path}")
        return None

    with open(xyz_path, 'w') as f:
        f.write('%d\n' % natoms)
        f.write('charge=%d spin=%d  converted from %s\n' %
                (charge, mult, os.path.basename(gjf_path)))
        for i in range(natoms):
            f.write('%-3s  %16.10f  %16.10f  %16.10f\n' %
                    (elements[i], coords[i][0], coords[i][1], coords[i][2]))

    print('Converted %s → %s' % (gjf_path, xyz_path))
    print('  Atoms: %d, Charge: %d, Spin multiplicity: %d' %
          (natoms, charge, mult))
    return xyz_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Convert Gaussian .gjf to XYZ format for iEIP-MLP')
    parser.add_argument('input', help='Gaussian input file (.gjf)')
    parser.add_argument('-o', '--output', help='Output XYZ file', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print('ERROR: File not found: %s' % args.input)
        sys.exit(1)

    gjf_to_xyz(args.input, args.output)
