#!/usr/bin/env python3
"""
Convert ORCA .inp files to XYZ format for use with iEIP-MLP.

Usage:
  python3 inp2xyz.py input.inp -o output.xyz
  python3 inp2xyz.py input.inp           (writes to input.xyz)

The XYZ comment line includes charge and spin multiplicity
extracted from the * xyz line in the ORCA input.
"""

import sys
import os
import re


def inp_to_xyz(inp_path, xyz_path=None):
    """Convert ORCA .inp to .xyz format."""
    if xyz_path is None:
        xyz_path = inp_path.replace('.inp', '.xyz')
        if xyz_path == inp_path:
            xyz_path = inp_path + '.xyz'

    with open(inp_path, 'r') as f:
        lines = f.readlines()

    # Parse
    elements = []
    coords = []
    charge = 0
    mult = 1
    in_coord = False

    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith('* xyz') or stripped.lower().startswith('*xyz'):
            parts = stripped.split()
            if len(parts) >= 4:
                try:
                    charge = int(parts[2])
                    mult = int(parts[3])
                except (ValueError, IndexError):
                    pass
            in_coord = True
            continue
        if in_coord:
            if stripped == '*' or stripped.startswith('*'):
                # Check if it's the closing *
                if len(stripped.split()) == 1 and stripped == '*':
                    break
            parts = stripped.split()
            if len(parts) >= 4:
                elements.append(parts[0])
                try:
                    coords.append([float(x) for x in parts[1:4]])
                except ValueError:
                    continue

    natoms = len(elements)
    with open(xyz_path, 'w') as f:
        f.write('%d\n' % natoms)
        f.write('charge=%d spin=%d  converted from %s\n' %
                (charge, mult, os.path.basename(inp_path)))
        for i in range(natoms):
            f.write('%-3s  %16.10f  %16.10f  %16.10f\n' %
                    (elements[i], coords[i][0], coords[i][1], coords[i][2]))

    print('Converted %s → %s' % (inp_path, xyz_path))
    print('  Atoms: %d, Charge: %d, Spin multiplicity: %d' %
          (natoms, charge, mult))
    return xyz_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Convert ORCA .inp to XYZ format for iEIP-MLP')
    parser.add_argument('input', help='ORCA input file (.inp)')
    parser.add_argument('-o', '--output', help='Output XYZ file', default=None)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print('ERROR: File not found: %s' % args.input)
        sys.exit(1)

    inp_to_xyz(args.input, args.output)
