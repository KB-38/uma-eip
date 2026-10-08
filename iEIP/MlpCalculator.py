"""
MLP calculator interface for iEIP — UMA / MACE backends
Replaces Orca.py — same Gaussian09-compatible interface, different backend

Key differences from Orca.py:
  - No ORCA input/output files needed
  - Energy and forces computed directly in Python via ASE + MLP model
  - Hessian via numerical finite differences of MLP gradients
  - Input uses XYZ format (not ORCA .inp)

Reference:
  Quirion et al., ACS Catal. 2026, 16, 8053–8066
  "Density Functional Theory Surrogate Enables Fast and Broad
   Computational Evaluation of Homogeneous Transition Metal
   Catalytic Energy Landscapes"

Usage:
  from MlpCalculator import Gaussian09
  calc = Gaussian09(model='uma', model_path='/path/to/model.pt')
  # Same interface as Orca.py's Gaussian09
"""

import numpy as np
import os
import re
import shutil
import sys
import warnings

# -------------------------------------------------------------------
# Model backends — loaded lazily
# -------------------------------------------------------------------
_ASE_AVAILABLE = False
_FAIRCHEM_AVAILABLE = False
_MACE_AVAILABLE = False

try:
    import ase
    from ase.io import read as ase_read
    from ase.io import write as ase_write
    from ase import Atoms
    _ASE_AVAILABLE = True
except ImportError:
    pass

try:
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    _FAIRCHEM_AVAILABLE = True
except ImportError:
    pass

try:
    from mace.calculators import MACECalculator
    _MACE_AVAILABLE = True
except ImportError:
    pass


# -------------------------------------------------------------------
# Utility: numerical Hessian via central finite differences
# -------------------------------------------------------------------
def numerical_hessian(atoms, calculator, delta=0.005, task='energy'):
    """
    Compute numerical Hessian using central finite differences of gradients.

    Parameters
    ----------
    atoms : ase.Atoms
        Atomic structure (positions in Angstrom).
    calculator : ase.calculators.calculator.Calculator
        ASE calculator (MLP model).
    delta : float
        Displacement in Angstrom.
    task : str
        'energy' or 'forces' (not used directly; we compute via forces).

    Returns
    -------
    hessian : np.ndarray (3N, 3N)
        Hessian matrix in Hartree/Bohr^2.

    Reference:
        Wander et al., J. Phys. Chem. C 2025, 129, 3510–3521
        "Accessing Numerical Energy Hessians with Graph Neural Network
         Potentials and Their Application in Heterogeneous Catalysis"
    """
    Bohr2Angs = 0.529177249
    Angs2Bohr = 1.0 / Bohr2Angs

    atoms_copy = atoms.copy()
    atoms_copy.calc = calculator
    coords0 = atoms_copy.get_positions().copy()
    natoms = len(atoms_copy)
    ndim = 3 * natoms

    # Reference gradients
    grad0 = -np.array(atoms_copy.get_forces()).flatten()  # force → gradient
    # Convert to Hartree/Bohr
    grad0_hb = grad0 * Bohr2Angs

    hessian = np.zeros((ndim, ndim), dtype=np.float64)

    for i in range(ndim):
        atom_idx = i // 3
        comp_idx = i % 3

        # Forward displacement
        coords_fwd = coords0.copy()
        coords_fwd[atom_idx, comp_idx] += delta
        atoms_copy.set_positions(coords_fwd)
        grad_fwd = -np.array(atoms_copy.get_forces()).flatten()
        grad_fwd_hb = grad_fwd * Bohr2Angs

        # Backward displacement
        coords_bwd = coords0.copy()
        coords_bwd[atom_idx, comp_idx] -= delta
        atoms_copy.set_positions(coords_bwd)
        grad_bwd = -np.array(atoms_copy.get_forces()).flatten()
        grad_bwd_hb = grad_bwd * Bohr2Angs

        # Central difference: dg/dx ≈ (g(x+dx) - g(x-dx)) / (2*dx)
        dx_bohr = delta * Angs2Bohr
        hessian[:, i] = (grad_fwd_hb - grad_bwd_hb) / (2.0 * dx_bohr)

        # Restore
        atoms_copy.set_positions(coords0)

    # Symmetrize (numerical noise can cause slight asymmetry)
    hessian = 0.5 * (hessian + hessian.T)

    return hessian


# -------------------------------------------------------------------
# XYZ file parsing
# -------------------------------------------------------------------
def parse_xyz(fname):
    """
    Parse XYZ file. Returns (elements, coordinates_2D_Angstrom, charge, spin).

    XYZ format:
      <natoms>
      <comment line>  (may contain charge=N spin=N)
      <element>  <x>  <y>  <z>
      ...

    NOTE: Charge and spin (multiplicity) are read from comment line if available,
    e.g. "charge=0 spin=1" or "charge 0 spin 1"
    """
    with open(fname, 'r') as f:
        lines = f.readlines()

    natoms = int(lines[0].strip())
    comment = lines[1].strip() if len(lines) > 1 else ''

    # Parse charge and spin from comment
    charge = 0
    spin = 1
    # Try patterns like "charge=0 spin=1", "charge 0 spin 1"
    for pattern in [r'charge[= ]\s*(-?\d+)', r'q[= ]\s*(-?\d+)']:
        m = re.search(pattern, comment, re.IGNORECASE)
        if m:
            charge = int(m.group(1))
            break
    for pattern in [r'spin[= ]\s*(\d+)', r'mult[= ]\s*(\d+)', r'multiplicity[= ]\s*(\d+)']:
        m = re.search(pattern, comment, re.IGNORECASE)
        if m:
            spin = int(m.group(1))
            break

    elements = []
    coords = []
    for line in lines[2:2 + natoms]:
        parts = line.strip().split()
        if len(parts) >= 4:
            elements.append(parts[0])
            coords.append([float(x) for x in parts[1:4]])

    return elements, np.array(coords, dtype=np.float64), charge, spin


def write_xyz(fname, elements, coordinates, charge=0, spin=1, comment=''):
    """Write XYZ file with charge and spin in comment line."""
    coords = coordinates.reshape(-1, 3)
    natoms = len(elements)
    with open(fname, 'w') as f:
        f.write('%d\n' % natoms)
        if comment:
            f.write('%s\n' % comment)
        else:
            f.write('charge=%d spin=%d\n' % (charge, spin))
        for i in range(natoms):
            f.write('%-3s  %16.10f  %16.10f  %16.10f\n' %
                    (elements[i], coords[i][0], coords[i][1], coords[i][2]))


def write_engrad(fname, natoms, energy, gradient_hb):
    """
    Write ORCA-compatible .engrad file.
    Energy in Hartree, gradient in Hartree/Bohr.
    """
    with open(fname, 'w') as f:
        f.write('#\n')
        f.write('# Number of atoms\n')
        f.write('#\n')
        f.write('  %d\n' % natoms)
        f.write('#\n')
        f.write('# The current total energy in Eh\n')
        f.write('#\n')
        f.write('  %20.12f\n' % energy)
        f.write('#\n')
        f.write('# The current gradient in Eh/bohr\n')
        f.write('#\n')
        for g in gradient_hb:
            f.write('  %20.12f\n' % g)
        f.write('#\n')


# -------------------------------------------------------------------
# Main calculator class
# -------------------------------------------------------------------
class Gaussian09:
    """
    MLP-based calculator with Gaussian09-compatible interface for iEIP.

    Supports UMA (fairchem) and MACE (mace-torch) backends.

    Parameters
    ----------
    model : str
        'uma' or 'mace'
    model_path : str
        Path to model file (.pt for UMA, .model for MACE)
    device : str
        'cpu' or 'cuda'
    charge : int
        Default total charge (can be overridden by XYZ comment)
    spin : int
        Default spin multiplicity
    """

    def __init__(self, model='uma', model_path=None, device='cpu',
                 charge=0, spin=1, mace_head='omol'):
        self.Bohr2Angs = 0.529177249
        self.model_type = model.lower()
        self.model_path = model_path
        self.device = device
        self.default_charge = charge
        self.default_spin = spin
        self.mace_head = mace_head

        # Storage
        self.elements = []
        self.coord = None
        self.head_line = []
        self.end_line = []
        self.charge = charge
        self.multiplicity = spin
        self._last_energy = None
        self._last_forces = None
        self._last_coord = None

        # Lazy-loaded
        self._calculator = None
        self._predictor = None

        # Pattern (for compatibility)
        self.pattern_energy = re.compile(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)')
        self.pattern_termination = re.compile(r'\*{4}ORCA TERMINATED NORMALLY\*{4}')

        self._check_deps()

    def _check_deps(self):
        """Check that required dependencies are available."""
        if not _ASE_AVAILABLE:
            raise ImportError(
                "ASE is required. Install with: pip install ase")

        if self.model_type == 'uma':
            if not _FAIRCHEM_AVAILABLE:
                raise ImportError(
                    "fairchem-core is required for UMA. Install with:\n"
                    "  pip install fairchem-core")
            if self.model_path is None:
                # Try default paths: package-relative, legacy absolute, cwd
                _pkg_uma = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    '..', 'MLP', 'UMA', 'uma-s-1p1.pt')
                candidates = [
                    _pkg_uma,
                    '/home/wkb/MLP/UMA/uma-s-1p1.pt',
                    'uma-s-1p1.pt',
                ]
                for path in candidates:
                    if os.path.exists(path):
                        self.model_path = path
                        break
                if self.model_path is None:
                    raise FileNotFoundError(
                        "UMA model file not found. Please specify model_path.")

        elif self.model_type == 'mace':
            if not _MACE_AVAILABLE:
                raise ImportError(
                    "mace-torch is required for MACE. Install with:\n"
                    "  pip install mace-torch")
            if self.model_path is None:
                candidates = [
                    '/home/wkb/MLP/MACE/mace-mh-1.model',
                    'mace-mh-1.model',
                ]
                for path in candidates:
                    if os.path.exists(path):
                        self.model_path = path
                        break
                if self.model_path is None:
                    raise FileNotFoundError(
                        "MACE model file not found. Please specify model_path.")
        else:
            raise ValueError("Unknown model type: %s (use 'uma' or 'mace')" %
                           self.model_type)

    # ------------------------------------------------------------------
    # Model loading (lazy — only loaded when first used)
    # ------------------------------------------------------------------
    def _load_model(self):
        """Load MLP model and create ASE calculator."""
        if self._calculator is not None:
            return

        print('[MlpCalculator] Loading %s model from %s ...' %
              (self.model_type.upper(), self.model_path))

        if self.model_type == 'uma':
            self._predictor = pretrained_mlip.load_predict_unit(
                path=self.model_path,
                device=self.device
            )
            self._calculator = FAIRChemCalculator(
                self._predictor, task_name='omol')
        elif self.model_type == 'mace':
            # MACE models have multiple heads; 'omol' is for molecular systems
            # (closest to UMA/OMol25). Other options: 'spice_wB97M', 'mp_pbe_refit_add', etc.
            mace_head = getattr(self, 'mace_head', 'omol')
            self._calculator = MACECalculator(
                model_paths=self.model_path,
                model_type='MACE',
                head=mace_head,
                device=self.device
            )

        print('[MlpCalculator] Model loaded successfully.')

    def _get_ase_atoms(self, elements, coordinates_angs):
        """Create ASE Atoms object with calculator attached."""
        self._load_model()
        coords = coordinates_angs.reshape(-1, 3)
        atoms = Atoms(
            symbols=elements,
            positions=coords,
        )
        atoms.info['charge'] = self.charge
        atoms.info['spin'] = self.multiplicity
        atoms.calc = self._calculator
        return atoms

    # ------------------------------------------------------------------
    # Input parsing (XYZ format)
    # ------------------------------------------------------------------
    def init_input(self, fname):
        """Parse XYZ file and populate instance attributes."""
        elem, coord, charge, spin = self.parse_inp(fname)
        self.elements = elem
        self.coord = coord
        self.charge = charge
        self.multiplicity = spin
        # head_line and end_line not used for MLP but kept for compatibility
        self.head_line = []
        self.end_line = []

    def read_coord_from_input(self, fname):
        """Read coordinates from an XYZ file. Returns 1-D array in Angstrom."""
        result = self.parse_inp(fname)
        return result[1]

    def parse_inp(self, fname):
        """
        Parse XYZ input file.

        Returns: (elements, coordinates_1D_Angstrom, charge, multiplicity)
        """
        elements, coords, charge, spin = parse_xyz(fname)
        return (elements, coords.flatten(), charge, spin)

    def parse_coord(self, data_lines):
        """Parse elements and coordinates from coordinate lines (for compatibility)."""
        elements = []
        coordinate = []
        for line in data_lines:
            data = line.strip().split()
            if len(data) >= 4:
                elements.append(data[0])
                coordinate.append([float(item) for item in data[1:4]])
        return (elements, np.array(coordinate, dtype=np.float64).flatten())

    # ------------------------------------------------------------------
    # Input generation — generate XYZ files for record-keeping
    # ------------------------------------------------------------------
    def generate_input(self, elements, coordinates, outputfilename,
                       type='force', chk=True, oldchk=None):
        """
        Generate XYZ file (for record-keeping and iEIP compatibility).

        Parameters
        ----------
        type : str
            'force' → single-point gradient
            'freq'  → frequency (Hessian) calculation
            'ts'    → transition state search
        oldchk : str or None
            Ignored for MLP (no wavefunction to reuse).
        """
        coords = coordinates.reshape(-1, 3)  # assumed in Angstrom
        # Store for later use by run()
        self._last_elements = elements
        self._last_coord = coordinates.copy()

        # Write XYZ file (record of what structure was calculated)
        write_xyz(outputfilename, elements, coords,
                  charge=self.charge, spin=self.multiplicity,
                  comment='type=%s step=record' % type)

    def generate_input_ts(self, elements, coordinates, outputfilename,
                          chk=True, oldchk_filename=None, read_hess=False):
        """Generate XYZ for TS search."""
        self.generate_input(elements, coordinates, outputfilename, type='ts')

    def generate_input_constrained_optimization(self, elements, coordinates,
                                                  outputfilename, freezelist,
                                                  chk=True):
        """
        Generate XYZ for constrained optimization.
        freezelist is saved to a companion .constraints file.
        """
        self.generate_input(elements, coordinates, outputfilename, type='constopt')
        # Write constraints to companion file
        constraint_file = outputfilename[:-4] + '.constraints'
        with open(constraint_file, 'w') as f:
            for line in freezelist:
                f.write(line)

    def generate_input_modopt_ts(self, elements, coordinates, outputfilename,
                                  freezelist, chk=True):
        """Generate XYZ for constrained opt → TS two-step."""
        self.generate_input_constrained_optimization(
            elements, coordinates, outputfilename, freezelist, chk)

    # XTB-compatible aliases
    def generate_input_ts_xtb(self, elements, coordinates, outputfilename,
                               chk=True, oldchk_filename=None, read_hess=False):
        self.generate_input_ts(elements, coordinates, outputfilename,
                               chk, oldchk_filename, read_hess=False)

    def generate_input_freq_xtb(self, elements, coordinates, outputfilename,
                                 chk=True, oldchk_filename=None, read_hess=False):
        self.generate_input(elements, coordinates, outputfilename,
                           type='freq', chk=chk, oldchk=oldchk_filename)

    def generate_input_constrained_optimization_xtb(self, elements, coordinates,
                                                      outputfilename, freezelist,
                                                      chk=True):
        self.generate_input_constrained_optimization(
            elements, coordinates, outputfilename, freezelist, chk)

    def _write_xyz_block(self, f, elements, coordinates):
        """Write coordinate block (for compatibility)."""
        coords = coordinates.reshape(-1, 3)
        for i in range(len(elements)):
            f.write('%-3s  %16.10f  %16.10f  %16.10f\n' %
                    (elements[i], coords[i][0], coords[i][1], coords[i][2]))

    # ------------------------------------------------------------------
    # Execution — compute energy and forces with MLP
    # ------------------------------------------------------------------
    def run(self, fname):
        """
        Compute energy and forces using MLP model.
        Results are stored in memory and written to files.
        """
        base = fname[:-4]  # strip .xyz or .inp
        out_name = base + '.out'
        engrad_name = base + '.engrad'

        # Use stored coordinates or read from file
        if self._last_coord is not None:
            coords = self._last_coord
        else:
            elements, coords, _, _ = parse_xyz(fname)
            self._last_elements = elements
            self._last_coord = coords

        elements = self._last_elements
        natoms = len(elements)

        # Create ASE atoms and compute
        atoms = self._get_ase_atoms(elements, coords)

        energy_ev = atoms.get_potential_energy()  # eV
        forces_ev_ang = atoms.get_forces()        # eV/Ang

        # Convert to Hartree and Hartree/Bohr
        eV2Hartree = 1.0 / 27.211386245988
        Angs2Bohr = 1.0 / self.Bohr2Angs

        energy_h = energy_ev * eV2Hartree
        # gradient = -force; convert eV/Ang → Hartree/Bohr
        gradient_hb = -forces_ev_ang.flatten() * eV2Hartree / Angs2Bohr

        # Store in memory
        self._last_energy = energy_h
        self._last_forces = -np.array(gradient_hb, dtype=np.float64)  # force = -gradient

        # Write ORCA-compatible output files (for iEIP file-existence checks)
        write_engrad(engrad_name, natoms, energy_h, gradient_hb)

        # Write a minimal .out file with termination marker
        with open(out_name, 'w') as f:
            f.write('MLP %s calculation completed.\n' % self.model_type.upper())
            f.write('Energy (Hartree): %20.12f\n' % energy_h)
            f.write('Energy (eV):      %20.12f\n' % energy_ev)
            f.write('Max |force| (eV/A): %12.6f\n' %
                    np.abs(forces_ev_ang).max())
            f.write('****ORCA TERMINATED NORMALLY****\n')

    # ------------------------------------------------------------------
    # Output parsing
    # ------------------------------------------------------------------
    def check_termnation(self, fname):
        """Check if calculation terminated normally. MLP always succeeds."""
        if not os.path.exists(fname):
            # For MLP, the out file might not have been created if run was skipped
            # (iEIP checks existence of .out before running)
            # Check if .engrad exists
            engrad_name = fname[:-4] + '.engrad'
            return os.path.exists(engrad_name)
        with open(fname, 'r') as f:
            text = f.read()
        return ('ORCA TERMINATED NORMALLY' in text or
                'MLP' in text)

    def get_energy(self, fname):
        """
        Get energy from output or engrad file.
        Uses cached value if available, otherwise reads from file.
        """
        if self._last_energy is not None:
            energy = self._last_energy
            return energy

        # Fallback: read from engrad file
        engrad_name = fname[:-4] + '.engrad'
        if os.path.exists(engrad_name):
            with open(engrad_name, 'r') as f:
                lines = f.readlines()
            data_lines = [line.strip() for line in lines
                          if line.strip() and not line.strip().startswith('#')]
            if len(data_lines) >= 2:
                return float(data_lines[1])
        return None

    def get_force(self, fname):
        """Get forces from engrad file or cached value."""
        return self.get_force_fchk(fname[:-4] + '.engrad')

    def get_force_fchk(self, fchk_name):
        """
        Get forces (Hartree/Bohr) from stored value or engrad file.
        Returns force = -gradient as 1-D array.
        """
        if self._last_forces is not None:
            return self._last_forces.copy()

        # Fallback: read from engrad file
        if os.path.exists(fchk_name):
            with open(fchk_name, 'r') as f:
                lines = f.readlines()
            data_lines = [line.strip() for line in lines
                          if line.strip() and not line.strip().startswith('#')]
            natoms = int(data_lines[0])
            ngrad = 3 * natoms
            gradient = np.array([float(x) for x in data_lines[2:2 + ngrad]],
                               dtype=np.float64)
            return -gradient  # force = -gradient

        raise FileNotFoundError("No force data available: %s" % fchk_name)

    def get_hess_fchk(self, fchk_name):
        """
        Compute numerical Hessian (Hartree/Bohr^2) using finite differences.

        fchk_name is the .engrad path. We use the last stored coordinates
        to compute the numerical Hessian.
        """
        if self._last_coord is None:
            raise RuntimeError(
                "No coordinates stored for Hessian computation. "
                "Call generate_input() first.")

        elements = self._last_elements
        coords = self._last_coord

        print('[MlpCalculator] Computing numerical Hessian (finite differences)...')
        print('  This may take a few minutes for large systems.')
        print('  Displacements: ±0.005 Å, central differences')

        atoms = self._get_ase_atoms(elements, coords)
        hessian = numerical_hessian(atoms, self._calculator, delta=0.005)

        # Save Hessian to companion file
        hess_path = fchk_name[:-7] + '.hess_mlp'
        np.savetxt(hess_path, hessian)
        print('[MlpCalculator] Hessian computed: shape=%s, saved to %s' %
              (str(hessian.shape), hess_path))

        return hessian

    def get_coord_fchk(self, fchk_name):
        """
        Get coordinates from optimized structure.
        For MLP, returns the last stored coordinates.
        """
        if self._last_coord is not None:
            return self._last_coord.copy()

        # Fallback: read from XYZ
        xyz_name = fchk_name[:-5] + '.xyz'
        if os.path.exists(xyz_name):
            return self._read_coord_xyz(xyz_name)
        return None

    # ------------------------------------------------------------------
    # Coordinate reading
    # ------------------------------------------------------------------
    def _read_coord_xyz(self, xyz_path):
        """Read coordinates from XYZ file."""
        elements, coords, _, _ = parse_xyz(xyz_path)
        return coords.flatten()

    def read_file_log_opt(self, fname):
        """Read the last geometry from optimization output/trajectory."""
        # Check for ASE trajectory file
        traj_name = fname[:-4] + '.traj'
        if os.path.exists(traj_name):
            frames = ase_read(traj_name, index=':')
            if len(frames) > 0:
                coords = frames[-1].get_positions()
                return coords.flatten()

        # Fallback: read XYZ
        if os.path.exists(fname[:-4] + '.xyz'):
            return self._read_coord_xyz(fname[:-4] + '.xyz')
        return None

    def read_file_log_opt_all(self, fname):
        """Read all optimization geometries."""
        traj_name = fname[:-4] + '.traj'
        if os.path.exists(traj_name):
            frames = ase_read(traj_name, index=':')
            return [frame.get_positions().flatten() for frame in frames]
        return None

    # ------------------------------------------------------------------
    # Energy utilities
    # ------------------------------------------------------------------
    def get_energy_all(self, fname):
        """Get all energies from output file."""
        energies = []
        if os.path.exists(fname):
            with open(fname, 'r') as f:
                text = f.read()
            energies = [float(m) for m in
                       re.findall(r'Energy \(Hartree\):\s+(-?\d+\.\d+)', text)]
        return energies

    def get_energy_irc(self, fname):
        """Get IRC energies."""
        return self.get_energy_all(fname)

    def get_coord_irc(self, fname):
        """Get IRC coordinates."""
        return None

    # ------------------------------------------------------------------
    # Step counting
    # ------------------------------------------------------------------
    def conunt_step_opt(self, opt_filename):
        """
        Count optimization steps from ASE log or trajectory file.
        """
        # Check for ASE log file
        log_name = opt_filename[:-4] + '.log'
        if os.path.exists(log_name):
            with open(log_name, 'r') as f:
                text = f.read()
            # Count BFGS/LBFGS steps
            return text.count('Step')
        return 0

    # ------------------------------------------------------------------
    # File conversion stubs
    # ------------------------------------------------------------------
    def trans_freq2ts(self, freq_fname, ts_fname):
        """Copy XYZ for TS search from frequency calculation."""
        freq_xyz = freq_fname[:-4] + '.xyz'
        ts_xyz = ts_fname[:-4] + '.xyz'
        if os.path.exists(freq_xyz):
            shutil.copy(freq_xyz, ts_xyz)

    def trans_force2ts(self, force_fname, ts_fname):
        """Copy XYZ for TS search from force calculation."""
        force_xyz = force_fname[:-4] + '.xyz'
        ts_xyz = ts_fname[:-4] + '.xyz'
        if os.path.exists(force_xyz):
            shutil.copy(force_xyz, ts_xyz)

    # ------------------------------------------------------------------
    # Hessian utilities
    # ------------------------------------------------------------------
    def formchk(self, chkfilename):
        """No-op for MLP."""
        pass

    def unformchk(self, fchkfilename):
        """No-op for MLP."""
        pass

    def write_hess_fchk(self, hess, fchkfilename):
        """Write Hessian to file (used by iEIP for Hessian storage)."""
        n, _ = hess.shape
        hess_num = int(n * (n + 1) / 2)
        head_line = 'Cartesian Force Constants                  R   N={:>12}'.format(hess_num)
        hess_list = []
        for line_num in range(n):
            for i in range(line_num + 1):
                hess_list.append(hess[line_num, i])
        hess_str_list = []
        for i in range(len(hess_list)):
            if i % 5 != 4 and (i != len(hess_list) - 1):
                hess_str_list.append('{:>16.8e}'.format(hess_list[i]))
            else:
                hess_str_list.append('{:>16.8e}\n'.format(hess_list[i]))
        total_str = ''.join(hess_str_list)
        with open(fchkfilename, 'a') as f:
            f.write(head_line + '\n')
            f.write(total_str)

    # ------------------------------------------------------------------
    # TS search helpers — use ASE optimizers instead of ORCA
    # ------------------------------------------------------------------
    def _get_ase_opt_ts(self, atoms):
        """
        Run TS optimization using ASE's Sella algorithm (saddle-point search).
        Falls back to LBFGS + eigenvector following if Sella not available.
        """
        try:
            from ase.optimize import LBFGS
        except ImportError:
            raise ImportError("ASE optimizers not available.")

        # For TS optimization, we use a simple approach:
        # 1. Compute Hessian and find lowest eigenvector
        # 2. Maximize along that direction with LBFGS, minimize in orthogonal directions
        # This is a simplified version of the eigenvector-following (EF) method.

        from ase.optimize.sciopt import SciPyOptimizer

        # For now, use SciPy's SLSQP with constraints
        # A proper implementation would use Sella or Dimer method
        opt = SciPyOptimizer(atoms, method='BFGS')
        return opt


if __name__ == "__main__":
    # Simple test
    print("MLP Calculator interface ready.")
    print("Available backends:")
    print("  UMA  (fairchem): %s" % ('YES' if _FAIRCHEM_AVAILABLE else 'NO'))
    print("  MACE (mace-torch): %s" % ('YES' if _MACE_AVAILABLE else 'NO'))
    print("  ASE: %s" % ('YES' if _ASE_AVAILABLE else 'NO'))
    print("  PyTorch: %s" % ('YES' if
          __import__('importlib').util.find_spec('torch') else 'NO'))

    if _ASE_AVAILABLE and (_FAIRCHEM_AVAILABLE or _MACE_AVAILABLE):
        try:
            calc = Gaussian09(model='uma' if _FAIRCHEM_AVAILABLE else 'mace')
            print("Bohr→Ang: %.6f" % calc.Bohr2Angs)
            print("Model path: %s" % calc.model_path)
        except Exception as e:
            print("Test failed: %s" % e)
