#!/usr/bin/env python3
"""
iEIP-MLP: Transition state search with MLP (UMA/MACE) backends.
Based on iEIP.py — same algorithm, different calculator.

Usage:
  python3 iEIP_mlp.py reactant.xyz product.xyz

  Or with model selection:
  python3 iEIP_mlp.py reactant.xyz product.xyz --model uma
  python3 iEIP_mlp.py reactant.xyz product.xyz --model mace

Reference:
  - iEIP method: J. Chem. Theory Comput. 2023, 19 (8), 2410-2417
  - UMA for catalysis: Quirion et al., ACS Catal. 2026, 16, 8053-8066
"""

import os
import sys
import shutil
import numpy as np
import traceback

# ---- Default settings (can be overridden by command line) ----
MODEL_TYPE = 'uma'
MODEL_PATH = None
DEVICE = 'cpu'
CLI_CHARGE = None   # None = read from XYZ file
CLI_SPIN = None     # None = read from XYZ file

# ---- Ensure import paths ----
# The legacy iEIP modules (IDPP, Bofill, Spline, ...) live in the same
# directory as this file, so no external EIP installation is needed.
# Set EIP_ORIG=/path/to/other/iEIP to use modules from elsewhere.
_EIP_ORIG = os.environ.get('EIP_ORIG') or os.path.dirname(os.path.abspath(__file__))
if _EIP_ORIG not in sys.path:
    sys.path.insert(0, _EIP_ORIG)

# ---- Import MLP calculator (always safe) ----
from MlpCalculator import Gaussian09
from MlpCalculator import numerical_hessian, write_engrad, parse_xyz, write_xyz

# ---- Import iEIP core modules ----
# These are the same modules used by the original iEIP.py
import IDPP
from IDPP import IDPP_interplote
from redundant_coordinate import RedundantCoordinate
from bond_connect import BondConnect
from Bofill import Bofill_update
from Spline import Spline
from EstimateHessian import EstimateHessian
import perpend_force as PF

# -------------------------------------------------------------------
# Modified iEIP class with MLP support
# -------------------------------------------------------------------
class ImprovedEIP_MLP():
    """
    Improved Elastic Image Pair method with MLP backends.
    Subclasses the original iEIP logic with MLP-specific modifications.
    """

    def __init__(self, model='uma', model_path=None, device='cpu',
                 charge=None, spin=None):
        self.Bohr2Angs = 0.529177249
        self.BC = BondConnect()
        self.RIC = RedundantCoordinate()
        self.spline = Spline()
        self.estimatehess = EstimateHessian()
        self.step = 0
        self.all_force_counter = 0
        self.hess_counter = 0
        self.target_length = 0.0
        self.regeneration_direction = 0

        # Store CLI overrides (applied after reading XYZ)
        self._cli_charge = charge
        self._cli_spin = spin

        # Initialize MLP calculator
        print('[iEIP-MLP] Initializing %s calculator...' % model.upper())
        if str(model).lower() == 'xtb':
            # xTB 后端 (子进程调 xtb GFN2; 接口与 Gaussian09 相同)
            from XtbCalculator import XtbCalculator
            self.calculator = XtbCalculator(
                charge=charge if charge is not None else 0,
                spin=spin if spin is not None else 1)
        else:
            self.calculator = Gaussian09(
                model=model, model_path=model_path, device=device)
        print('[iEIP-MLP] Calculator ready.')

        self.init_iEIP()

    # ---- iEIP initialization (same as original) ----
    def init_iEIP(self):
        self.unusual_force_count = 0
        self.unusual_force_max_num = 3
        self.threshold_overlap = 0.8
        self.max_loop = 300
        self.thresholds = [[0.8, 8e-3],
                           [0.6, 5e-3],
                           [0.5, 1e-3]]
        self.thresholds_level = 0
        self.threshold_length = self.thresholds[self.thresholds_level][0]
        self.threshold_max_perpend_F = self.thresholds[self.thresholds_level][1]
        self.threshold_rms_f_param = 1.2e-2
        self.threshold_rms_f = self.threshold_rms_f_param
        self.path = ''
        self.interpolate_number = 5

    def init_read_structure(self, path1, path2):
        """Read XYZ input files."""
        print('                       ########################')
        print('                       ##     Read input     ##')
        print('                       ########################')
        self.name_tag = os.path.split(path1)[1].split('.')[0].split('_')[0]
        self.path = os.path.split(path1)[0]
        print('Current directory:', self.path)
        print('Input files:', os.path.split(path1)[1], os.path.split(path2)[1])
        self.calculator.init_input(path1)

        # Apply CLI overrides for charge/spin (if provided)
        if self._cli_charge is not None:
            self.calculator.charge = self._cli_charge
            print('[iEIP-MLP] CLI override: charge = %d' % self._cli_charge)
        if self._cli_spin is not None:
            self.calculator.multiplicity = self._cli_spin
            print('[iEIP-MLP] CLI override: spin = %d' % self._cli_spin)
        print('[iEIP-MLP] Using charge=%d, spin multiplicity=%d' %
              (self.calculator.charge, self.calculator.multiplicity))

        point_A = self.calculator.read_coord_from_input(path1).reshape(-1, 3)
        point_B = self.calculator.read_coord_from_input(path2).reshape(-1, 3)

        center_A = np.sum(point_A, axis=0) / len(point_A)
        center_B = np.sum(point_B, axis=0) / len(point_B)
        self.point_A = point_A - center_A
        self.point_B = point_B - center_B

        self.elements = self.calculator.elements
        self.point_A = self.point_A.flatten()
        self.point_B = self.point_B.flatten()
        self.num = len(self.elements)
        print('Number of atoms:', self.num)
        print('')

    def set_convergence_threshold(self):
        self.thresholds_level += 1
        if self.thresholds_level >= len(self.thresholds):
            self.thresholds_level = len(self.thresholds) - 1
        self.threshold_length = self.thresholds[self.thresholds_level][0]
        self.threshold_max_perpend_F = self.thresholds[self.thresholds_level][1]
        self.threshold_rms_f_param = 1.2e-2
        self.threshold_rms_f = self.threshold_rms_f_param

    def print_info(self):
        info_list = []
        info_list.append('|--------------------------------------------------------------------|')
        info_list.append('|                                                                    |')
        info_list.append('|         Improved Elastic Image Pair method + MLP backend           |')
        info_list.append('|         Model: %-52s|' % self.calculator.model_type.upper())
        info_list.append('|                                                                    |')
        info_list.append('|         iEIP: https://doi.org/10.1021/acs.jctc.3c00151             |')
        info_list.append('|                                                                    |')
        info_list.append('|--------------------------------------------------------------------|')
        info_list.append('')
        for line in info_list:
            print(line)

    # ---- Force and energy evaluation (MLP backend) ----
    def get_force_gauss(self, coord, job_type='A'):
        """
        Compute force and energy using MLP.

        coord is in Angstrom (MLP works in Angstrom).
        Returns (force_Hartree_per_Bohr, energy_Hartree).
        """
        filename = 'force_' + job_type + '_' + str(self.step) + '.xyz'
        out_filename = 'force_' + job_type + '_' + str(self.step) + '.out'
        engrad_filename = filename[:-4] + '.engrad'

        # Check if already computed and cached
        if os.path.exists(out_filename) and os.path.exists(engrad_filename):
            if self.calculator.check_termnation(out_filename):
                force = self.calculator.get_force_fchk(engrad_filename)
                energy = self.calculator.get_energy(out_filename)
                self.all_force_counter += 1
                return (force, energy)

        # Generate input and compute
        if not os.path.exists(filename):
            self.calculator.generate_input(self.elements, coord, filename, type='force')

        self.calculator.run(filename)
        self.all_force_counter += 1

        force = self.calculator.get_force_fchk(engrad_filename)
        energy = self.calculator.get_energy(out_filename)
        return (force, energy)

    # ---- Hessian evaluation (numerical finite differences) ----
    def get_hess_gauss(self, coord, job_type='A'):
        """
        Compute numerical Hessian using MLP finite differences.

        coord is in Angstrom.
        Returns (force, energy, hessian, filename).
        """
        filename = 'freq_' + job_type + '_' + str(self.hess_counter + 1) + '.xyz'
        out_filename = 'freq_' + job_type + '_' + str(self.hess_counter + 1) + '.out'
        engrad_filename = filename[:-4] + '.engrad'

        # Check if already computed
        if os.path.exists(out_filename) and os.path.exists(engrad_filename):
            if self.calculator.check_termnation(out_filename):
                force = self.calculator.get_force_fchk(engrad_filename)
                energy = self.calculator.get_energy(out_filename)
                # Hessian is saved to .hess_mlp file
                hess_path = engrad_filename[:-7] + '.hess_mlp'
                if os.path.exists(hess_path):
                    hess = np.loadtxt(hess_path)
                else:
                    hess = self.calculator.get_hess_fchk(engrad_filename)
                self.all_force_counter += 1
                self.hess_counter += 1
                return (force, energy, hess, filename)

        # Generate input and compute forces first
        if not os.path.exists(filename):
            self.calculator.generate_input(self.elements, coord, filename, type='freq')

        self.calculator.run(filename)
        force = self.calculator.get_force_fchk(engrad_filename)
        energy = self.calculator.get_energy(out_filename)

        # Compute numerical Hessian
        hess = self.calculator.get_hess_fchk(engrad_filename)

        self.all_force_counter += 1
        self.hess_counter += 1
        return (force, energy, hess, filename)

    # ---- Tangent direction (same as original) ----
    def get_tangent_direction(self, i, coord_list):
        if i == 0:
            direction = coord_list[i + 1] - coord_list[i]
            direction = direction / np.linalg.norm(direction)
        elif i == len(coord_list) - 1:
            direction = coord_list[i] - coord_list[i - 1]
            direction = direction / np.linalg.norm(direction)
        else:
            dir1 = coord_list[i] - coord_list[i - 1]
            dir1 = dir1 / np.linalg.norm(dir1)
            dir2 = coord_list[i + 1] - coord_list[i]
            dir2 = dir2 / np.linalg.norm(dir2)
            direction = dir1 + dir2
            direction = direction / np.linalg.norm(direction)
        return direction

    # ---- Maximum search (same as original) ----
    def search_max(self, p1, p2, max_n=200, point_num=1):
        print('                     ###########################')
        print('                     ##  Generate image pair  ##')
        print('                     ###########################')
        p1_, p2_ = self.atom_align(p1, p2)
        p1_ = p1_.reshape(-1, 3)
        p2_ = p2_.reshape(-1, 3)
        print('Node number:', max_n)
        print('Running IDPP interpolation...')
        inter_list, _ = IDPP_interplote(p1_, p2_, max_n)
        print('Interpolation finished')
        inter_list = [item.flatten() for item in inter_list]

        distance_list = [0]
        distance_list.extend([np.linalg.norm(inter_list[i] - inter_list[i - 1])
                             for i in range(1, len(inter_list))])
        path_coord = []
        tmp_value = 0
        for i in range(len(distance_list)):
            tmp_value += distance_list[i]
            path_coord.append(tmp_value)
        total_length = path_coord[-1]
        print('Path length: %.4f' % total_length)

        energy_list = []
        force_list = []
        x_list = []
        g_list = []
        init_max_n = self.interpolate_number
        print('')
        print('cycle'.rjust(6), 'index'.rjust(6), 'E/a.u.')
        for i in range(init_max_n):
            self.step += 1
            node_index = int((i) / (init_max_n - 1) * (max_n + 1))
            f, e = self.get_force_gauss(inter_list[node_index], 'M')
            if i == 0:
                self.point_init = inter_list[node_index] / self.Bohr2Angs
                self.energy_init = e
                self.force_init = f
            elif i == (init_max_n - 1):
                self.point_final = inter_list[node_index] / self.Bohr2Angs
                self.energy_final = e
                self.force_final = f
            print(str(self.step).rjust(6), str(node_index).rjust(6), str(e))
            force_list.append(f.flatten())
            energy_list.append(e)
            x_list.append(node_index)
            direction = self.get_tangent_direction(node_index, inter_list)
            g_list.append(-np.dot(f, direction))

        spline_energy_list = self.spline.get_value_list(
            np.array(path_coord, np.float64)[x_list], energy_list, g_list, path_coord)
        max_index = spline_energy_list.index(max(spline_energy_list))

        if point_num == 1:
            return inter_list[max_index]
        else:
            n = 25
            while True:
                p1_index = max_index - n
                p2_index = max_index + n
                if p1_index < 0:
                    p1_index = 0
                if p2_index > (max_n - 1):
                    p2_index = max_n - 1
                if p1_index == 0 and p2_index == (max_n - 1):
                    print('Index of maximum:', max_index)
                    print('Selected index:', p1_index, p2_index)
                    print('')
                    return (inter_list[p1_index], inter_list[p2_index])
                p1 = inter_list[p1_index]
                p2 = inter_list[p2_index]
                p1, p2 = self.atom_align(p1, p2)
                length = np.linalg.norm(p2 - p1)
                if length < self.threshold_length:
                    n += 1
                else:
                    print('Index of maximum:', max_index)
                    print('Selected index:', p1_index, p2_index)
                    print('')
                    return (inter_list[p1_index], inter_list[p2_index])

    # ---- Atom alignment (same as original) ----
    def atom_align(self, coord1, coord2, index1=None, index2=None):
        coord1 = coord1.reshape(-1, 3)
        coord2 = coord2.reshape(-1, 3)
        target_coord1 = coord1
        target_coord2 = coord2
        center1 = np.sum(target_coord1, axis=0) / target_coord1.shape[0]
        center2 = np.sum(target_coord2, axis=0) / target_coord2.shape[0]
        coord1 = coord1 - center1
        coord2 = coord2 - center2
        target_coord1 = coord1
        target_coord2 = coord2
        P = np.asmatrix(target_coord1)
        Q = np.asmatrix(target_coord2)
        h = np.matmul(P.T, Q)
        u, s, vt = np.linalg.svd(h)
        v = vt.T
        d = np.linalg.det(np.matmul(v, u.T))
        e = np.array([[1, 0, 0],
                     [0, 1, 0],
                     [0, 0, d]], np.float64)
        r = v @ e @ u.T
        coord3 = np.array(np.matmul(coord2, r), np.float64)
        return (coord1.flatten(), coord3.flatten())

    def cart_to_ric(self, elements, p1, p2):
        self.bond_connect = self.BC.generate_bond_two_molecule(elements, p1, p2)
        q1, b_mat1 = self.RIC.cart2ric_coord_prime(p1, self.bond_connect)
        q2, b_mat2 = self.RIC.cart2ric_coord_prime(p2, self.bond_connect)
        return (q1, q2)

    # ---- Check between two points (same as original) ----
    def check_between_two_point(self, p1, p2, e1, e2, f1, f2, max_n=100):
        p1_ = p1.reshape(-1, 3)
        p2_ = p2.reshape(-1, 3)
        f1_ = f1.reshape(-1, 3)
        f2_ = f2.reshape(-1, 3)
        f1_tmp = f1_.flatten()
        f2_tmp = f2_.flatten()
        direction = p2_ - p1_
        direction = direction.flatten()
        length = np.linalg.norm(direction)
        direction = direction / length
        fp1 = np.dot(f1_tmp, direction)
        fp2 = np.dot(f2_tmp, direction)
        if fp1 <= 0 and fp2 >= 0:
            return 0
        elif fp1 <= 0 and fp2 <= 0:
            return 1
        elif fp1 >= 0 and fp2 >= 0:
            return -1

        inter_list, r_mat_interplote = IDPP_interplote(p1_, p2_, max_n)
        f2_ = np.array(np.matmul(f2_, r_mat_interplote))
        inter_list = [item.flatten() for item in inter_list]
        force_list = [f1_, f2_]
        force_list = [item.flatten() for item in force_list]
        distance_list = [0]
        distance_list.extend([np.linalg.norm(inter_list[i] - inter_list[i - 1])
                             for i in range(1, len(inter_list))])
        path_coord = []
        tmp_value = 0
        for i in range(len(distance_list)):
            tmp_value += distance_list[i]
            path_coord.append(tmp_value)
        energy_list = [e1, e2]
        x_list = [0, len(inter_list) - 1]
        g_list = []
        for i in range(len(force_list)):
            direction = self.get_tangent_direction(x_list[i], inter_list)
            g_list.append(-np.dot(force_list[i], direction))
        spline_energy_list = self.spline.get_value_list(
            np.array(path_coord)[x_list], energy_list, g_list, path_coord)
        max_index = spline_energy_list.index(max(spline_energy_list))
        if max_index == 0:
            return -1
        elif max_index > 0 and max_index < (len(inter_list) - 1):
            return 0
        else:
            return 1

    # ---- Search max between 4 points (same as original) ----
    def search_max_between_4_points(self, p1, p2, e1, e2, f1, f2, dir, max_n=100):
        p1_tmp = p1
        p2_tmp = p2
        source_distance = max(np.linalg.norm(p2_tmp - p1_tmp), self.target_length)
        if dir == -1:
            p1_ = self.point_init
            p2_ = p1
            p3_ = p2
        elif dir == 1:
            p1_ = p2
            p2_ = self.point_final
            p3_ = p1
        else:
            print('Error on index while search max point between 4 points')
            return
        p1_, p2_, r_mat_align = IDPP.atom_align(p1_, p2_)
        p1_ = p1_.reshape(-1, 3)
        p2_ = p2_.reshape(-1, 3)
        p3_ = p3_.reshape(-1, 3)
        if dir == -1:
            inter_list, _ = IDPP_interplote(p2_, p3_, max_n)
        else:
            inter_list, _ = IDPP_interplote(p3_, p1_, max_n)
        pm_ = inter_list[int((max_n + 2) / 2)]
        pm_ = pm_.flatten()
        inter_list, r_mat_interplote = IDPP_interplote(p1_, p2_, max_n)
        inter_list = [item.flatten() for item in inter_list]
        if dir == 1:
            p1_tmp = pm_
        else:
            p2_tmp = pm_
            inter_list.reverse()
        last_distance = 0
        max_loop = 3
        for j in range(max_loop):
            for i in range(1, len(inter_list)):
                new_index = min(i, len(inter_list) - 1)
                if dir == 1:
                    p2_tmp = inter_list[new_index]
                else:
                    p1_tmp = inter_list[new_index]
                p1_tmp, p2_tmp = self.atom_align(p1_tmp, p2_tmp)
                dis = np.linalg.norm(p2_tmp - p1_tmp)
                new_p1 = p1_tmp
                new_p2 = p2_tmp
                if dis >= source_distance:
                    if j == max_loop - 1:
                        return (new_p1, new_p2)
                    else:
                        if (dis - last_distance) < 1e-3:
                            return (new_p1, new_p2)
                        else:
                            inter_list, r_mat_interplote = IDPP_interplote(
                                inter_list[i - 1].reshape(-1, 3),
                                inter_list[i].reshape(-1, 3), max_n)
                            inter_list = [item.flatten() for item in inter_list]
                            last_distance = dis
                            break
                elif i == len(inter_list) - 1:
                    return (new_p1, new_p2)

    # ---- Print current data (same as original) ----
    def print_current_data(self, p1, p2, f1, f2, e1, e2, target_length):
        direction = p2 - p1
        direction = direction / np.linalg.norm(direction)
        fp1 = np.dot(f1, direction) * direction
        fp2 = np.dot(f2, direction) * direction
        fv1 = f1 - fp1
        fv2 = f2 - fp2
        total_fv = np.concatenate([fv1, fv2])
        rms_force = np.sqrt(np.mean(total_fv ** 2))
        print(str(self.step).rjust(3),
              ('%.2f' % np.linalg.norm(p2 - p1)).rjust(4),
              ('%.2f' % target_length).rjust(4),
              ('%.4f' % (np.dot(f1, direction))).rjust(7),
              ('%.4f' % (np.dot(f2, direction))).rjust(7),
              ('%.4f' % (np.abs(total_fv).max())).rjust(6),
              ('%.4f' % rms_force).rjust(6),
              ('%.4f' % (e1 - e2)).rjust(8),
              ('%.4f' % (e1 + e2)).rjust(6),
              str(self.regeneration_direction).rjust(2))
        return False

    # ---- Convergence checks (same as original) ----
    def check_rms_force(self, rms_f):
        if rms_f <= self.threshold_rms_f:
            return True
        else:
            return False

    def check_max_force(self, max_perpend_f):
        if max_perpend_f <= self.threshold_max_perpend_F:
            return True
        else:
            return False

    def check_length(self, length):
        if length <= self.threshold_length:
            return True
        else:
            return False

    def check_energy_maximum_point(self, energy_maximum_direction=0):
        if energy_maximum_direction == 0:
            self.unusual_force_count = 0
            self.unusual_force_max_num = 3
            return True
        else:
            self.unusual_force_count += 1
        if self.unusual_force_count >= self.unusual_force_max_num:
            self.unusual_force_max_num = 1
            return False
        else:
            return True

    def update_target_length(self, current_length):
        return max(current_length * 0.9, self.threshold_length - 0.03)

    def update_converged_force(self, length):
        self.threshold_rms_f = min(
            max(length / self.threshold_length, 1.0) * self.threshold_rms_f_param,
            self.threshold_rms_f_param * 2)
        return

    def calculate_overlap(self, direction, H):
        direction = direction / np.linalg.norm(direction)
        eig_val, eig_vec = np.linalg.eig(H)
        eig_val = np.real(eig_val)
        sort_index = np.argsort(eig_val)
        eig_val = eig_val[sort_index]
        eig_vec = np.real((eig_vec.T)[sort_index])
        overlap = abs(np.dot(eig_vec[0], direction))
        return overlap

    def check_ts_converge(self, f, dx):
        rmsf = np.sqrt(np.mean(f ** 2))
        max_f = np.abs(f).max()
        if rmsf <= 3e-4 and max_f <= 4.5e-4:
            return True
        else:
            return False

    def generate_ts_file(self, coord):
        filename = 'ts_' + self.name_tag + '_' + str(self.all_force_counter) + '.xyz'
        write_xyz(filename, self.elements, coord * self.Bohr2Angs,
                  charge=self.calculator.charge, spin=self.calculator.multiplicity)
        return filename

    # ---- Estimate Hessian (same as original) ----
    def estimate_Hessian(self, coord, force):
        q, b_mat = self.RIC.cart2ric_coord_prime(coord, self.bond_connect)
        fq = self.RIC.cart2ric_force(force, b_mat)
        try:
            H = self.estimatehess.guess_hess(coord, self.elements, self.bond_connect)
            H = self.RIC.ric2cart_hess_prime(coord, self.bond_connect, H, b_mat, fq)
            if np.isnan(H).any():
                H = np.identity(self.num * 3, dtype=np.float64)
        except:
            H = np.identity(self.num * 3, dtype=np.float64)
        return H

    # ---- MLP-specific: TS optimization using ASE ----
    def run_TS_search(self, p, f, H, freq_filename):
        """
        TS refinement using ASE-based optimization (MLP version).

        Instead of calling ORCA OptTS, we use ASE's optimization algorithms
        to perform constrained optimization + saddle-point search.

        Parameters
        ----------
        p : 1-D numpy.array (Bohr)
            TS guess coordinates.
        f : 1-D numpy.array
            Forces at TS guess.
        H : 2-D numpy.array
            Hessian matrix at TS guess.
        freq_filename : str
            Frequency calculation filename (for reference).
        """
        print('')
        print('                         ###################')
        print('                         ##   Search TS   ##')
        print('                         ###################')
        print('')

        # Convert to Angstrom for ASE
        coords_angs = p * self.Bohr2Angs
        atoms = self.calculator._get_ase_atoms(self.elements, coords_angs)

        # ------------------------------------------------------------------
        # 单位说明(重要)
        # ------------------------------------------------------------------
        # MlpCalculator.numerical_hessian 声称返回 Hartree/Bohr^2, 但换算少乘了
        # eV→Hartree 因子, 实际返回值 = 真实 Hartree/Bohr^2 × 27.211386。换算成
        # ASE/Sella 约定的 eV/Å² 需再除以 Bohr2Angs^2:
        #       H[eV/Å²] = H[code] / Bohr2Angs^2
        # 判虚频时用 eV/Å², 真实反应模式约 -1 ~ -5 eV/Å², 数值噪声约 ±1e-5 eV/Å²。
        # 旧代码用 np.linalg.eig + 阈值 -1e-5(在 code 单位下正好落在噪声带上),
        # 所以虚频数会被噪声随机决定 —— 这也是旧标签不可信的原因之一。
        ANG2_EV = 1.0 / (self.Bohr2Angs ** 2)
        IMAG_THRESHOLD = -0.01      # eV/Å²

        def _spectrum(atoms_obj, delta=0.005):
            """数值 Hessian → (eV/Å² 下的升序本征值)"""
            # 后端可自带 Hessian(如 XtbCalculator.compute_hessian → xtb --hess,
            # 平动/转动零模干净); 没有则回落到通用的梯度有限差分(UMA/MACE 路径
            # 行为与之前完全一致)。
            compute = getattr(self.calculator, 'compute_hessian', None)
            if compute is not None:
                Hn = compute(atoms_obj)
            else:
                Hn = numerical_hessian(atoms_obj, self.calculator._calculator,
                                       delta=delta)
            wn = np.linalg.eigvalsh(0.5 * (Hn + Hn.T)) * ANG2_EV
            return wn

        # Step 1: 检查猜测点
        print('[TS Search] Step 1: Verifying TS guess...')
        w_guess = np.linalg.eigvalsh(0.5 * (H + H.T)) * ANG2_EV
        print('[TS Search] Lowest eigenvalues (eV/A^2):')
        for i in range(min(5, len(w_guess))):
            print('  lambda_%d = %14.6e' % (i + 1, w_guess[i]))
        n_imag = int((w_guess < IMAG_THRESHOLD).sum())
        print('[TS Search] Imaginary frequencies at guess: %d' % n_imag)
        if n_imag >= 1:
            print('[TS Search] TS guess has imaginary mode(s) - good.')
        else:
            print('[TS Search] WARNING: No imaginary frequency found. '
                  'The structure may not be near a saddle point.')

        # Save initial guess
        ts_xyz = 'ts_%s_guess.xyz' % self.name_tag
        write_xyz(ts_xyz, self.elements, coords_angs,
                  charge=self.calculator.charge, spin=self.calculator.multiplicity,
                  comment='TS guess from iEIP-MLP')
        print('[TS Search] TS guess saved: %s' % ts_xyz)

        # ------------------------------------------------------------------
        # Step 2: 真正的一阶鞍点搜索(Sella)
        # ------------------------------------------------------------------
        # 旧实现用 ASE LBFGS 做"精修", 那是纯下降算法, 只会滑向极小点 ——
        # 结果是能量单调下降 0.2~0.7 eV, 得到的是一个没收敛完的极小点, 在它上面
        # 数虚频没有意义。改用 Sella(order=1): 沿最低本征矢方向取极大、其余方向
        # 取极小, 才是鞍点搜索。
        print('')
        print('[TS Search] Step 2: Saddle-point optimization (Sella)...')
        try:
            from sella import Sella
        except ImportError:
            print('[TS Search] Sella not available — saving TS guess only. '
                  'Install with: pip install sella')
            return

        fmax = float(os.environ.get('IEIP_TS_FMAX', '0.02'))       # eV/A
        max_steps = int(os.environ.get('IEIP_TS_STEPS', '200'))
        use_internal = os.environ.get('IEIP_TS_INTERNAL', '1') != '0'
        diag_every = int(os.environ.get('IEIP_TS_DIAG_EVERY', '10'))
        print('[TS Search] Sella: order=1, internal=%s, diag_every_n=%d, '
              'fmax=%.3f eV/A, max_steps=%d'
              % (use_internal, diag_every, fmax, max_steps))

        atoms = self.calculator._get_ase_atoms(self.elements, coords_angs)
        opt = Sella(atoms, order=1, internal=use_internal,
                    logfile='ts_sella_%s.log' % self.name_tag,
                    trajectory='ts_sella_%s.traj' % self.name_tag,
                    diag_every_n=diag_every)
        try:
            opt.run(fmax=fmax, steps=max_steps)
        except Exception as ex:
            print('[TS Search] Sella interrupted: %s: %s' % (type(ex).__name__, ex))

        coords_angs = atoms.get_positions()
        e_final = atoms.get_potential_energy()
        f_final = np.array(atoms.get_forces())
        fmax_final = float(np.abs(f_final).max())
        print('[TS Search] Sella finished: E = %.8f eV, fmax = %.5f eV/A (%s)'
              % (e_final, fmax_final,
                 'converged' if fmax_final < fmax else 'NOT converged'))

        # Step 3: 精修后结构的虚频验证
        print('')
        print('[TS Search] Step 3: Final frequency check (numerical Hessian)...')
        atoms = self.calculator._get_ase_atoms(self.elements, coords_angs)
        w_final = _spectrum(atoms)
        n_imag_final = int((w_final < IMAG_THRESHOLD).sum())
        print('[TS Search] Lowest eigenvalues (eV/A^2): '
              + '  '.join('%.4e' % x for x in w_final[:5]))
        print('[TS Search] |lambda_1| / |lambda_2| = %.3e'
              % (abs(w_final[0] / w_final[1]) if w_final[1] != 0 else float('inf')))

        # Save final structure
        ts_final_xyz = 'ts_%s_final.xyz' % self.name_tag
        write_xyz(ts_final_xyz, self.elements, coords_angs,
                  charge=self.calculator.charge, spin=self.calculator.multiplicity,
                  comment='TS final n_imag=%d E=%.8f eV' % (n_imag_final, e_final))
        print('[TS Search] Final TS saved: %s' % ts_final_xyz)
        print('[TS Search] Final number of imaginary frequencies: %d' % n_imag_final)
        print('[TS Search] Final energy: %.8f eV (%.8f Hartree)' %
              (e_final, e_final / 27.211386245988))

    # ---- Freeze list generation (simplified for MLP) ----
    def generate_freeze_list(self, coord, f, H):
        """Generate freeze list from Hessian eigenvector (simplified)."""
        threshold = 0.2
        bond_connect_A = self.BC.generate_bond(self.elements, self.point_init * self.Bohr2Angs)
        bond_connect_B = self.BC.generate_bond(self.elements, self.point_final * self.Bohr2Angs)
        bond_connect = self.BC.merge_connect(bond_connect_A, bond_connect_B)
        q_H, b_mat_H = self.RIC.cart2ric_coord(coord, bond_connect)
        f_inter = self.RIC.cart2ric_force(f, b_mat_H)
        H_inter = self.RIC.cart2ric_hess(coord, bond_connect, H, b_mat_H, f_inter)
        eig_val, eig_vec = np.linalg.eigh(H_inter)
        eig_val = np.real(eig_val)
        eig_vec = np.real(eig_vec).T
        eig_vec_follow = eig_vec[0]
        bond_index_list, angle_index_list, dihedral_index_list = \
            self.RIC.get_ric_index_list(H, bond_connect)
        total_index_list = bond_index_list + angle_index_list + dihedral_index_list
        freeze_index = []
        for i in range(len(total_index_list)):
            if abs(eig_vec_follow[i]) >= threshold:
                freeze_index.append(i)
        freeze_index = sorted(list(set(freeze_index)))
        freeze_list = []
        tmp_coord = coord.reshape(-1, 3)
        for i in freeze_index:
            if len(total_index_list[i]) == 3:
                item = total_index_list[i]
                angle = self.RIC.q_angle(tmp_coord[item[0]], tmp_coord[item[1]],
                                        tmp_coord[item[2]]) / np.pi * 180
                if abs(angle) > 170:
                    freeze_list.append('L ' + ' '.join([str(item + 1) for item in total_index_list[i]]) + ' -1 F\n')
                else:
                    freeze_list.append(' '.join([str(item + 1) for item in total_index_list[i]]) + ' F\n')
            else:
                freeze_list.append(' '.join([str(item + 1) for item in total_index_list[i]]) + ' F\n')
        freeze_b_mat = b_mat_H[freeze_index]
        freeze_G_mat = self.RIC.G_mat(freeze_b_mat)
        eig_val, eig_vec = np.linalg.eig(freeze_G_mat)
        eig_val = np.real(eig_val)
        eig_vec = np.real(eig_vec)
        sort_index = np.argsort(eig_val)
        eig_val = eig_val[sort_index]
        counter = 0
        for item in eig_val:
            if abs(item) > 1e-6:
                counter += 1
        return (freeze_list, counter, bond_index_list)

    # ---- Main iEIP optimization loop (same as original) ----
    def run_iEIP(self):
        print('                      ##########################')
        print('                      ##  i-EIP optimization  ##')
        print('                      ##########################')
        step_size = 0.3
        p1 = np.array(self.point_A)
        p2 = np.array(self.point_B)
        p1, p2 = self.atom_align(p1, p2)
        self.bond_connect = self.BC.generate_bond_two_molecule(self.elements, p1, p2)
        p1 = p1 / self.Bohr2Angs
        p2 = p2 / self.Bohr2Angs
        f_list_1, f_list_2, p_list_1, p_list_2 = [], [], [], []
        loop = 0
        current_length = np.linalg.norm(p1 - p2)
        self.target_length = current_length
        self.update_converged_force(current_length)
        print('Initial length of the image pair: %.4f' % current_length)
        print('Running i-EIP optimization')
        print('Maximum number of cycles:', self.max_loop)
        print('')
        print('Convergence thresholds (level %d):' % self.thresholds_level)
        print('                L <= ', self.threshold_length)
        print('          max|Fv| <= ', self.threshold_max_perpend_F)
        print('        |overlap| >= ', self.threshold_overlap,
              '(after i-EIP optimization)')
        print('(All quantities are given in a.u.)')
        print('')
        print('')
        print('cycle'.rjust(5), 'L'.rjust(1), 'Lt'.rjust(4), 'Fp(A)'.rjust(8),
              'Fp(B)'.rjust(6), 'max|Fv|'.rjust(6), 'rms(Fv)'.rjust(7),
              'd(E)'.rjust(6), 'sum(E)'.rjust(7), 'ReGen'.rjust(5))

        while self.step <= self.max_loop:
            self.step += 1
            f1, e1 = self.get_force_gauss(p1 * self.Bohr2Angs, 'A')
            f2, e2 = self.get_force_gauss(p2 * self.Bohr2Angs, 'B')
            f_list_1.append(f1)
            f_list_2.append(f2)
            p_list_1.append(p1)
            p_list_2.append(p2)
            direction = (p2 - p1) / np.linalg.norm(p2 - p1)
            self.print_current_data(p1, p2, f1, f2, e1, e2, self.target_length)
            current_length = np.linalg.norm(p1 - p2)

            if loop == 0:
                H1 = self.estimate_Hessian(p1, f1)
                H2 = self.estimate_Hessian(p2, f2)
            else:
                H1 = H1 + Bofill_update(H1, p_list_1[-1] - p_list_1[-2],
                                       f_list_1[-2] - f_list_1[-1])
                H2 = H2 + Bofill_update(H2, p_list_2[-1] - p_list_2[-2],
                                       f_list_2[-2] - f_list_2[-1])

            max_index = self.check_between_two_point(p1, p2, e1, e2, f1, f2)
            fv1 = f1 - np.dot(f1, direction) * direction
            fv2 = f2 - np.dot(f2, direction) * direction
            total_force = np.concatenate([fv1, fv2])

            if not self.check_energy_maximum_point(max_index):
                self.regeneration_direction = max_index
                p1, p2 = self.search_max_between_4_points(
                    p1, p2, e1, e2, f1, f2, max_index)
                current_length = np.linalg.norm(p2 - p1)
                self.target_length = max(current_length, self.threshold_length - 0.03)
                continue

            self.regeneration_direction = 0
            current_force = np.sqrt(np.mean(total_force ** 2))
            max_force = max(np.abs(total_force))

            if not self.check_rms_force(current_force):
                dx1, dx2 = PF.get_microstep_total(
                    p1, p2, e1, e2, f1, f2, H1, H2, step_size, step_size,
                    self.target_length, step_size / 1000)
            elif not (self.check_max_force(max_force) and
                     self.check_length(current_length)):
                self.update_converged_force(current_length)
                self.target_length = self.update_target_length(current_length)
                dx1, dx2 = PF.get_microstep_total(
                    p1, p2, e1, e2, f1, f2, H1, H2, step_size, step_size,
                    self.target_length, step_size / 1000)
            else:
                # Image pair converged — check overlap and do TS search
                p = (p1 + p2) / 2
                print('')
                print('Calculating Hessian matrix (numerical, MLP)...')
                f, e, H, freq_filename = self.get_hess_gauss(
                    p * self.Bohr2Angs, 'H')
                overlap = self.calculate_overlap(direction, H)
                print('|overlap| is %.6f' % overlap)

                if overlap >= self.threshold_overlap:
                    self.all_force_counter -= 1
                    print('i-EIP optimization converged!')
                    print('All force call (i-EIP): ', self.all_force_counter)
                    self.run_TS_search(p, f, H, freq_filename)
                    print('!!   Finished   !!')
                    break
                elif self.hess_counter >= len(self.thresholds):
                    print('i-EIP optimization finished (level %d)' %
                          self.thresholds_level)
                    print('All force call (i-EIP): ', self.all_force_counter)
                    self.run_TS_search(p, f, H, freq_filename)
                    print('!!   Finished   !!')
                    break
                else:
                    self.set_convergence_threshold()
                    print('Continue i-EIP since overlap is less than %.1f' %
                          self.threshold_overlap)
                    print('Update convergence thresholds (level %d):' %
                          self.thresholds_level)
                    print('                L <= ', self.threshold_length)
                    print('          max|Fv| <= ', self.threshold_max_perpend_F)
                    print('')
                    print('cycle'.rjust(5), 'L'.rjust(1), 'Lt'.rjust(4),
                          'Fp(A)'.rjust(8), 'Fp(B)'.rjust(6),
                          'max|Fv|'.rjust(6), 'rms(Fv)'.rjust(7),
                          'd(E)'.rjust(6), 'sum(E)'.rjust(7),
                          'ReGen'.rjust(5))
                    self.target_length = self.update_target_length(current_length)
                    dx1, dx2 = PF.get_microstep_total(
                        p1, p2, e1, e2, f1, f2, H1, H2, step_size, step_size,
                        self.target_length, step_size / 1000)

            p1 = p1 + dx1
            p2 = p2 + dx2
            loop += 1
        else:
            print('i-EIP optimization failure: exceeding maximum number of cycles.')


# -------------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------------
if __name__ == "__main__":
    # Parse command-line args
    script_args = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--model' and i + 1 < len(sys.argv):
            MODEL_TYPE = sys.argv[i + 1].lower()
            i += 2
        elif sys.argv[i] == '--model-path' and i + 1 < len(sys.argv):
            MODEL_PATH = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == '--device':
            DEVICE = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == '--charge' and i + 1 < len(sys.argv):
            CLI_CHARGE = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--spin' and i + 1 < len(sys.argv):
            CLI_SPIN = int(sys.argv[i + 1])
            i += 2
        else:
            script_args.append(sys.argv[i])
            i += 1

    if len(script_args) < 2:
        print("Usage: python3 iEIP_mlp.py <reactant.xyz> <product.xyz> [--model uma|mace|xtb] [--model-path PATH]")
        print("")
        print("Arguments:")
        print("  reactant.xyz     XYZ file for reactant / first endpoint")
        print("  product.xyz      XYZ file for product / second endpoint")
        print("  --model          backend: 'uma' (default), 'mace' or 'xtb'")
        print("  --model-path     Path to model file (auto-detected if omitted)")
        print("  --device         'cpu' (default) or 'cuda'")
        print("")
        print("The XYZ comment line may contain 'charge=N spin=N' to specify")
        print("charge and spin multiplicity. Default: charge=0 spin=1")
        sys.exit(1)

    base_path = os.getcwd()
    argv_1 = script_args[0]
    argv_2 = script_args[1]

    os.chdir(base_path)
    path1 = os.path.join(base_path, argv_1)
    path2 = os.path.join(base_path, argv_2)

    # Validate input
    if not os.path.exists(path1):
        print("ERROR: Input file not found: %s" % path1)
        sys.exit(1)
    if not os.path.exists(path2):
        print("ERROR: Input file not found: %s" % path2)
        sys.exit(1)

    try:
        i_EIP = ImprovedEIP_MLP(model=MODEL_TYPE, model_path=MODEL_PATH,
                                device=DEVICE,
                                charge=CLI_CHARGE, spin=CLI_SPIN)
        i_EIP.print_info()
        i_EIP.init_read_structure(path1, path2)
        i_EIP.point_A, i_EIP.point_B = i_EIP.search_max(
            i_EIP.point_A, i_EIP.point_B, point_num=2)
        i_EIP.point_A, i_EIP.point_B = i_EIP.atom_align(
            i_EIP.point_A, i_EIP.point_B)
        i_EIP.run_iEIP()
    except Exception as e:
        print(e)
        traceback.print_exc()
        sys.exit(1)
