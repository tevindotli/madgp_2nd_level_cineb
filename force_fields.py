# Copyright 2022 The mad-GP Authors
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from itertools import permutations
from typing import List, Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from madgp.gplib.kernel.descriptor.coulomb import jax_dist_mat, jax_sq_eucl_dist
import jax
from madgp.gplib.prior.utils import pairwise_distance


def constant(c):
    """
    :param c: jnp.float64
    :return: (Atoms, jax.Array[D]) -> jnp.float64
        A constant force field
    """

    def inner(x_atoms, x):
        return c

    return inner


def constant_torch(c):
    def inner(x_atoms, x):
        return torch.sum(torch.zeros(1) * x)

    return inner


def lennard_jones(x_atoms, x):
    """
    :param x_atoms: Atoms
    :param x: jax.Array[D]
    :return: jnp.float64
        energy of two body vanderwaal potential

        assume for all atoms r0[i,j]=1 eps[i,j](well depth)=1
        E=sum( eps[i,j] * ( ( r0[i,j] / dist ) ** 12 - 2 * (r0[i,j] / dist)**6  )) eps[i,j] * ( ( 1 ** 12 * dist_exp-12 )  - 2 * ( 1 ** 6 * dist_exp-6)  )
    """
    # assert x.size % 3 == 0
    x = jnp.reshape(x, (-1, 3))
    n_atoms = int(x.size / 3)
    dist_exp_2 = ((x[:, None, :] - x) ** 2).sum(-1)
    dist_exp_2 = dist_exp_2[jnp.triu_indices(n_atoms, 1)]
    dist_exp_m6 = dist_exp_2 ** -3
    dist_exp_m12 = dist_exp_m6 ** 2

    E = (dist_exp_m12 - 2 * dist_exp_m6).sum()
    return E


class CHARM_Forcefield:
    """
    Generates functions for the CHARM forcefield
    Forcefield definitions read in from Gromacs .itp and .top files
    Currently only works for jax
    Nonbonded interactions not impelemented yet

    IMPORTANT: import jax.numpy as jnp before executing function text
    """

    def __init__(self, bonded_itp, nonbonded_itp=None):
        """
        :param bonded_itp: string
            Gromacs .itp file with CHARM forcefield bondtypes, angletypes, etc.
        :param nonbonded_itp: string
            Gromacs .itp file with CHARM forcefield nonbonded parameters
        """
        self.bondtypes, self.angletypes, self.dihedraltypes, self.impropertypes = self.read_bonded_itp(bonded_itp)

    def read_bonded_itp(self, itp):
        """
        Reads .itp file and reads parameters
        
        :param itp: string
            Gromacs .itp file
        :return: (dict, dict, dict, dict)
            Dictionary of parameters for bondtypes, angletypes, dihedraltypes, and impropertypes
        """
        with open(itp, 'r') as t:
            lines = t.readlines()

        bondtypes, angletypes, dihedraltypes, impropertypes = {}, {}, {}, {}
        parse_mode = None
        count = 0
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(';') or stripped.startswith('#') or stripped == '':
                continue
            elif stripped.startswith('[ bondtypes ]'):
                parse_mode = 'bonds'
                continue
            elif stripped.startswith('[ angletypes ]'):
                parse_mode = 'angles'
                continue
            elif stripped.startswith('[ dihedraltypes ]') and count == 0:
                parse_mode = 'dihedrals'
                count += 1
                continue
            elif stripped.startswith('[ dihedraltypes ]') and count == 1:
                parse_mode = 'impropers'
                continue
            elif stripped.startswith('['):
                parse_mode = None
                continue
            if parse_mode == None:
                continue
            elif parse_mode == 'bonds':
                line = line.split()
                key = tuple(sorted(line[:2]) + [int(line[2])])
                bondtypes[key] = [float(line[3]), float(line[4])]
            elif parse_mode == 'angles':
                line = line.split()
                key = tuple([line[1]] + sorted([line[0], line[2]]) + [int(line[3])])
                angletypes[key] = [float(line[4]), float(line[5]), float(line[6]), float(line[7])]
            elif parse_mode == 'dihedrals':
                line = line.split()
                key = tuple(sorted([tuple(line[:4]), tuple(reversed(line[:4]))]) + [int(line[4])])
                dihedraltypes[key] = [float(line[5]), float(line[6]), int(line[7])]
            elif parse_mode == 'impropers':
                line = line.split()
                key = tuple(sorted([tuple(line[:4]), tuple(reversed(line[:4]))]) + [int(line[4])])
                impropertypes[key] = [float(line[5]), float(line[6])]

        return bondtypes, angletypes, dihedraltypes, impropertypes

    def read_top(self, top):
        """
        Reads .top file for molecule and read bond, angle, etc. definitions
        
        :param top: string
            Gromacs .top file
        :return: (dict, dict, dict, dict, dict)
            Dictionary of definitions for atoms, bonds, angles, dihedrals, and impropers
        """
        with open(top, 'r') as t:
            lines = t.readlines()

        atoms, bonds, angles, dihedrals, impropers = {}, {}, {}, {}, {}
        parse_mode = None
        count = 0
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(';') or stripped.startswith('#') or stripped == '':
                continue
            elif stripped.startswith('[ atoms ]'):
                parse_mode = 'atoms'
                continue
            elif stripped.startswith('[ bonds ]'):
                parse_mode = 'bonds'
                continue
            elif stripped.startswith('[ angles ]'):
                parse_mode = 'angles'
                continue
            elif stripped.startswith('[ dihedrals ]') and count == 0:
                parse_mode = 'dihedrals'
                count += 1
                continue
            elif stripped.startswith('[ dihedrals ]') and count == 1:
                parse_mode = 'impropers'
                continue
            elif stripped.startswith('['):
                parse_mode = None
                continue
            if parse_mode == None:
                continue
            elif parse_mode == 'atoms':
                line = line.split()
                atoms[int(line[0])] = line[1]
            elif parse_mode == 'bonds':
                line = [int(i) for i in line.split()]
                key = tuple(sorted(atoms[i] for i in line[:2]) + [line[2]])
                bonds[tuple(line[:2])] = self.bondtypes[key]
            elif parse_mode == 'angles':
                line = [int(i) for i in line.split()]
                key = tuple([atoms[line[1]]] + sorted([atoms[line[0]], atoms[line[2]]]) + [line[3]])
                angles[tuple(line[:3])] = self.angletypes[key]
            elif parse_mode == 'dihedrals':
                line = [int(i) for i in line.split()]
                atypes = [atoms[i] for i in line[:4]]
                key = tuple(sorted([tuple(atypes), tuple(reversed(atypes))]) + [int(line[4])])
                if key in self.dihedraltypes.keys():
                    dihedrals[tuple(line[:4])] = self.dihedraltypes[key]
                else:
                    # If key not found, replace first and last atomtypes with wild card X
                    key_last = key[-1]
                    key = [[i for i in atypes] for atypes in key[:-1]]
                    key[0][0], key[0][-1], key[1][0], key[1][-1] = 'X', 'X', 'X', 'X'
                    key = tuple(sorted([tuple(atypes) for atypes in key]) + [key_last])
                    dihedrals[tuple(line[:4])] = self.dihedraltypes[key]
            elif parse_mode == 'impropers':
                line = [int(i) for i in line.split()]
                atypes = [atoms[i] for i in line[:4]]
                key = tuple(sorted([tuple(atypes), tuple(reversed(atypes))]) + [int(line[4])])
                if key in self.impropertypes.keys():
                    impropers[tuple(line[:4])] = self.impropertypes[key]
                else:
                    # If key not found, replace middle two atomtypes with wild card X
                    key_last = key[-1]
                    key = [[i for i in atypes] for atypes in key[:-1]]
                    key[0][1], key[0][2], key[1][1], key[1][2] = 'X', 'X', 'X', 'X'
                    key = tuple(sorted([tuple(atypes) for atypes in key]) + [key_last])
                    impropers[tuple(line[:4])] = self.impropertypes[key]

        return atoms, bonds, angles, dihedrals, impropers

    def gen_harmonic_func_txt(self, top):
        """
        Generates function text for harmonic bonds:
            k/2*(r - r0)^2
            
        Generated function name: E_bonds
        
        :param top: string
            Gromacs .top file to read in bond definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        func_txt = '''def E_bonds_h(x):

    x = jnp.reshape(x, (-1, 3))
        '''

        for m, (bond, params) in enumerate(bonds.items()):
            bond = np.array(bond) - 1
            i, j = bond[0], bond[1]
            b0, kb = params[0], params[1]
            b0 = b0 * 10
            kb = kb / 2 * 0.0103641 * 1 / 10 ** 2
            txt = f'''
    r{m} = jnp.sqrt(((x[{i}, :] - x[{j}, :])**2).sum())
    bond{m} = {kb}*(r{m} - {b0})**2'''
            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'bond{i}' for i in range(m + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_morse_func_txt(self, top):
        """
        Generates function text for Morse potential bonds: 
            De*(exp(-2*a*(r - r0)) - 2*exp(-a*(r - r0)))
                where a = sqrt(k/(2*De))
                and De is the bond dissociation energy given in De_dict below
                
        Generated function name: E_bonds
        
        :param top: string
            Gromacs .top file to read in bond definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        # Average single bond dissociation energies (kJ/mol)
        De_dict = {('C', 'C'): 347,
                   ('C', 'H'): 413,
                   ('C', 'N'): 305,
                   ('C', 'O'): 358,
                   ('C', 'S'): 259,
                   ('H', 'N'): 391,
                   ('H', 'O'): 467,
                   ('H', 'S'): 347, }
        for key in De_dict.keys():
            De_dict[key] = De_dict[key] * 0.0103641

        func_txt = '''def E_bonds_m(x):

    x = jnp.reshape(x, (-1, 3))
    diff = ((x[:, None, :] - x) ** 2).sum(-1)
        '''

        for m, (bond, params) in enumerate(bonds.items()):
            bond = np.array(bond) - 1
            i, j = bond[0], bond[1]
            b0, kb = params[0], params[1]
            b0 = b0 * 10
            #             kb = kb/2*0.0103641*1/10**2
            kb = kb * 0.0103641 * 1 / 10 ** 2
            key = tuple(sorted([atoms[i + 1][0], atoms[j + 1][0]]))
            De = De_dict[key]
            a = (kb / (2 * De)) ** 0.5
            a2 = a * 2
            txt = f'''
    r{m} = jnp.sqrt( diff[{i, j}] )
    bond{m} = {De}*(jnp.exp(-{a2}*(r{m} - {b0})) - 2*jnp.exp(-{a}*(r{m} - {b0})))'''
            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'bond{i}' for i in range(m + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_angles_func_txt(self, top):
        """
        Generates function text for bond angles: 
            k/2*(theta - theta0)**2
                
        Generated function name: E_angles
        
        :param top: string
            Gromacs .top file to read in angle definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        func_txt = '''def E_angles(x):

    x = jnp.reshape(x, (-1, 3))
    diff = ((x[:, None, :] - x))
        '''

        for n, (angle, params) in enumerate(angles.items()):
            angle = np.array(angle) - 1
            i, j, k = angle[0], angle[1], angle[2]
            th0, cth, ub0, cub = params[0], params[1], params[2], params[3]
            th0 = th0 * np.pi / 180
            cth = cth / 2 * 0.0103641
            txt = f'''
    va{n} = diff[{j, i}]
    vb{n} = diff[{j, k}]
    cos{n} = jnp.inner(va{n}, vb{n})/jnp.sqrt(jnp.inner(va{n}, va{n}) * jnp.inner(vb{n}, vb{n}))
    theta{n} = jnp.arccos(jnp.clip(cos{n}, -1, 1))
    angle{n} = {cth}*(theta{n} - {th0})**2'''
            func_txt = func_txt + txt  # Note: clip needed to fix floating point errors

        txt = '\n\n    E = ' + ' + '.join([f'angle{i}' for i in range(n + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_urey_bradley_func_txt(self, top):
        """
        Generates function text for Urey-Bradley angle terms: 
            k/2*(rik - rik0)**2 for angle ijk
                
        Generated function name: E_urey_bradley
        
        :param top: string
            Gromacs .top file to read in angle definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        func_txt = '''def E_urey_bradley(x):

    x = jnp.reshape(x, (-1, 3))
        '''

        n_list = []
        for n, (angle, params) in enumerate(angles.items()):
            angle = np.array(angle) - 1
            i, j, k = angle[0], angle[1], angle[2]
            th0, cth, ub0, cub = params[0], params[1], params[2], params[3]
            ub0 = ub0 * 10
            cub = cub / 2 * 0.0103641 * 1 / 10 ** 2
            if cub == 0:
                continue
            txt = f'''
    rik{n} = jnp.sqrt(((x[{i}, :] - x[{k}, :])**2).sum())
    ub{n} = {cub}*(rik{n} - {ub0})**2'''
            func_txt = func_txt + txt
            n_list.append(n)

        txt = '\n\n    E = ' + ' + '.join([f'ub{i}' for i in n_list])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_dihedrals_func_txt(self, top):
        """
        Generates function text for bond dihedrals: 
            c*(1 + cos(n*phi - phi0))
                
        Generated function name: E_dihedrals
        
        :param top: string
            Gromacs .top file to read in dihedral definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        func_txt = '''def E_dihedrals(x):

    x = jnp.reshape(x, (-1, 3))
    diff = (x[:, None, :] - x)
        '''

        n_list = []
        for n, (dihedral, params) in enumerate(dihedrals.items()):
            dihedral = np.array(dihedral) - 1
            i, j, k, l = dihedral[0], dihedral[1], dihedral[2], dihedral[3]
            phi0, cp, mult = params[0], params[1], params[2]
            phi0 = phi0 * np.pi / 180
            cp = cp * 0.0103641
            if cp == 0:
                continue
            txt = f'''
    va{n} = diff[{i, j}]
    vb{n} = diff[{k, j}]
    vc{n} = diff[{j, k}]
    vd{n} = diff[{l, k}]
    ve{n} = jnp.cross(va{n}, vb{n})
    vf{n} = jnp.cross(vc{n}, vd{n})
    cos{n} = jnp.inner(ve{n}, vf{n})/jnp.sqrt(jnp.inner(ve{n}, ve{n}) * jnp.inner(vf{n}, vf{n}))
    phi{n} = jnp.arccos(jnp.clip(cos{n}, -0.999999, 0.999999))
    dihedral{n} = {cp}*(1 + jnp.cos({mult}*phi{n} - {phi0}))'''
            func_txt = func_txt + txt
            n_list.append(n)

        txt = '\n\n    E = ' + ' + '.join([f'dihedral{i}' for i in n_list])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_impropers_func_txt(self, top):
        """
        Generates function text for improper dihedrals: 
            c/2*(phi - phi0)**2
                
        Generated function name: E_impropers
        
        :param top: string
            Gromacs .top file to read in improper dihedral definitions
        :return: string
            Function text
        """
        atoms, bonds, angles, dihedrals, impropers = self.read_top(top)

        func_txt = '''def E_impropers(x):

    x = jnp.reshape(x, (-1, 3))
    diff = (x[:, None, :] - x)
        '''

        for n, (improper, params) in enumerate(impropers.items()):
            improper = np.array(improper) - 1
            i, j, k, l = improper[0], improper[1], improper[2], improper[3]
            q0, cq = params[0], params[1]
            q0 = q0 * np.pi / 180
            cq = cq / 2 * 0.0103641
            txt = f'''
    va{n} = diff[{i, j}]
    vb{n} = diff[{k, j}]
    vc{n} = diff[{j, k}]
    vd{n} = diff[{l, k}]
    ve{n} = jnp.cross(va{n}, vb{n})
    vf{n} = jnp.cross(vc{n}, vd{n})
    cos{n} = jnp.inner(ve{n}, vf{n})/jnp.sqrt(jnp.inner(ve{n}, ve{n}) * jnp.inner(vf{n}, vf{n}))
    q{n} = jnp.arccos(jnp.clip(cos{n}, -0.999999, 0.999999))
    improper{n} = {cq}*(q{n} - {q0})**2'''
            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'improper{i}' for i in range(n + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_LJ_func_txt(self, top):

        raise Exception('Not implemented yet')

    def gen_coulomb_func_txt(self, top):

        raise Exception('Not implemented yet')


class UFF_Forcefield:
    """
    https://pubs.acs.org/doi/pdf/10.1021/ja00051a040

    top file example as json:
        {
        "types": [3, 3, 1], # Atomic type sp1 sp2 sp3
        "conn": [
            [1, 2, 3],     # Connectivity [atomic number1 ,atomic number2, bond order ]
            [2, 3, 3]
        ]
        }
    """
    r_dict = {1: ({'1': (0.354, 180)}, 0.712),
              6: ({'1': (0.706, 180),
                   'R': (0.729, 120),
                   '2': (0.732, 120),
                   '3': (0.757, 109.47)}, 1.912),

              7: ({'1': (0.656, 180),
                   '2': (0.685, 111.2),
                   'R': (0.699, 120),
                   '3': (0.700, 106.7)}, 2.544),
              8: ({'1': (0.639, 180),
                   '2': (0.634, 120),
                   'R': (0.680, 110.0),
                   '3': (0.658, 104.51)}, 2.300),
              9: ({'1': (.668, 180)}, 1.735),
              15: ({'3_+5': (1.056, 109.47)}, 2.863),
              14: ({'3': (1.117, 109.47)}, 2.323),
              16: ({'2': (0.854, 120)}, 2.703),
              17: ({'1': (1.044, 180)}, 2.348),

              }
    De = 3.04
    lambda_ = 0.1332
    beta = 28.79898
    torsion_dict = {6: 0.091117,
                    7: 0.01935,
                    8: 0.000774,
                    14: 0.052675,
                    15: 0.1032,
                    16: 0.020812,
                    }

    def gen_morse_func_txt(self, atoms: Atoms, top: dict):
        """
        Generates function text for Morse potential bonds:
            D_ij*(exp(- a*(r - ri_j)) -1 )**2
                where a = sqrt(k_ij/(2*D_ij))
                and D_ij is is the bond dissociation energy fixed as D_ij = n* 3.04   [eV]
                                                                    where n is bond order
                and k_ij= 42.5 * Z_i* Z_j / r_ij**3
                r_ij = r_i + r_j + r_BO + r_EN
                r_BO = - lambda * (r_i + r_j) * ln(n)

        Generated function name: E_bonds
        """

        # Average single bond dissociation energies (kJ/mol)

        bonds = (top['conn'])
        atomic_type = np.array(top['types'])
        atomic_number = atoms.get_atomic_numbers()
        Z_ls = []
        r_ls = []
        for i, z in enumerate(atomic_number):
            Z_ls.append(self.r_dict[z][1])
            r_ls.append(self.r_dict[z][0][str(atomic_type[i])][0])
        func_txt = '''def E_bonds_m(x):

    x = jnp.reshape(x, (-1, 3))
    r =  (((x[:, None, :] - x) ** 2).sum(-1))
            '''
        m = -1
        for bond in bonds:
            m += 1
            i, j = bond[0] - 1, bond[1] - 1
            Z_i, Z_j = Z_ls[i], Z_ls[j]
            order = bond[2]
            r_i_plus_r_j = r_ls[i] + r_ls[j]
            r_BO = self.lambda_ * -1 * r_i_plus_r_j * np.log(order)
            r_ij = r_i_plus_r_j + r_BO
            k_ij = 42.5 * Z_i * Z_j / r_ij ** 3
            #             kb = kb/2*0.0103641*1/10**2

            D_ij = self.De * order
            a = np.sqrt(k_ij / (2 * D_ij))
            txt = f'''
    r{m} = jnp.sqrt(r[{i, j}])
    bond{m} = {D_ij}*(jnp.exp(-{a}*(r{m} - {r_ij})) - 1 )**2'''
            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'bond{i}' for i in range(m + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_angles_func_txt(self, atoms: Atoms, top: dict):
        """
        Generates function text for angles potential bonds for UFF:
        E_theta= K_ijk * (C_0 + C_1 * cos(theta) + C_2 * cos(2* theta))
                in which
                C_2 = 1 / (4 * (sin(theta_0) **2))
                C_1 = -4 * C_2 * cos(theta_0)
                C_0 = C_2 * (2* (cos(theta_0)) **2 +1)
                K_ijk = beta * Z_i * Z_k / (r_ik)**5 * r_ij * r_jk *(3*r_jk * r_ij * (sin(theta_0))**2  
                                                                      -r_ik**2 * cos(theta_0)  )

                where beta= 28.79898 /(r_ij * r_jk) ev/A**2

        Generated function name: E_angles
        """

        # Average single bond dissociation energies (kJ/mol)

        bonds = (top['conn'])
        atomic_type = np.array(top['types'])
        atomic_number = atoms.get_atomic_numbers()
        angles = self.__gen_angles_from_conn(atoms, bonds)[0]

        Z_ls = []
        r_ls = []
        theta_ls = []
        for i, z in enumerate(atomic_number):
            Z_ls.append(self.r_dict[z][1])
            r_ls.append(self.r_dict[z][0][str(atomic_type[i])][0])
            theta_ls.append(self.r_dict[z][0][str(atomic_type[i])][1] / 180 * np.pi)
        func_txt = '''def E_angles(x):

    x = jnp.reshape(x, (-1, 3))
    diff = x - x[:,None,:]
            '''
        m = -1
        if not angles:
            return 'E_angles = lambda x: 0.0'
        for angle in angles:
            m += 1
            i, j, k, order_1, order_2 = angle
            Z_i, Z_j, Z_k = Z_ls[i], Z_ls[j], Z_ls[k]

            r_ij = self.__calc_r_ij_plus_r_bo(r_ls[i], r_ls[j], order_1)
            r_jk = self.__calc_r_ij_plus_r_bo(r_ls[j], r_ls[k], order_2)
            theta_0 = theta_ls[j]
            r_ik = np.sqrt(r_ij ** 2 + r_jk ** 2 - 2 * r_ij * r_jk * np.cos(theta_0))
            C_2 = 1 / (4 * (np.sin(theta_0) ** 2))
            C_1 = -4 * C_2 * np.cos(theta_0)
            C_0 = C_2 * (2 * (np.cos(theta_0)) ** 2 + 1)
            K_ijk = self.beta / (r_ij * r_jk) * (Z_i * Z_k / r_ik ** 5) * r_ij * r_jk * (
                    3 * r_jk * r_ij * (np.sin(theta_0)) ** 2
                    - r_ik ** 2 * np.cos(theta_0))
            if np.isclose(np.pi, theta_0, rtol=1e-6):
                n = 1
            elif np.isclose(np.pi / theta_0, 1.5, rtol=1e-6):
                n = 3
            elif np.isclose(np.pi / theta_0, 2, rtol=1e-6):
                n = 4
            else:
                n = 0
            if n == 1:
                # NOTE (Chong) There is an error in original paper. n=1 will give max at pi instead of minimum
                txt = f'''
            
    va{m} = diff[{i, j}]
    vb{m} = diff[{k, j}]
    cos{m} = jnp.inner(va{m}, vb{m})/jnp.sqrt(jnp.inner(va{m}, va{m}) * jnp.inner(vb{m}, vb{m}))
    theta{m} = jnp.arccos(jnp.clip(cos{m}, -1, 1))
    cosn{m} = jnp.cos({n} *theta{m})
    angle{m} = {K_ijk} * (cosn{m}) / {n ** 2}
                    '''

            elif n != 0:
                txt = f'''
    va{m} = diff[{i, j}]
    vb{m} = diff[{k, j}]
    cos{m} = jnp.inner(va{m}, vb{m})/jnp.sqrt(jnp.inner(va{m}, va{m}) * jnp.inner(vb{m}, vb{m}))
    theta{m} = jnp.arccos(jnp.clip(cos{m}, -1, 1))
    cosn{m} = jnp.cos({n} *theta{m})
    angle{m} = {K_ijk} * (1- cosn{m}) / {n ** 2}
                    '''
            else:
                txt = f'''
    va{m} = diff[{i, j}]
    vb{m} = diff[{k, j}]
    cos{m} = jnp.inner(va{m}, vb{m})/jnp.sqrt(jnp.inner(va{m}, va{m}) * jnp.inner(vb{m}, vb{m}))
    theta{m} = jnp.arccos(jnp.clip(cos{m}, -1, 1))
    cos2{m} = jnp.cos(2 *theta{m})
    angle{m} = {K_ijk} * ({C_0} + {C_1} * cos{m} + {C_2} * cos2{m})
    '''

            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'angle{i}' for i in range(m + 1)])
        func_txt = func_txt + txt + '\n\n    return E'

        return func_txt

    def gen_dihedrals_func_txt(self, atoms: Atoms, top: dict):
        """
        # TODO: NOT DONE YET
        Generates function text for torsion potential bonds for UFF:
        E_psi = 0.5 * v_psi * (1 - cos (n*psi_0) * cos(n*psi))
                in which
                v_psi = v_sp3  : v_sp3 = sqrt(v_j*v_k)
                      = v_sp2  : v_sp2 = 5 * sqrt(u_j*u_k) *(1+ 4.18 ln(bond_order))
                if j=k=sp3:
                    n =3 ; psi_0 = pi
                if j=2 k=3:
                    n=6 psi_0 = 0
                if j=2 k=2:
                    n= 2 psi_0 = pi
                where beta= 28.79898 /(r_ij * r_jk) ev/A**2

        Generated function name: E_dihedrals
        """

        bonds = (top['conn'])
        atomic_type = np.array(top['types'])
        atomic_number = atoms.get_atomic_numbers()
        v_ls = []
        for i in atomic_number:
            v_ls.append(self.torsion_dict.get(i, 0))
        dihedrals = self.__gen_angles_from_conn(atoms, bonds)[1]
        has_vaild_torsion = []
        func_txt = '''def E_dihedrals(x):

    x = jnp.reshape(x, (-1, 3))
    diff = x - x[:,None,:]
            '''
        m = -1
        for dihedral in dihedrals:
            m += 1
            i, j, k, l, order = dihedral
            type_ = {atomic_type[j], atomic_type[k]}
            if type_ == {3, 3}:
                has_vaild_torsion.append(m)
                n = 3;
                psi_0 = np.pi
                v_psi = 0.5 * np.sqrt(v_ls[k] * v_ls[j])
            elif type_ == {2, 3}:
                has_vaild_torsion.append(m)
                n = 6;
                psi_0 = 0;
                v_psi = 0.5 * 0.043
            elif type_ == {2, 2}:
                has_vaild_torsion.append(m)
                n = 2;
                psi_0 = np.pi
                v_psi = 0.5 * 5 * np.sqrt(self.__calc_uj(atomic_number[j]) *
                                          self.__calc_uj(atomic_number[k])) * (1 + 4.18 * np.log(order))
            else:
                continue

            n_phi0 = psi_0 * n
            txt = f'''
    ve{m} = jnp.cross(diff{[j, i]}, diff{[i, k]})
    vf{m} = jnp.cross(diff{[k, j]}, diff{[k, l]})
    cos{m} = jnp.inner(ve{m}, vf{m})/jnp.sqrt(jnp.inner(ve{m}, ve{m}) * jnp.inner(vf{m}, vf{m}))
    phi{m} = jnp.arccos(jnp.clip(cos{m}, -0.999999, 0.999999))
    dihedral{m} = {v_psi}*(1 - jnp.cos({n_phi0}) * jnp.cos({n}*phi{m}))'''

            func_txt = func_txt + txt

        txt = '\n\n    E = ' + ' + '.join([f'dihedral{i}' for i in has_vaild_torsion])
        func_txt = func_txt + txt + '\n\n    return E'
        if has_vaild_torsion:
            return func_txt
        else:
            return 'E_dihedrals = lambda x: 0.0'

    def __gen_angles_from_conn(self, atoms: Atoms, conn):
        n_atom = len(atoms)
        conn_matrix = np.zeros((n_atom, n_atom))
        for i, j, order in conn:
            conn_matrix[i - 1, j - 1], conn_matrix[j - 1, i - 1] = order, order
        angles = []
        for i, j in permutations(range(n_atom), 2):
            if conn_matrix[i, j]:
                order_1 = conn_matrix[i, j]
                for k in range(i + 1, n_atom):
                    if conn_matrix[j, k] and k not in (i, j):
                        order_2 = conn_matrix[j, k]
                        angles.append((i, j, k, order_1, order_2))
        torsions = []
        for i, j in permutations(range(n_atom), 2):
            if conn_matrix[i, j]:
                for k in range(n_atom):
                    if (conn_matrix[j, k] and (k not in [i, j])):
                        for l in range(n_atom):
                            if conn_matrix[k, l] and (l not in [i, j, k]):
                                torsion = [i, j, k, l, conn_matrix[j, k]]
                                torsion_ = [l, k, j, i, conn_matrix[j, k]]
                                if (torsion_ not in torsions) and (torsion not in torsions):
                                    torsions.append(torsion)

        inversions = []

        return angles, torsions

    def __calc_r_ij_plus_r_bo(self, r_i, r_j, n):
        r_BO = self.lambda_ * -1 * r_i + r_j * np.log(n)
        r_ij = r_i + r_j + r_BO
        return r_ij

    def __calc_uj(self, atomic_number: int):
        if atomic_number < 2:
            return 0.086
        elif atomic_number < 10:
            return 0.05375
        elif atomic_number < 18:
            return 0.0301
        elif atomic_number < 36:
            return 0.0086
        elif atomic_number < 54:
            return 0.0043


class CustomLjAB(Calculator):
    """
    abandoned for now, customize LJ for R->P pair
    """
    implemented_properties = ['energy', 'forces']

    def __init__(self, atoms, r0: np.ndarray, a: List, b: List, label='CustomLjAB', **kwargs):
        super().__init__()
        self.r0 = r0
        self.a = a
        self.b = b
        self.eps = 0.1
        r_min, self.eps = pairwise_distance(atoms, r0, a, b)  # sigma = 2^(-1/6) * r_min
        self.sigmas = r_min * 0.8908
        self.coeff_a = 4 * self.eps / self.sigmas ** 12
        self.coeff_b = 4 * self.eps / self.sigmas ** 6

        def lj(x):
            """
            :param x: jax.Array[3N]
            :return: jnp.float64
                energy of two body LJ potential

                assume for all atoms r0[i,j]=1 eps[i,j](well depth)=1
                E=sum( eps[i,j] * ( ( r0[i,j] / dist ) ** 12 - 2 * (r0[i,j] / dist)**6  )) eps[i,j] * ( ( 1 ** 12 * dist_exp-12 )  - 2 * ( 1 ** 6 * dist_exp-6)  )
            """
            # assert x.size % 3 == 0
            x = jnp.reshape(x, (-1, 3))
            n_atoms = int(x.size / 3)
            x1 = x[self.a]
            x2 = x[self.b]
            dist_exp_2 = ((x1[:, None, :] - x2) ** 2).sum(-1)
            dist_exp_2 = dist_exp_2.flatten()
            dist_exp_m6 = dist_exp_2 ** -3
            dist_exp_m12 = dist_exp_m6 ** 2

            E = (self.coeff_a * dist_exp_m12 - self.coeff_b * dist_exp_m6).sum()
            return E

        self.func = jax.jit(lj)
        self.func_grad = jax.jit(jax.jacrev(lj))

    def calculate(self, atoms=None, *args, **kwargs):
        """Do the calculation.
        Subclasses need to implement this, but can ignore properties
        and system_changes if they want.  Calculated properties should
        be inserted into results dictionary like shown in this dummy
        example::

            self.results = {'energy': 0.0,
                            'forces': np.zeros((len(atoms), 3)),
                            }

        The subclass implementation should first call this
        implementation to set the atoms attribute and create any missing
        directories.
        """

        if atoms is not None:
            self.atoms: Atoms = atoms.copy()

        x = jnp.array(self.atoms.get_positions())
        energy = self.func(x)
        forces = -self.func_grad(x)
        self.results = {'energy': energy,
                        'forces': forces}


#               Z: r(A), eps(kcal/mol) https://pubs.acs.org/doi/10.1021/ja9621760  SI
r_parameters = {1: (2.5, 0.03),
                6: (3.5, 0.066),
                7: (3.250, 0.170),
                8: (3.120, 0.170),
                15: (3.740, 0.2),  # P https://pubs.acs.org/doi/epdf/10.1021/ct900009a
                16: (3.550, 0.250),
                17: (3.770, 0.148),  # Cl
                35: (3.770, 0.148),  # Br, Cl like
                28: (2.552, 5.65),  # Ni # https://pubs.acs.org/doi/10.1021/jp801931d  Metal LJ
                29: (2.616, 4.72),
                46: (2.819, 6.15),
                47: (2.955, 4.56),
                78: (2.845, 7.80)
                }

def create_lj(a,b,coeff_a,coeff_b):
    def lj(x):
        """
        :param x: jax.Array[3N]
        :return: jnp.float64
            energy of two body LJ potential

            assume for all atoms r0[i,j]=1 eps[i,j](well depth)=1
            E=sum( eps[i,j] * ( ( r0[i,j] / dist ) ** 12 - 2 * (r0[i,j] / dist)**6  )) eps[i,j] * ( ( 1 ** 12 * dist_exp-12 )  - 2 * ( 1 ** 6 * dist_exp-6)  )
        """
        # assert x.size % 3 == 0
        x = jnp.reshape(x, (-1, 3))
        n_atoms = int(x.size / 3)
        x1 = x[a]
        x2 = x[b]
        dist_exp_2 = ((x1[:, None, :] - x2) ** 2).sum(-1)
        dist_exp_2 = dist_exp_2.flatten()
        dist_exp_m6 = dist_exp_2 ** -3
        dist_exp_m12 = dist_exp_m6 ** 2

        E = (coeff_a * dist_exp_m12 - coeff_b * dist_exp_m6).sum()
        return E
    return lj

class CustomLjAB2(CustomLjAB):
    """
    Combining rules for the Lennard-Jones potential by H. A. Lorentz doi/10.1002/andp.18812480110
    sigma = (sigma1 + sigma2) / 2
    epsilon = sqrt(epsilon1 * epsilon2)
    """

    def __init__(self, atoms, organic_idx: np.ndarray, soild_idx: np.ndarray, label='CustomLjAB', **kwargs):
        super(CustomLjAB).__init__()
        self.a = organic_idx
        self.b = soild_idx
        self.z = atoms.get_atomic_numbers()
        self.eps = np.array(
            [np.sqrt(r_parameters[self.z[i]][1] * r_parameters[self.z[j]][1]) for i in organic_idx for j in
             soild_idx]) * 0.043  # ev
        self.sigmas = np.array([(r_parameters[self.z[i]][0] + r_parameters[self.z[j]][0]) / 2
                                for i in organic_idx for j in soild_idx])
        self.coeff_a = 4 * self.eps / self.sigmas ** 12
        self.coeff_b = 4 * self.eps / self.sigmas ** 6
        self.func = None
        self.func_grad = None
        lj = create_lj(self.a,self.b,self.coeff_a,self.coeff_b)
        self.func = jax.jit(lj)
        self.func_grad = jax.jit(jax.jacrev(lj))

    def __getstate__(self):
        """
        Remove jitted functions before pickling
        Returns:

        """
        dct = self.__dict__.copy()
        dct.pop('func',None)
        dct.pop('func_grad',None)
        return dct

    def __setstate__(self, state):
        """
        Recreate jitted functions after unpickling
        Args:
            state:

        Returns:

        """
        self.__dict__.update(state)
        lj = create_lj(self.a,self.b,self.coeff_a,self.coeff_b)
        self.func = jax.jit(lj)
        self.func_grad = jax.jit(jax.jacrev(lj))
        
def calc_r(x):
    idx = jnp.triu_indices(len(x), 1)
    return jax_dist_mat(jax_sq_eucl_dist, x, x)[idx]


class IIPP(Calculator):
    """Image dependent pair potential.

    See:
        Improved initial guess for minimum energy path calculations.
        Søren Smidstrup, Andreas Pedersen, Kurt Stokbro and Hannes Jónsson
        Chem. Phys. 140, 214106 (2014)
    """

    implemented_properties = ['energy', 'forces']

    def __init__(self, r, p):
        Calculator.__init__(self)
        self.r = r
        self.dist_r = calc_r(r).flatten()
        self.dist_p = calc_r(p).flatten()
        self.p = p
        self.dx = (self.p - self.r).flatten()
        self.d_dist = (self.dist_p - self.dist_r)
        self.d_dist_dot = jnp.dot(self.d_dist.flatten(), self.d_dist.flatten())

    def calculate(self, atoms: Any = None, properties: List[str] = None,
                  system_changes: List[str] = all_changes) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        x = atoms.get_positions()

        def iipp(r):
            rr_current = calc_r(r).flatten()
            k = jnp.dot(rr_current - self.dist_r, self.d_dist) / self.d_dist_dot
            hat_d_ij = self.dist_r + k * self.d_dist
            weight = 1 / (hat_d_ij ** 4)
            return jnp.sum(weight * (hat_d_ij - rr_current) ** 2)
        # todo see if we can speed things up by using jit
        e, f = jax.value_and_grad(iipp)(x)
        f = np.array(-f)
        self.results = {'energy': e, 'forces': f}
