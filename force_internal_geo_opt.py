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


import warnings

import numpy as np
import logging
from typing import *

import rmsd
from ase import Atoms
from ase.optimize.optimize import Dynamics

from madgp.geoopt.internal_coord.converter import Cartesian2Internal,Cartesian2DelocalizedInternal
from madgp.geoopt.qm_calc import QMCalc

from madgp.geoopt.geo_opt import GeoOpt
from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
from madgp.gplib.force_internal_gp_pes import ForceInternalGPPES
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.utils import reorient

logger = logging.getLogger(__name__)

class ForceInternalGPPESGeoOpt(GeoOpt):
    def __init__(self,
                 gp: ForceInternalGPPES,
                 update_prior_strategy: str='maximum',
                 adaptive_length_scale: bool=False,
                 max_kernel_size: Optional[int]=None,
                 f_inc_cholesky: bool=True,
                 f_reorient: bool=False,
                 restart=None, logfile='-', trajectory=None, master=None, force_consistent=None,delocalize=True):

        if not isinstance(gp, ForceInternalGPPES):
            raise TypeError(f'Attempting to create Energy+Force geometry optimizer with {type(gp)}')
        # Geometry optimizer
        GeoOpt.__init__(self,
                        gp,
                        update_prior_strategy=update_prior_strategy,
                        max_kernel_size=max_kernel_size,
                        adaptive_length_scale=adaptive_length_scale,
                        f_reorient=f_reorient, restart=restart, logfile=logfile, trajectory=trajectory, master=master, force_consistent=force_consistent)
        self.adaptive_length_scale = adaptive_length_scale
        self.f_inc_cholesky = False
        if f_inc_cholesky:
            logger.warning('Not possible to use f_inc_cholesky, flag ignored')

        self.internal_adapter : Union[None, Cartesian2Internal,Cartesian2DelocalizedInternal] = None
        self.delocalize = delocalize
        self.qm_grad_inxyz_ls = [] # xyz grad
        if delocalize:
            self.internal_adapter_class = Cartesian2DelocalizedInternal
        else:
            self.internal_adapter_class = Cartesian2Internal
    def _call_qm_calc(self, r: np.ndarray) -> Tuple[np.float64, np.ndarray]:
        xyz = r.reshape(-1,3)
        e, f = self.qm_calc.call_qm_calc(xyz)
        q = self.internal_adapter.get_q_values(xyz)
        self.__append_atoms_state(xyz, q, e, f)
        self.trajectory += [xyz]
        self.total_scf_calls += 1
        return e, f

    # NO inheritance private method
    def __append_atoms_state(self, r: np.ndarray, p: np.ndarray, e: np.float64, f: np.ndarray) -> None:
        """Update the current state.

        Args:
            r (np.ndarray): geometry
            e (np.float64): energy
            f (np.ndarray): force
        """

        # NOTE(deh): Currently assuming that all the atoms are the same.
        atoms = self.atoms.copy()
        atoms.positions = r.reshape(-1, 3)
        madgp_atoms = MADGPAtoms(atoms)
        madgp_atoms.internal_adapter = self.internal_adapter
        self.qm_atoms_ls.append(madgp_atoms)

        self.qm_xyz_ls.append(p)
        f_internal = self.internal_adapter.f_xyz_to_q(f,r)
        y = np.append(np.array(e).reshape(-1), -f_internal)
        self.qm_energy_grad_ls.append(y)
        self.qm_grad_inxyz_ls.append(f)

        last_vaild_n = 0
        for i ,madgpatom in enumerate(self.qm_atoms_ls):
            if rmsd.kabsch_rmsd(madgpatom.atoms.get_positions(),r,translate=True)< 0.5:
                last_vaild_n = i
                break
        self.qm_atoms_ls = self.qm_atoms_ls[last_vaild_n:]
        self.qm_xyz_ls = self.qm_xyz_ls[last_vaild_n:]
        self.qm_energy_grad_ls = self.qm_energy_grad_ls[last_vaild_n:]
        self.qm_grad_inxyz_ls = self.qm_grad_inxyz_ls[last_vaild_n:]

        # Keep the last self.keep_last_n points.
        if self.keep_last_n:
            self.qm_atoms_ls = self.qm_atoms_ls[-self.keep_last_n:]
            self.qm_xyz_ls = self.qm_xyz_ls[-self.keep_last_n:]
            self.qm_energy_grad_ls = self.qm_energy_grad_ls[-self.keep_last_n:]
            self.qm_grad_inxyz_ls = self.qm_grad_inxyz_ls[-self.keep_last_n:]

    def __recalc_internal_by_updated_u(self):
        if not self.qm_grad_inxyz_ls:
            return
        self.internal_adapter = self.internal_adapter_class(self.qm_atoms_ls[-1].atoms)
        logger.debug(str(self.internal_adapter.internal_coords))
        last_xyz = self.qm_atoms_ls[-1].atoms.get_positions()
        self.internal_adapter.fixBendAxes(last_xyz)
        self.internal_adapter.updateDihedralOrientations(last_xyz)
        qm_energy_grad_ls = np.array(self.qm_energy_grad_ls)
        self.qm_xyz_ls = []
        self.qm_energy_grad_ls = []
        e_ls = qm_energy_grad_ls[:,0]
        for i ,madgpatom in enumerate(self.qm_atoms_ls):
            madgpatom.internal_adapter = self.internal_adapter 
            xyz = madgpatom.atoms.get_positions()
            self.qm_xyz_ls.append(self.internal_adapter.get_q_values(xyz))
            y = np.append(np.array(e_ls[i]).reshape(-1), -(self.internal_adapter.f_xyz_to_q(self.qm_grad_inxyz_ls[i], xyz)))
            self.qm_energy_grad_ls.append(y)
    def train_model(self) -> None:
        """Train the GP surrogate.
        """
        self.__recalc_internal_by_updated_u()
        self._update_prior()
        self.surrogate.train(self.qm_atoms_ls,
                             [self.surrogate.numlib.array(xyz) for xyz in self.qm_xyz_ls],
                             [self.surrogate.numlib.array(e_grad)[1:] for e_grad in self.qm_energy_grad_ls],
                             f_inc_cholesky=self.f_inc_cholesky)

    def relax_model(self, r0: np.ndarray) -> np.ndarray:
        """Find minima on PES starting at r0.

        Args:
            r0 (np.ndarray): Geometry to search from.

        Returns:
            np.ndarray: Discovered minima on GP surrogate.
        """
        self.surrogate: ForceInternalGPPES


        if  max(abs(self.qm_energy_grad_ls[-1][1:])) > self.surrogate.search_cartesian:
            while True:
                minima = self.surrogate.minimize_xyz(self.qm_atoms_ls[-1], r0, max(abs(self.qm_grad_inxyz_ls[-1])) * 0.1)
                q = self.internal_adapter.get_q_values(minima)
                self.qm_atoms_ls[-1].atoms.set_positions(minima)
                self.__recalc_internal_by_updated_u()
                q_ = self.internal_adapter.get_q_values(minima)
                if np.allclose(q,q_):
                    break
            # minima = self.internal_adapter.get_q_values(minima_xyz.reshape(-1,3))
        else:
            q0 = self.internal_adapter.get_q_values(r0)
            old_minima = self.qm_atoms_ls[-1].atoms.get_positions()
            while True:
                minima_q = self.surrogate.minimize(self.qm_atoms_ls[-1],q0, max(abs(self.qm_energy_grad_ls[-1][1:])) * 0.1)
                minima = self.internal_adapter.q_to_xyz(self.surrogate.last_x,minima_q)
                minima_q_verify = self.internal_adapter.get_q_values(minima.reshape(-1,3))
                # Unfinished prototype
                if rmsd.kabsch_rmsd(minima,old_minima,translate=True)<0.05:
                    break
                print(f'rmsd::::{rmsd.kabsch_rmsd(minima, old_minima, translate=True)}')
                self.qm_atoms_ls[-1].atoms.set_positions(minima)
                old_minima = minima
                self.train_model()
                q0 = self.internal_adapter.get_q_values(minima)
            if not np.allclose(minima_q_verify,minima_q,atol=1e-5):
                logger.info('Switch to XYZ surrogate search')
                if np.allclose(minima_q_verify,minima_q,atol=1e-4):
                    r0 = minima
                minima = self.surrogate.minimize_xyz(self.qm_atoms_ls[-1], r0, max(abs(self.qm_grad_inxyz_ls[-1])) * 0.1)
        if self.f_reorient:
            try:
                return reorient(minima.reshape(-1, 3), self.qm_xyz_ls[0].reshape(-1, 3)).reshape(-1)
            except Exception as err:
                logger.debug('Reorientation exception', err)
                return minima
        else:
            return minima.reshape(-1)

    def run(self,
            atoms: Atoms,
            fmax: float = 0.05,
            fnorm: float = float('inf'),
            steps: Optional[int] = None,
            verbose: bool = False) -> Tuple[bool, Atoms]:
        """Run geometry optimization.

        Args:
            atoms (Atom):
            fmax (float, optional): Force max convergence condition.
            fnorm (float, optional): Force norm convergence condition. sqrt(sum(fi**2))
            steps (Optional[int], optional): Maximum number of steps.

        Returns:
            Tuple[bool, Atom]: If the optimization converged and the final geometry.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError(f'Expected ase.Atoms but received {type(atoms)} instead ...')
        if len(atoms) > 100:
            warnings.warn(f'There are more than 100 atoms in the unit cell ...')

        if verbose:
            print(f'number of atoms = {len(atoms)}')
            print(f'formula = {atoms.get_chemical_symbols()}')
            print(f'fmax = {fmax} eV/A')
            print(f'fnorm = {fnorm} eV/A')
            print(f'surrogate size = {len(self.surrogate.gp_xyz)}')
            print(f'update_prior_strategy = {self.update_prior_strategy}')

        # -----------------------------------------------------
        # NOTE(deh): kludge to set atoms
        self.atoms = atoms.copy()
        self.atoms.set_calculator(atoms.get_calculator())
        self.internal_adapter = self.internal_adapter_class(self.atoms)
        # -----------------------------------------------------

        # Construct qm_calculator
        self.qm_calc = QMCalc(self.atoms, force_consistent=self.force_consistent)

        if not self.qm_atoms_ls:
            # Update qm calculator state with initial position, energy, force
            r0 = self.atoms.get_positions()
            # p0 = self.internal_adapter.get_q_values(r0)
            e0, f0 = self._call_qm_calc(r0)
        elif not np.allclose(self.qm_atoms_ls[-1].atoms.get_positions(), self.atoms.get_positions()):
            # NOTE(deh): the last atoms state is from a different run and was not fit
            #            in other words, it's converged
            # TODO
            self._delete_atoms_state()

            r0 = self.atoms.get_positions().reshape(-1)
            e0, f0 = self.qm_calc.call_qm_calc(r0)

        self.fmax = fmax
        self.fnorm = fnorm
        if steps:
            self.MAX_STEPS = steps

        converged = Dynamics.run(self)
        atoms_p = self.atoms

        # -----------------------------------------------------
        # NOTE(deh): kludge to set atoms
        del self.__dict__['atoms']
        # -----------------------------------------------------

        return converged, atoms_p

    def _last_atoms_state(self) -> Tuple[Atoms, np.ndarray, np.float64, np.ndarray]:
        """Retrieves the last state.

        Returns:
            Tuple[np.ndarray, np.float64, np.ndarray]:
                atoms, position, energy, gradient of energy
        """
        self.__recalc_internal_by_updated_u()
        atoms = self.qm_atoms_ls[-1].atoms
        r = self.qm_atoms_ls[-1].atoms.get_positions().reshape(-1)
        e = self.qm_energy_grad_ls[-1][0]
        e_grad = self.qm_energy_grad_ls[-1][1:]
        return atoms, r, e, e_grad
