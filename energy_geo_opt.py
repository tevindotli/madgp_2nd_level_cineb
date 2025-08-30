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


import logging
import numpy as np
from typing import *

from madgp.geoopt.geo_opt import GeoOpt
from madgp.gplib.energy_gp_pes import EnergyGPPES
from madgp.gplib.utils import reorient

logger = logging.getLogger(__name__)
class EnergyGPPESGeoOpt(GeoOpt):
    def __init__(self,
                 gp: EnergyGPPES,
                 update_prior_strategy: str='maximum',
                 adaptive_length_scale: bool=False,
                 max_kernel_size: Optional[int]=None,
                 f_inc_cholesky: bool=True,
                 f_reorient: bool=False,
                 restart=None, logfile='-', trajectory=None, master=None, force_consistent=None,
                 save_restart: Optional[str] = None):
        if not isinstance(gp, EnergyGPPES):
            raise NameError(f'Attempting to create Energy+Force geometry optimizer with {type(gp)}.')

        # Geometry optimizer
        GeoOpt.__init__(self,
                        gp,
                        update_prior_strategy=update_prior_strategy,
                        max_kernel_size=max_kernel_size,
                        adaptive_length_scale=adaptive_length_scale,
                        f_reorient=f_reorient, restart=restart, logfile=logfile, trajectory=trajectory, master=master, force_consistent=force_consistent,
                        save_restart=save_restart)
        self.adaptive_length_scale = adaptive_length_scale
        self.f_inc_cholesky = f_inc_cholesky

    def train_model(self) -> None:
        """Train the GP surrogate.
        """

        self._update_prior()
        xyz_ls = []
        for i, madgp_atoms in enumerate(self.qm_atoms_ls):
            xyz = madgp_atoms.removed_frozen_positions(self.qm_xyz_ls[i])
            xyz_ls += [self.surrogate.numlib.array(xyz)]
        self.surrogate.train(self.qm_atoms_ls,
                             xyz_ls, # [self.surrogate.numlib.array(xyz) for xyz in self.qm_xyz_ls],
                             [self.surrogate.numlib.array(e_grad)[0] for e_grad in self.qm_energy_grad_ls],
                             f_inc_cholesky=self.f_inc_cholesky)

    def relax_model(self, r0: np.ndarray, use_force: bool=False) -> np.ndarray:
        """Find minima on PES starting at r0.

        Args:
            r0 (np.ndarray): Geometry to search from.
            use_force (bool, optional): Set to True to use 1 force calculation at the
                beginning of geometry optimization.

        Returns:
            np.ndarray: Discovered minima on GP surrogate.
        """
        
        # NOTE(deh): perturb starting point using the QM calculation of force
        # This needs to be done for the first training data since the gradient is 0.
        if use_force:
            grad = self.qm_energy_grad_ls[-1][1:]
            scale = 1e-4 / len(r0)
            grad = scale * grad
            r0 = r0 - grad


        # TODO(deh): is this the correct place to thread atoms through?
        minima = self.surrogate.minimize(self.qm_atoms_ls[-1],
                                         self.qm_atoms_ls[-1].removed_frozen_positions(r0),
                                         max(abs(self.qm_energy_grad_ls[-1][1:]))*0.05)
        if self.f_reorient:
            try:
                return reorient(minima.reshape(-1, 3), self.qm_xyz_ls[0].reshape(-1, 3)).reshape(-1)
            except Exception as err:
                logger.debug('Reorientation exception', err)
                return minima
        else:
            return minima

    # def converged(self, forces=None):
    #     """
    #     :param forces: None + numpy.ndarray[D]
    #     :return: Bool
    #         Did the geometry optimization converge?
    #     """
    #     if forces is None:
    #         forces = self.atoms.get_forces()
    #     if hasattr(self.atoms, "get_curvature"):
    #         return (forces ** 2).sum(axis=1).max() < self.fmax ** 2 and self.atoms.get_curvature() < 0.0
    #
    #     # NOTE(deh): adding self.is_stuck condition
    #     return (forces ** 2).sum(axis=1).max() < self.fmax ** 2 or self.is_stuck

    def step(self, restart_if_worse: bool=True):
        """Take one step of geometry optimization.

        Args:
            restart_if_worse (bool, optional): Set to True if you want to search for
                another minima if we did not find a better minima on the current step.
        """

        # Obtain current position, energy, force tuple.
        atoms0, r0, e0, f0 = self._last_atoms_state()
        
        # Fit the GP surrogate to the current qm state.
        self.train_model()
        
        # Find the next minimum on the GP surrogate.
        r1 = self.relax_model(r0, len(self.qm_xyz_ls) <= 1)

        # Check to see if GP surrogate is stuck.
        if len(self.qm_xyz_ls) >= 2:
            self.is_stuck = (np.abs(self.qm_energy_grad_ls[-1][0] - self.qm_energy_grad_ls[-2][0]) < 1e-4 and
                             np.max(np.abs(self.qm_energy_grad_ls[-1][1:] - self.qm_energy_grad_ls[-1][1:])) < 1e-4)

        # Restart the search for the minimum?
        if restart_if_worse:
            # Obtain energy and force.
            e1, f1 = self.qm_calc.call_qm_calc(r=r1)
            self._append_atoms_state(r1, e1, f1)

            # Check to see if we improved the energy.
            retry = 0
            while e1 >= e0:
                logger.info('Found higher energy. Restarting search from current atoms configuration ...')

                # Fit the GP surrogate to the current qm state.
                self.train_model()
                
                # Find another minimum on the GP surrogate starting from r0.
                r1 = self.relax_model(r0, len(self.qm_xyz_ls) <= 1)

                # Obtain energy and force.
                e1, f1 = self.qm_calc.call_qm_calc(r=r1)
                self._append_atoms_state(r1, e1, f1)

                # Stop searching if we converged.
                if self.converged(f1.reshape(-1, 3)):
                    break


                # Stop searching if we are stuck.
                retry += 1
                if retry >= 30:
                    raise RuntimeError('A descent model could not be built from current atoms configuration ...')
        self.dump()
