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
import time

from ase import Atoms
import numpy as np
import logging
from typing import *

from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.geoopt.geo_opt import GeoOpt
from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
from madgp.gplib.utils import reorient

logger = logging.getLogger(__name__)
class EnergyForceGPPESGeoOpt(GeoOpt):
    def __init__(self,
                 gp: EnergyForceGPPES,
                 update_prior_strategy: str='maximum',
                 adaptive_length_scale: bool=False,
                 max_kernel_size: Optional[int]=None,
                 f_inc_cholesky: bool=True,
                 f_reorient: bool=False,
                 restart=None, logfile='-', trajectory=None, master=None, force_consistent=None,
                 maxretry: int=30,
                 cg: bool=False,
                 save_restart: Optional[str] = None):
        if not isinstance(gp, EnergyForceGPPES):
            raise TypeError(f'Attempting to create Energy+Force geometry optimizer with {type(gp)}')
        
        GeoOpt.__init__(self,
                        gp,
                        update_prior_strategy=update_prior_strategy,
                        max_kernel_size=max_kernel_size,
                        adaptive_length_scale=adaptive_length_scale,
                        f_reorient=f_reorient, restart=restart, logfile=logfile, trajectory=trajectory, master=master, force_consistent=force_consistent,maxretry=maxretry,
                        cg=cg,save_restart=save_restart)
        
        self.adaptive_length_scale = adaptive_length_scale
        self.f_inc_cholesky = f_inc_cholesky

    def train_model(self) -> None:
        """Train the GP surrogate.
        """
        self._update_prior()

        xyz_ls = []
        e_grad_ls = []
        for i, madgp_atoms in enumerate(self.qm_atoms_ls):
            xyz = madgp_atoms.removed_frozen_positions(self.qm_xyz_ls[i])
            xyz_ls += [self.surrogate.numlib.array(xyz)]
            e = self.qm_energy_grad_ls[i][0]
            g = madgp_atoms.removed_frozen_force(self.qm_energy_grad_ls[i][1:])
            e_grad_ls += [self.surrogate.numlib.array([e, *g])]
        time1 = time.process_time()
        self.surrogate.train(self.qm_atoms_ls,
                             xyz_ls,
                             e_grad_ls,
                             f_inc_cholesky=self.f_inc_cholesky,
                             cg=self.cg,)
        self.train_time += [time.process_time() - time1]

    def relax_model(self, r0: np.ndarray) -> np.ndarray:
        """Find minima on PES starting at r0.

        Args:
            r0 (np.ndarray): Geometry to search from.

        Returns:
            np.ndarray: Discovered minima on GP surrogate.
        """
        
        # TODO(deh): is this the correct place to thread atoms through?
        # minima = self.surrogate.minimize(self.qm_atoms_ls[-1],
        #                                  r0,
        #                                  max(abs(self.qm_energy_grad_ls[-1][1:]))*0.05)
        minima = self.surrogate.minimize(self.qm_atoms_ls[-1],
                                         self.qm_atoms_ls[-1].removed_frozen_positions(r0),
                                         max(abs(self.qm_energy_grad_ls[-1][1:]))*0.1)
        if self.f_reorient:
            try:
                return reorient(minima.reshape(-1, 3), self.qm_xyz_ls[0].reshape(-1, 3)).reshape(-1)
            except Exception as err:
                logger.debug('Reorientation exception', err)
                return minima
        else:
            return minima
