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


from typing import Union, Tuple

from ase.atoms import Atoms
import numpy as np


class QMCalc:
    """Interface to QM calculator.
    """
    def __init__(self, atoms: Atoms, force_consistent=None):
        assert isinstance(atoms, Atoms)
        self.atoms = atoms
        self.force_consistent = force_consistent
        self.calc = atoms.calc # Let us fix calc for each instance.
        # statistics
        self.energy_calls = 0          # Number of energy evaluations
        self.force_calls = 0           # Number of force evaluations
        self.scf_calls = 0             # Number of scf calls

    # =========================================================
    # QM Calculator Functionality
    # =========================================================

    def call_qm_calc(self, r: Union[np.ndarray, None]=None) -> Tuple[np.float64, np.ndarray]:
        """Calls the qm calculator to obtain energy and force.

        Args:
            r (Union[np.ndarray, None], optional): geometry

        Returns:
            Tuple[np.float64, np.ndarray]:
                [energy, force]
        """

        # NOTE(deh): This is the only class method that should interact with the QM calculator.

        # Set position if r is given.
        if r is not None:
            self.atoms.set_positions(r.reshape(-1, 3))
        self.atoms.calc = self.calc
        # NOTE(chong): 
        # Some qm_calc like gaussian would not calc force if not asked, so if we calc
        # energy first, it will call force calculation again. Get force first avoid this issue.
        f = self.atoms.get_forces().reshape(-1)
        e = self.atoms.get_potential_energy(force_consistent=self.force_consistent)
        
        # Statistics
        self.scf_calls += 1
        self.energy_calls += 1
        self.force_calls += 1

        return e, f
