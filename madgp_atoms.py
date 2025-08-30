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

from typing import Literal, Union, TypeVar, List
import numpy as np

from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from ase.utils import lazyproperty
from jax import Array
import numpy as np
import torch

from madgp.geoopt.internal_coord.converter import Cartesian2Internal

T = TypeVar('T', Array, torch.Tensor)


class MADGPAtoms:
    """Internal to MADGP.
    WARNING: NEVER TEST EQUALITY OR HASH MADGPAtoms.
    """

    def __init__(self, atoms: Atoms) -> None:
        assert isinstance(atoms, Atoms)
        self.atoms = atoms

        # For internal-Cartesian conversion
        self.internal_adapter: Union[None, Cartesian2Internal] = None

        # Freezing atoms
        self.frozen_index = []
        self._check_constrain()

    def __hash__(self) -> int:
        # NOTE(deh): Kludge for Jax jit
        return 1

    def __eq__(self, other) -> Literal[True]:
        # NOTE(deh): Kludge for Jax jit
        return True

    def _check_constrain(self):
        for i in self.atoms.constraints:
            implemented_constrain = [FixAtoms, FixCartesian]
            if type(i) not in implemented_constrain:
                raise NotImplementedError(f'Constrain other than{implemented_constrain} not supported yet')
            if type(i) is FixAtoms:
                i: FixAtoms
                for frozen_atom in i.index:
                    self.frozen_index += [idx for idx in range(3 * frozen_atom, 3 * frozen_atom + 3)]
            if type(i) is FixCartesian:
                i: FixCartesian
                self.frozen_index += [idx + 3 * i.a for idx, value in enumerate(i.mask) if not value]  # [3a+mask_idx]

    @lazyproperty
    def dof(self) -> int:
        return len(self.atoms) * 3 - len(self.frozen_index)

    @lazyproperty
    def unfrozen_idx(self) -> np.ndarray:
        all_atoms_idx = np.array(range(len(self.atoms) * 3))
        non_frozen_idx = np.delete(all_atoms_idx, self.frozen_index)
        return non_frozen_idx

    def removed_frozen_positions(self, pos: T) -> T:
        if self.unfrozen_idx.shape == pos.shape:
            return pos
        else:
            return pos[self.unfrozen_idx]
        # return (pos.reshape(-1, 3)[self.unfrozen_idx]).reshape(-1)

    def batch_remove_frozen_positions(self, poss: List[T]) -> List[T]:
        r = []
        for i in poss:
            if self.unfrozen_idx.shape == i.shape:
                r.append(i)
            else:
                r.append(i[self.unfrozen_idx])
        return r
    def removed_frozen_force(self, force: T) -> T:
        if self.unfrozen_idx.shape == force.reshape(-1).shape:
            return force
        else:
            return force.reshape(-1)[self.unfrozen_idx]
        #return (force.reshape(-1, 3)[self.unfrozen_idx]).reshape(-1)

    def batch_remove_frozen_force(self, force: T) -> T:
        force = force.reshape(-1,len(self.atoms)*3)
        if self.unfrozen_idx.shape == force.shape[1]:
            return force
        else:
            return force[:,self.unfrozen_idx]

    def frozen_force_to_full_force(self, force: T) -> np.ndarray:
        # NOTE(deh): This probably shouldn't be here
        f = np.zeros(len(self.atoms) * 3)
        f[self.unfrozen_idx] = force
        return f.reshape(-1, 3)

    def set_unfrozen_position(self, positions) -> np.ndarray:
        # NOTE(deh): This probably shouldn't be here
        p = self.atoms.get_positions().flatten()
        p[self.unfrozen_idx] = positions
        return p

