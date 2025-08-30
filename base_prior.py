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
import threading
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

from ase.atoms import Atoms
from jax import Array
import torch
from typing import *

from madgp.gplib.madgp_atoms import MADGPAtoms

# =============================================================================
# Base class
# =============================================================================

T = TypeVar('T', Array, torch.Tensor)


class MADGPPrior(Generic[T]):
    def __init__(self, numlib, prior_func):
        self.numlib = numlib
        self.prior_func_ = prior_func
        self.prior_func = lambda atoms_x, x: self.prior_func_(atoms_x.atoms, x)
        self.shift_value = 0.0
        self.update_prior_flag = True

    @abstractmethod
    def potential_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        """Evaluate the potential function at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            float: energy
        """
        raise NotImplementedError

    def potential_val_vec(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        return self.numlib.hstack([self.potential_val(a, x) for a, x in zip(atoms_X, X)])

    @abstractmethod
    def potential_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        """Evaluate the gradient of the potential function at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            T: [d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        raise NotImplementedError

    def potential_grad_vec(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        return self.numlib.hstack([self.potential_grad(a, x) for a, x in zip(atoms_X, X)])

    def potential_vec(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        return self.numlib.hstack([self.potential(a, x) for a, x in zip(atoms_X, X)])

    def threading_potential_vec(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        def get_mu_thread(atoms_x, x):
            # NOTE  not all prior are thread safe
            return self.numlib.numpy(self.potential_vec([atoms_x], [x]))
        r_results = []
        with ThreadPoolExecutor() as executor:
            tasks = [executor.submit(get_mu_thread, atoms_x, x) for atoms_x, x in zip(atoms_X, X)]

            for i, future in enumerate(as_completed(tasks)):
                thread_result = future.result()
                r_results += [self.numlib.array(thread_result)]
        return self.numlib.hstack(r_results)

    @abstractmethod
    def potential(self, atoms_x: MADGPAtoms, x: T) -> T:
        """Evaluate the potential function and its gradient at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            T: [energy, d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        raise NotImplementedError

    @abstractmethod
    def set_prior(self, prior_func: Callable[[Atoms, T], T], shift: Union[float, None] = None) -> None:
        raise NotImplementedError


    def cleanup(self):
        if hasattr(self, '_potential'):
            del self._potential
        if hasattr(self, 'prior_func'):
            del self.prior_func
        if hasattr(self, 'prior_func_'):
            del self.prior_func_