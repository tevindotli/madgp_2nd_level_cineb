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


from typing import *

from ase.atoms import Atoms
import numpy as np
import torch
from torch import Tensor

from madgp.gplib.numlib import TorchNumLib
from madgp.gplib.utils import jacobian
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.prior.base_prior import MADGPPrior


# =============================================================================
# Base class
# =============================================================================

class TorchMADGPPrior(MADGPPrior[Tensor]):
    def __init__(self, prior_func):
        self.prior_func = lambda atoms_x, x: torch.sum(torch.zeros(1) * x) + prior_func(atoms_x.atoms, x)
        MADGPPrior.__init__(self, TorchNumLib, prior_func)

    def potential_val(self, atoms_x: MADGPAtoms, x: Tensor) -> float:
        """Evaluate the potential function at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            float: energy
        """
        return self.prior_func(atoms_x, x)

    def potential_grad(self, atoms_x: MADGPAtoms, x: Tensor) -> Tensor:
        """Evaluate the gradient of the potential function at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            T: [d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        x_p = x.detach().clone().requires_grad_()
        y = self.prior_func(atoms_x, x_p)
        return jacobian(y, x_p)

    def potential(self, atoms_x: MADGPAtoms, x: Tensor) -> Tensor:
        """Evaluate the potential function and its gradient at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            T: [energy, d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        x_p = x.detach().clone().requires_grad_()
        y = self.prior_func(atoms_x, x_p)
        grad_x = jacobian(y, x_p)
        return torch.cat([Tensor([y]), grad_x])

    def set_prior(self, prior_func: Callable[[Atoms, Tensor], Tensor], shift: Union[float, None] = None) -> None:
        """Set the prior function.

        Args:
            prior_func (Callable[[Atoms, Tensor], Tensor]):
            shift (float) shift prior to new level. f'(x)=f(x)+shift
        """
        # NOTE(deh): need all this craziness to propagate requires_grad
        self.prior_func = lambda atoms_x, x: torch.sum(torch.zeros(1) * x) + prior_func(atoms_x.atoms, x)


# =============================================================================
# Value-only Prior
# =============================================================================

class TorchValuePrior(TorchMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Tensor], Tensor]) -> None:
        self.prior_func = prior_func
        TorchMADGPPrior.__init__(self, prior_func)


# =============================================================================
# Grad-only Prior
# =============================================================================

class TorchGradPrior(TorchMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Tensor], Tensor]) -> None:
        self.prior_func = prior_func
        TorchMADGPPrior.__init__(self, prior_func)


# =============================================================================
# Value + Grad Prior
# =============================================================================

class TorchValueGradPrior(TorchMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Tensor], Tensor]) -> None:
        TorchMADGPPrior.__init__(self, prior_func)
