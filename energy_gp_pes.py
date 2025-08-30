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


from ase.atoms import Atoms
from jax import Array
import logging
import numpy as np
import scipy as sp
import torch
import types
from typing import *

from madgp.gplib.gp_pes import GPPES
from madgp.gplib.kernel.torch_base_kernel import TorchValueKernel
from madgp.gplib.kernel.jax_base_kernel import JaxValueKernel
from madgp.gplib.prior.torch_base_prior import TorchValuePrior
from madgp.gplib.prior.jax_base_prior import JaxValuePrior
from madgp.gplib.prior.external import ExternalPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib


T = TypeVar('T', Array, torch.Tensor)

logger = logging.getLogger(__name__)

class EnergyGPPES(GPPES):
    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior],
                 kernel_func: Callable[[float, Atoms, Atoms, T, T], T],
                 numlib=JaxNumLib,
                 update_prior_strategy: str = 'maximum',
                 val_noise: float=0.002,
                 grad_noise: float=0.005,
                 hyper_parameters: Tuple[Union[float, T], Union[float, T]] = (1.0, 1.0),
                 avoid_close_atom: bool=False):
        if not (isinstance(prior_func, types.FunctionType)
                or isinstance(prior_func, GPPES)
                or isinstance(prior_func, ExternalPrior)):

            raise TypeError(f'Expected function or GPPES for prior_func but found {type(prior_func)} instead ...')
        if not isinstance(kernel_func, types.FunctionType):
            raise TypeError(f'Expected function for kernel_func but found {type(kernel_func)} instead ...')
        if not (numlib is JaxNumLib or numlib is TorchNumLib):
            raise ValueError(f'Numeric libary {numlib} does not exist.')
        if not isinstance(val_noise, float):
            raise TypeError(f'Expected float for val_noise but found {type(val_noise)} instead ...')
        if not isinstance(grad_noise, float):
            raise TypeError(f'Expected float for grad_noise but found {type(grad_noise)} instead ...')
        if not isinstance(hyper_parameters, Tuple):
            raise TypeError(f'Expected float for length_scale but found {type(hyper_parameters)} instead ...')
        if avoid_close_atom:
            raise NotImplementedError(f'avoid_close_atom not implemented yet ...')

        self.prior_func = prior_func
        self.kernel_func = kernel_func    # type: Callable[[float, Atoms, Atoms, T, T], T]

        if numlib == JaxNumLib:
            jax_prior = JaxValuePrior(prior_func=cast(Callable[[Atoms, Array], Array], prior_func))
            jax_kernel = JaxValueKernel(kernel_func=cast(Callable[[float, Atoms, Atoms, Array, Array], Array], kernel_func))
            GPPES.__init__(cast(GPPES[Array], self),
                           numlib,
                           prior=jax_prior,
                           kernel=jax_kernel,
                           prior_func=prior_func,
                           update_prior_strategy=update_prior_strategy,
                           val_noise=val_noise,
                           grad_noise=grad_noise,
                           avoid_close_atom=avoid_close_atom)
        else:
            torch_prior = TorchValuePrior(prior_func=prior_func)
            torch_kernel = TorchValueKernel(kernel_func=kernel_func)
            GPPES.__init__(cast(GPPES[torch.Tensor], self),
                           numlib,
                           prior=torch_prior,
                           prior_func=prior_func,
                           update_prior_strategy=update_prior_strategy,
                           kernel=torch_kernel,
                           val_noise=val_noise,
                           grad_noise=grad_noise,
                           avoid_close_atom=avoid_close_atom)

        self.set_hyps(hyper_parameters)


    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: float=None, f_inc_cholesky: bool=False) -> None:
        """Compute posterior:
            f ~ GP(prior, kernel)
            GP(prior, kernel) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X
        self.gp_xyz = X

        # Compute kernel matrix
        K = self.kernel.kernel_matrix(self.gp_atoms, X)

        # Regularize kernel matrix
        if noise is not None:
            self.val_noise = noise  # Set noise attribute to a different value
        regularization = self.numlib.diag(self.numlib.array([self.val_noise ** 2 for atoms_x in self.gp_atoms]))
        K += regularization

        # Solve the linear system
        Y_p = Y_p = self.numlib.array(Y)
        # mu_p = self.numlib.concatenate([x.reshape(-1)[0:1] for x in self.prior.prior_ls(self.gp_atoms, X)])
        mu_p = self.prior.potential_val_vec(atoms_X, X)
        b: T = (Y_p - mu_p).reshape(-1, 1)
        if f_inc_cholesky and self.L is not None:
            self.L, self.last_col_idx, self.gp_weights = self.numlib.incremental_cholesky_solve(K, self.L, self.last_col_idx, b)
        else:
            self.L, self.gp_weights = self.numlib.cholesky_solve(K, b)
            self.last_col_idx = [0, self.L.shape[0]]

    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        # Compute surrogate posterior energy
        # y = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x, self.gp_xyz) @ self.gp_weights + self.prior.prior_flat([atoms_x], [x])[0]
        y = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x, self.gp_xyz) @ self.gp_weights + self.prior.potential_val(atoms_x, x)
        return y.reshape(-1)[0]

    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        N = len(self.gp_xyz)
        # Compute surrogate posterior gradient
        kX = self.numlib.stack([self.kernel.kernel_grad_arg1(atoms_x, self.gp_atoms[i], x, self.gp_xyz[i]) for i in range(N)])
        mu_p = self.prior.potential_grad(atoms_x, x)
        grad_y = self.gp_weights.reshape(1, -1) @ kX + mu_p.reshape(1, -1)

        return grad_y.reshape(-1)

    def predict(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        """Compute posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        return self.predict_val(atoms_x, x), self.predict_grad(atoms_x, x)
