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

from madgp.gplib.gp_pes import GPPES, Strategy
from madgp.gplib.kernel.torch_base_kernel import TorchGradKernel
from madgp.gplib.kernel.jax_base_kernel import JaxGradKernel
from madgp.gplib.prior.torch_base_prior import TorchGradPrior
from madgp.gplib.prior.jax_base_prior import JaxGradPrior
from madgp.gplib.prior.external import MorsePrior, ExternalPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import bond_length_check, prior_vec_remove_frozen

logger = logging.getLogger(__name__)
T = TypeVar('T', Array, torch.Tensor)


class ForceGPPES(GPPES):
    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior],
                 kernel_func: Callable[[float, Atoms, Atoms, T, T], T],
                 numlib=JaxNumLib,
                 update_prior_strategy: Strategy = 'maximum',
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: Tuple[Union[T, float], Union[T, float]] = (1.0, 1.0),
                 avoid_close_atom: bool = False):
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
        if not isinstance(hyper_parameters, tuple):
            raise TypeError(f'Expected float for length_scale but found {type(hyper_parameters)} instead ...')
        if not isinstance(avoid_close_atom, bool):
            raise TypeError(f'Expected bool for avoid_close_atom but found {type(avoid_close_atom)} instead ...')

        self.prior_func = prior_func
        self.kernel_func = kernel_func  # type: Callable[[float, Atoms, Atoms, T, T], T]

        if numlib == JaxNumLib:
            jax_prior = JaxGradPrior(prior_func=cast(Callable[[Atoms, Array], Array], prior_func))
            jax_kernel = JaxGradKernel(
                kernel_func=cast(Callable[[MADGPAtoms, MADGPAtoms, Array, Array, Tuple], Array], kernel_func))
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
            torch_prior = TorchGradPrior(prior_func=prior_func)
            torch_kernel = TorchGradKernel(kernel_func=kernel_func)
            GPPES.__init__(cast(GPPES[torch.Tensor], self),
                           numlib,
                           prior=torch_prior,
                           kernel=torch_kernel,
                           prior_func=prior_func,
                           update_prior_strategy=update_prior_strategy,
                           val_noise=val_noise,
                           grad_noise=grad_noise,
                           avoid_close_atom=avoid_close_atom)

        self.set_hyps(hyper_parameters)

    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None,
              f_inc_cholesky: bool = False) -> None:
        """Compute posterior:
            f ~ GP(grad prior, grad^T kernel grad)
            GP(grad prior, grad^T kernel grad) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X
        self.gp_xyz = X
        X_full = [self.numlib.array(atoms_x.set_unfrozen_position(xyz)) for xyz, atoms_x in zip(X, atoms_X)]
        # Compute the kernel matrix
        K = self.kernel.kernel_matrix(self.gp_atoms, X)

        # Regularize the kernel matrix
        if noise is not None:
            self.val_noise = noise
        regularization = self.numlib.diag(self.numlib.concatenate(
            [self.numlib.array(atoms_x.dof * [self.grad_noise ** 2]) for atoms_x in self.gp_atoms]))
        K += regularization

        # Solve the linear system
        Y_p = self.numlib.concatenate(Y)
        mu_p = self.prior.potential_grad_vec(self.gp_atoms, X_full)
        mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X, force_only=True))
        b = (Y_p - mu_p_frozen).reshape(-1, 1)
        if f_inc_cholesky and self.L is not None:
            self.L, self.last_col_idx, self.gp_weights = self.numlib.incremental_cholesky_solve(K, self.L,
                                                                                                self.last_col_idx, b)
        else:
            self.L, self.gp_weights = self.numlib.cholesky_solve(K, b)
            self.last_col_idx = [0, self.L.shape[0]]

    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        # NOTE(deh): compute integral by using anti-derivative
        D = atoms_x.dof
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        weights = self.gp_weights.reshape(-1, D)
        N = weights.shape[0]
        e_kernel = self.numlib.sum(self.numlib.array(
            [self.numlib.dot(self.kernel.kernel_grad_arg2(atoms_x, self.gp_atoms[i], x, self.gp_xyz[i]), weights[i, :])
             for i in range(N)]))
        e_prior = self.prior.potential_val(atoms_x, x_full)
        return e_kernel + e_prior

    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x, self.gp_xyz)
        # return (k @ self.gp_weights).squeeze() + self.prior.prior_flat([atoms_x], [x])
        g_kernel = (k @ self.gp_weights).squeeze()
        g_prior = atoms_x.removed_frozen_force(self.prior.potential_grad_vec([atoms_x], [x_full]))
        return g_kernel + g_prior

    def predict(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        """Compute posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x

        Note re-training may change the "absolute" value of prediction of other points.
        """
        if self.avoid_close_atom:
            if self.numlib == TorchNumLib:
                raise NotImplementedError('Torch Not implemented yet.')
            if not atoms_x.frozen_index:
                bond_length_reasonble = bond_length_check(x)
                if not bond_length_reasonble:
                    prior = MorsePrior()
                    e = self.predict_val(atoms_x, atoms_x.atoms.get_positions().reshape(-1))
                    f = prior.get_gradient(atoms_x, x)
                    return e + 10, f
        g = self.predict_grad(atoms_x, x)
        e = self.predict_val(atoms_x, x)
        self.total_prior_calls += 1
        # logger.debug(f'SPES_Energy:{e}'
        #              f'\nSPES_Gradient_max:{max(g)}')
        # g = self.numlib.array(atoms_x.frozen_force_to_full_force(g).flatten())
        return e, g
