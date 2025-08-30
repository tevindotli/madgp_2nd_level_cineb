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

from scipy.optimize import Bounds

from madgp.gplib.gp_pes import GPPES, Strategy
from madgp.gplib.kernel.torch_base_kernel import TorchValueGradKernel
from madgp.gplib.kernel.jax_base_kernel import JaxValueGradKernel
from madgp.gplib.prior.external import MorsePrior, ExternalPrior
from madgp.gplib.prior.torch_base_prior import TorchValueGradPrior
from madgp.gplib.prior.jax_base_prior import JaxValueGradPrior, JaxInternalPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import bond_length_check

T = TypeVar('T', Array, torch.Tensor)
logger = logging.getLogger(__name__)

class EnergyForceInternalGPPES(GPPES):
    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior],
                 kernel_func: Callable[[float, Atoms, Atoms, T, T], T],
                 numlib=JaxNumLib,
                 update_prior_strategy: Strategy = 'maximum',
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: Tuple[Union[float, T], Union[float, T]] = (1.0, 1.0),
                 avoid_close_atom: bool = False,
                 search_cartesian=np.inf):

        if not (isinstance(prior_func, types.FunctionType)
                or isinstance(prior_func, GPPES)
                or issubclass(type(prior_func), ExternalPrior)):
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
            jax_prior = JaxInternalPrior(cast(Callable[[Atoms, Array], Array], prior_func))
            jax_kernel = JaxValueGradKernel(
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
            # TODO
            torch_prior = TorchValueGradPrior(
                prior_func=cast(Callable[[Atoms, torch.Tensor], torch.Tensor], prior_func))
            torch_kernel = TorchValueGradKernel(kernel_func=kernel_func)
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
        self.search_cartesian = search_cartesian

    def train(self, atoms_X: List[MADGPAtoms], X: T, Y: T, noise: Union[float, None] = None,
              f_inc_cholesky=False, cg=False) -> None:
        """Compute posterior:
            f ~ GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T)
            GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (T): The matrix of points to evaluate the GP at.
            Y (T): The values at X.
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X
        self.gp_xyz = X
        n, D = self.gp_xyz.shape

        # Compute the kernel matrix
        K = self.kernel.kernel_matrix(self.gp_atoms, X)

        # Regularize the kernel matrix
        if noise is not None:
            self.val_noise = noise
        regularization = self.numlib.diag(self.numlib.array(n * ([self.val_noise ** 2] + D * [self.grad_noise ** 2])))
        K += regularization

        # Solve the linear system
        X_xyz = self.numlib.array([x.atoms.get_positions().reshape(-1) for x in self.gp_atoms])
        b = (Y.flatten() - self.prior.potential_vec(self.gp_atoms, X_xyz)).reshape(-1, 1)
        if cg:
            self.gp_weights = self.numlib.cg_solve(K, b)
        else:
            if f_inc_cholesky and self.L is not None and D + 1 == b.shape[0] - self.L.shape[0]:
                self.L, self.gp_weights = self.numlib.incremental_cholesky_solve(K, self.L, b)
            else:
                self.L, self.gp_weights = self.numlib.cholesky_solve(K, b)

    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        e, grad_e = self.predict(atoms_x, x)
        return e

    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        e, grad_e = self.predict(atoms_x, x)
        return grad_e

    def predict(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        """Compute posterior predictive:
            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            x (numlib.Array[D]): current geometry

        Returns:
            numlib.Array[1+D]: g(x), dg(x)/x
        """
        p = x.copy()
        x_xyz = atoms_x.internal_adapter.q_to_xyz(self.last_x, p)
        self.last_x = x_xyz.copy()
        k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, p, self.gp_xyz)
        f_kernel = (k @ self.gp_weights).squeeze()
        f_prior = self.prior.potential_vec([atoms_x], x_xyz.reshape(1, -1))
        f = f_kernel + f_prior
        self.total_prior_calls += 1
        return f[0], f[1:]

    def predict_xyz(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        """Compute posterior predictive:
            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            x (numlib.Array[D]): current geometry

        Returns:
            numlib.Array[1+D]: g(x), dg(x)/x
        """
        self.prior: JaxInternalPrior  # jax only
        q = atoms_x.internal_adapter.get_q_values(x.reshape(-1, 3))
        k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, q, self.gp_xyz)
        f_kernel = (k @ self.gp_weights).squeeze()
        f_prior = self.prior.potential_vec_xyz([atoms_x], [x])
        f_kernel_grad_xyz = atoms_x.internal_adapter.f_q_to_xyz(f_kernel[1:], x.reshape(-1, 3))
        f = f_kernel_grad_xyz + f_prior[1:]
        e = f_kernel[0] + f_prior[0]
        self.total_prior_calls += 1
        return e, f

    # TODO
    def minimize(self, atoms_x: MADGPAtoms, r0: np.ndarray, fmax: float) -> np.ndarray:
        """Find minima on GP starting at r0.

        Args:
            fmax[float]: f_max converge threshold for surrogate minimizer
            r0 ([type]): Point to search from.

        Returns:
            np.ndarray: Found minima on GP surrogate.
        """

        # Minimize
        self.last_x = atoms_x.internal_adapter.q_to_xyz(atoms_x.atoms.get_positions(), r0)

        def acquisition(r: np.ndarray) -> Tuple[np.float64, np.ndarray]:
            logger.debug(f'SPES search @ {r}')
            e, grad_e = self.predict(atoms_x, self.numlib.array(r))
            return e, self.numlib.numpy(grad_e)

        # Note(Chong): ftol disabled here since Energy of QM system is arbitrary, so deltaE/E should not be used.
        # we use 0.1 * max(g_r-1), 0.1 max force from last QM solver. 1e-2~1e-4 is the clip range for SPES optimizer.
        # r_bounds = r0.copy()
        # l_bounds = r_bounds-np.clip(0.3, 2, fmax*10)
        # u_bounds = r_bounds+np.clip(0.3, 2, fmax*10)
        # bounds = Bounds(l_bounds,u_bounds)
        result = sp.optimize.minimize(acquisition, r0,
                                      method='L-BFGS-B',
                                      jac=True,
                                      options={'gtol': np.clip(1e-6, 1e-3, fmax),
                                               'ftol': 1e-18,
                                               'maxls': 50,
                                               },
                                      bounds=atoms_x.internal_adapter.bounds
                                      )
        if not result.success:
            logger.warning(f'The minimization of the SPES has not converged with L-BFGS-B:{result.message}')
            self.bad_prior_flag = True
        logger.debug(f'surrogate PES search : \n {result}')
        return result.x

    def minimize_xyz(self, atoms_x: MADGPAtoms, r0: np.ndarray, fmax: float) -> np.ndarray:
        """Find minima on GP starting at r0.

        Args:
            fmax[float]: f_max converge threshold for surrogate minimizer
            r0 ([type]): Point to search from.

        Returns:
            np.ndarray: Found minima on GP surrogate.
        """

        # Minimize
        def acquisition(r: np.ndarray) -> Tuple[np.float64, np.ndarray]:
            e, grad_e = self.predict_xyz(atoms_x, self.numlib.array(r))
            return e, self.numlib.numpy(grad_e)

        # Note(Chong): ftol disabled here since Energy of QM system is arbitrary, so deltaE/E should not be used.
        # we use 0.1 * max(g_r-1), 0.1 max force from last QM solver. 1e-2~1e-4 is the clip range for SPES optimizer.
        # r_bounds = r0.copy()
        # l_bounds = r_bounds-np.clip(0.2, 1, fmax*2)
        # u_bounds = r_bounds+np.clip(0.2, 1, fmax*2)
        # bounds = Bounds(l_bounds,u_bounds)
        result = sp.optimize.minimize(acquisition, r0,
                                      method='L-BFGS-B',
                                      jac=True,
                                      options={'gtol': np.clip(1e-5, 1e-3, fmax),
                                               'ftol': 1e-18,
                                               'maxls': 50,
                                               },
                                      # bounds=atoms_x.internal_adapter.bounds
                                      )
        if not result.success:
            logger.warning(f'The minimization of the SPES has not converged with L-BFGS-B:{result.message}')
            self.bad_prior_flag = True
        logger.debug(f'surrogate PES search : \n {result}')
        return result.x
