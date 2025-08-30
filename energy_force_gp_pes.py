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
import time
import numpy as np
from ase.atoms import Atoms
from jax import Array
import torch
import types
from typing import *

from madgp.geoopt.internal_coord.utils import timeit
from madgp.gplib.gp_pes import GPPES, Strategy
from madgp.gplib.kernel.torch_base_kernel import TorchValueGradKernel
from madgp.gplib.kernel.jax_base_kernel import JaxValueGradKernel
from madgp.gplib.prior.external import MorsePrior, ExternalPrior
from madgp.gplib.prior.torch_base_prior import TorchValueGradPrior
from madgp.gplib.prior.jax_base_prior import JaxValueGradPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import bond_length_check, prior_vec_remove_frozen
import logging

logger = logging.getLogger(__name__)
T = TypeVar('T', Array, torch.Tensor)


class EnergyForceGPPES(GPPES):
    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior],
                 kernel_func: Callable[[Atoms, Atoms, T, T, Tuple], T],
                 numlib=JaxNumLib,
                 update_prior_strategy: Strategy = 'maximum',
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: Sequence = [1.0, 1.0],
                 avoid_close_atom: bool = False):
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
        if not (isinstance(hyper_parameters, float) or hasattr(hyper_parameters, '__len__')):
            raise TypeError(f'Expected float or Sequence for length_scale but found {type(hyper_parameters)} instead ...')
        if not isinstance(avoid_close_atom, bool):
            raise TypeError(f'Expected bool for avoid_close_atom but found {type(avoid_close_atom)} instead ...')

        self.prior_func = prior_func  # x1  x2  a1    a2  var l
        self.kernel_func = kernel_func  # type: Callable[[T, T, Atoms, Atoms, T, Tuple], T]

        if numlib == JaxNumLib:
            jax_prior = JaxValueGradPrior(cast(Callable[[Atoms, Array], Array], prior_func))
            jax_kernel = JaxValueGradKernel(
                kernel_func=cast(Callable[[float, Atoms, Atoms, Array, Array], Array], kernel_func))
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
            torch_prior = TorchValueGradPrior(
                prior_func=cast(Callable[[Atoms, torch.Tensor], torch.Tensor], prior_func))
            torch_kernel = TorchValueGradKernel(kernel_func=kernel_func)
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

    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None,
              f_inc_cholesky=False, inc_kernel=True,cg=False) -> None:
        """Compute posterior:
            f ~ GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T)
            GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X.copy()
        self.gp_xyz = X

        # Compute the kernel matrix
        K = self.kernel.kernel_matrix(self.gp_atoms, X, incremental=inc_kernel)

        # Regularize the kernel matrix
        if noise is not None:
            self.val_noise = noise
        # regularization = self.numlib.diag(self.numlib.concatenate(
        #     [self.numlib.array([self.val_noise ** 2] + atoms_x.dof * [self.grad_noise ** 2]) for atoms_x in
        #      self.gp_atoms]))
        # note this patch seems slightly increase the cpu time but save NxN matrix mem
        diag_idx = self.numlib.diag_indices(K)
        K = self.numlib.element_addition(K, diag_idx, self.grad_noise ** 2)
        diag_idx_value = diag_idx[0][::atoms_X[0].dof + 1]
        K = self.numlib.element_addition(K, (diag_idx_value, diag_idx_value),
                                         self.val_noise ** 2 - self.grad_noise ** 2)

        # Subtract mean
        Y_p = self.numlib.concatenate([self.numlib.array(y) for y in Y])
        X_full = [self.numlib.array(atoms_x.set_unfrozen_position(self.numlib.numpy(xyz))) for xyz, atoms_x in
                  zip(X, atoms_X)]
        mu_p = self.batched_prior(self.gp_atoms, X_full)
        #mu_p_frozen = mu_p
        if isinstance(self.prior_func, GPPES):
            print("YES")
            #try:
            #mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X))
            #except:
            mu_p_frozen = mu_p
        else: 
            mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X))
        b = (Y_p - mu_p_frozen).reshape(-1, 1)

        # Solve the linear system
        if cg:
            self.gp_weights = self.numlib.cg_solve(K, b)
        else:
            D = 3 * len(self.gp_atoms[-1].atoms)
            if f_inc_cholesky and self.L is not None and D + 1 == b.shape[0] - self.L.shape[0]:
                self.L, self.last_col_idx, self.gp_weights = self.numlib.incremental_cholesky_solve(K, self.L,
                                                                                                    self.last_col_idx, b)
            else:
                self.L, self.gp_weights = self.numlib.cholesky_solve(K, b)
                self.last_col_idx = [0, self.L.shape[0]]

    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        return self.predict(atoms_x, x)[0]

    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        return self.predict(atoms_x, x)[1]

    def predict(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        """Computes posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        time1 = time.process_time()
        #x_removed_frozen = atoms_x.removed_frozen_positions(x)
        #x_full = self.numlib.array(x) 
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        # print(x.shape, x_removed_frozen.shape)
        #k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.gp_xyz)
        k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x, self.gp_xyz)
        if self.avoid_close_atom:
            if self.numlib == TorchNumLib:
                raise NotImplementedError('Torch Not implemented yet')

            bond_length_reasonble = True
            if not atoms_x.frozen_index:
                bond_length_reasonble = bond_length_check(x)
            if not bond_length_reasonble:
                prior = MorsePrior()
                f = (k @ self.gp_weights).squeeze() + prior.get_energy_gradient(atoms_x, x)
                f_for_e = self.prior.potential_vec([atoms_x], [self.gp_xyz[0]])
                # We use init x0 energy when unreasonable bond length exit
                return f_for_e[0] + 1, f[1:]

        f_kernel = (k @ self.gp_weights).squeeze()
        prior_time_cpu = time.process_time()
        prior_time_wall = time.time()
        f_prior = self.prior.potential_vec([atoms_x], [x_full])
        self.prior_cpu_time += [time.process_time() - prior_time_cpu]
        self.prior_wall_time += [time.time() - prior_time_wall]
        e = f_kernel[0] + f_prior[0]
        # g = f_kernel[1:] + f_prior[1:]
        g = f_kernel[1:] + atoms_x.removed_frozen_force(f_prior[1:])
        # g = self.numlib.array(atoms_x.frozen_force_to_full_force(g).flatten())

        # Book-keeping
        self.total_prior_calls += 1
        self.predict_time += [time.process_time() - time1]
        return e, g

    def batch_predict(self, atoms_X: List[MADGPAtoms], X: List[T]) -> List[Tuple[float, T]]:
        """Computes posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_X (MADGPAtoms): Geometry meta-data.
            X (T): Current geometry with shape given by atoms_x.

        Returns:
            List[Tuple[float, T]]: g(x), dg(x)/x
        """
        # x_removed_frozen = atoms_x.removed_frozen_positions(x)
        X_full = [self.numlib.array(atoms_x.set_unfrozen_position(x)) for x, atoms_x in zip(X, atoms_X)]
        k = self.kernel.kernel_matrix2(atoms_X, self.gp_atoms, X_full, self.gp_xyz)
        f_kernel = (k @ self.gp_weights).squeeze()
        if issubclass(type(self.prior_func), ExternalPrior):
            if self.prior_func.thread_safe:
                f_prior = self.prior.threading_potential_vec(atoms_X, X_full)
            else:
                f_prior = self.prior.potential_vec(atoms_X, X_full)
        else:
            f_prior = self.prior.potential_vec(atoms_X, X_full)
        f_kernel = f_kernel.reshape(len(X), -1)
        f_prior = f_prior.reshape(len(X), -1)
        e = f_kernel[:, 0] + f_prior[:, 0]
        # g = f_kernel[1:] + f_prior[1:]
        g = f_kernel[:, 1:] + atoms_X[0].batch_remove_frozen_force(f_prior[:, 1:])
        # g = self.numlib.array(atoms_x.frozen_force_to_full_force(g).flatten())

        # Book-keeping
        self.total_prior_calls += len(X)

        return [(float(e[i]), g[i]) for i in range(len(X))]

    def _get_prior_thread(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        self.r = self.prior.potential_vec(atoms_X, X)

    def calc_marginal_likelihood(self,
                                 atoms_X: List[MADGPAtoms],
                                 X: List[T],
                                 Y: List[T],
                                 theta,
                                 gradient=False,
                                 prior_subtracted=False) -> Union[T, Tuple[T, Tuple[T]]]:
        """
        Calc the marginal likelihood
        Args:
            prior_subtracted: Y is prior substracted or not,
                                in batch training, we need to subtract prior first to avoid keep calculating prior
            gradient: calculate gradient ,extra O(N ** 2) cost:  N is the dimension of the hyps
            Y: fitting target
            X:
            atoms_X:
            theta:
        Returns:

        """
        y = self.numlib.concatenate([self.numlib.array(y) for y in Y])
        if not prior_subtracted:
            X_full = [self.numlib.array(atoms_x.set_unfrozen_position(self.numlib.numpy(xyz))) for xyz, atoms_x in
                      zip(X, atoms_X)]
            mu_p = self.prior.potential_vec(atoms_X, X_full)
            mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X))
            y -= mu_p_frozen
        y = y.reshape(-1)
        k = self.kernel.kernel_matrix2(atoms_X, atoms_X, X, X, theta)  # not sure calc K and dk/dt will slower or not
        regularization = self.numlib.diag(self.numlib.concatenate(
            [self.numlib.array([self.val_noise ** 2] + atoms_x.dof * [self.grad_noise ** 2]) for atoms_x in
             atoms_X]))
        k += regularization
        L = self.numlib.cholesky(k)
        alpha = self.numlib.cholesky_solve_only(L, y).reshape(-1, 1)
        log_likelihood_dims = -0.5 * y @ alpha
        log_likelihood_dims -= self.numlib.log(self.numlib.diag(L)).sum()
        log_likelihood_dims -= k.shape[0] / 2 * self.numlib.log(2 * self.numlib.pi())
        log_likelihood = log_likelihood_dims.sum()
        if gradient:
            # log_likelihood_gradient_dims = []
            # analytical gradient
            k_grad = self.kernel.kernel_theta_derivative(atoms_X, X, theta)
            inner_term = (alpha @ alpha.T)
            # K_inv = jnp.linalg.inv(k + 1e-6 * jnp.eye(len(y)))
            K_inv = self.numlib.cholesky_solve_only(L, self.numlib.eye(k.shape[0]))
            inner_term -= K_inv
            # for i_th_grad in k_grad:
                # save memory by not calculating the full matrix
            log_likelihood_gradient_dims = 0.5 * self.numlib.einsum("ij,jil->l", inner_term, k_grad)
                # last dimension is the gradient vector of hyps

            return log_likelihood, log_likelihood_gradient_dims
        else:
            return log_likelihood

    def train_use_ase_traj(self, traj: 'ase.io.Trajectory', noise: Union[float, None] = None,
                           f_inc_cholesky=False, inc_kernel=True) -> None:
        """Train the GP using an ASE trajectory.

        Args:
            traj (ase.io.Trajectory): The trajectory to train on.
            noise (Union[float, None], optional): The noise of the GP.
        """

        X_atoms = [MADGPAtoms(atoms) for atoms in traj]
        X = [self.numlib.array(atoms.get_positions().flatten()) for atoms in traj]
        Y = [self.numlib.array([atoms.get_potential_energy(),* -atoms.get_forces().flatten()]) for atoms in traj]
        self.init_prior_strategy()
        self.update_prior(Y, X, X_atoms,)
        self.train(X_atoms, X, Y, noise, f_inc_cholesky, inc_kernel)

    def opt_hyper_parameters_use_ase_traj(self,
                                          traj: "ase.io.Trajectory",
                                          theta0=None,
                                          prior_subtracted=False,
                                          bounds=None,
                                          skip_idx: Optional[Sequence[int]] = (0,),
                                          tol: float = 1e-2,
                                          optimizer: str = 'BFGS',
                                          ) -> None:
        import scipy
        import numpy as np
        """Optimize the hyper-parameters of the GP.

        Args:
           :param skip_idx:
           :param bounds:
           :param prior_subtracted:
           :param traj: The trajectory to train on.
           :param theta0:
        """
        skip_idx = skip_idx or []
        qm_atoms_ls = [MADGPAtoms(atoms) for atoms in traj]
        qm_xyz_ls = [self.numlib.array(atoms.get_positions().flatten()) for atoms in traj]
        qm_energy_grad_ls = [self.numlib.array([atoms.get_potential_energy(), *-atoms.get_forces().flatten()]) for atoms in traj]
        theta0 = theta0 if theta0 is not None else self.kernel.hyp_para
        # len_ls = [len(x) if hasattr(x,'shape') else 1 for x in theta0]
        x0 = self.numlib.hstack(theta0)
        qm_xyz_ls = [self.numlib.array(x) for x in qm_xyz_ls]
        qm_energy_grad_ls = [self.numlib.array(x) for x in qm_energy_grad_ls]

        def f(theta):
            x = self.numlib.array(theta)
            f, grad = self.calc_marginal_likelihood_with_gradient(qm_atoms_ls, qm_xyz_ls,
                                                                            qm_energy_grad_ls, x,
                                                                            prior_subtracted=prior_subtracted)
            logger.debug(f'Optimization of hyperparameters:theta= {x} f = {f}, grad = {grad}')
            grad = np.hstack(grad)
            # for idx in skip_idx:
            grad[skip_idx] = 0
            return -f, -grad

        def gradient_descent(f, x0, learning_rate=1e-4, tol=1e-3, max_iter=1000):
            x = x0
            for i in range(max_iter):
                _, grad = f(x)
                x_new = x - learning_rate * grad
                if np.linalg.norm(grad) < tol:
                    break
                x = x_new
            return x, f(x)
        if optimizer == 'GD':
            x, f = gradient_descent(f, x0, tol=tol)
            logger.info(f'Optimization of hyperparameters:theta= {x} f = {f}')
            return x
        r = scipy.optimize.minimize(f, x0, jac=True, method='SLSQP' if bounds else optimizer, options={'disp': True},
                                    tol=tol
                                    , bounds=bounds)
        if r.success:
            # xf = [r.x[i:i + len_ls[i]] for i in range(len(len_ls))]
            return r.x
        else:
            logger.warning('Optimization of hyperparameters failed, using initial values ...')
            return theta0
