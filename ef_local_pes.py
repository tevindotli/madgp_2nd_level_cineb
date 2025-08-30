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

from jax.experimental import sparse

from madgp.geoopt.internal_coord.utils import timeit
from madgp.gplib.gp_pes import GPPES, Strategy
from madgp.gplib.kernel.torch_base_kernel import TorchValueGradKernel
from madgp.gplib.kernel.jax_base_kernel import JaxValueGradKernel
from madgp.gplib.localgp_utils import X_to_Rho, generate_sub_l
from madgp.gplib.prior.external import MorsePrior, ExternalPrior
from madgp.gplib.prior.torch_base_prior import TorchValueGradPrior
from madgp.gplib.prior.jax_base_prior import JaxValueGradPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import bond_length_check, prior_vec_remove_frozen

T = TypeVar('T', Array, torch.Tensor)


class EFLocalPES(GPPES[T]):
    """
    Energy Force Local PES, ref: GAP[10.1103/PhysRevLett.104.136403] see SI
    """

    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior],
                 kernel_func: Callable[[Atoms, Atoms, T, T, Tuple], T],
                 partition_idx: List[List[int]],
                 numlib=JaxNumLib,
                 update_prior_strategy: Strategy = 'maximum',
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: Tuple[Union[float, Sequence], Union[float, Sequence]] = (1.0, 1.0),
                 ):

        if not isinstance(prior_func, types.FunctionType):
            raise TypeError(f'Expected function or GPPES for prior_func but found {type(prior_func)} instead ...')
        if not isinstance(kernel_func, types.FunctionType):
            raise TypeError(f'Expected function for kernel_func but found {type(kernel_func)} instead ...')
        if not (numlib is JaxNumLib or numlib is TorchNumLib):
            raise ValueError(f'Numeric libary {numlib} does not exist.')
        if not isinstance(val_noise, float):
            raise TypeError(f'Expected float for val_noise but found {type(val_noise)} instead ...')
        if not isinstance(grad_noise, float):
            raise TypeError(f'Expected float for grad_noise but found {type(grad_noise)} instead ...')
        if not (isinstance(hyper_parameters, (float, Sequence))):
            raise TypeError(
                f'Expected float or Sequence for length_scale but found {type(hyper_parameters)} instead ...')

        self.prior_func = prior_func  # x1  x2  a1    a2  var l
        self.kernel_func = kernel_func  # type: Callable[[T, T, Atoms, Atoms, T, Tuple], T]

        if numlib == JaxNumLib:
            jax_prior = JaxValueGradPrior(cast(Callable[[Atoms, Array], Array], prior_func))
            jax_kernel = JaxValueGradKernel(
                kernel_func=kernel_func)
            GPPES.__init__(cast(GPPES[Array], self),
                           numlib,
                           prior=jax_prior,
                           kernel=jax_kernel,
                           prior_func=prior_func,
                           update_prior_strategy=update_prior_strategy,
                           val_noise=val_noise,
                           grad_noise=grad_noise,
                           avoid_close_atom=False)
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
                           avoid_close_atom=False)

        self.set_hyps(hyper_parameters)
        self.partition_idx = partition_idx
        self.l_sub_matrix = np.array([])
        self.pad_size = max([len(idxs) for idxs in partition_idx]) * 3 + 1

    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None,
              f_inc_cholesky=False, inc_kernel=True, cg=False,use_sparse=None,) -> None:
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

        self.l_sub_matrix = generate_sub_l(atoms_X[0].atoms, self.partition_idx).T
        eye = self.numlib.eye(len(atoms_X))
        if(use_sparse is None and len(atoms_X)*len(atoms_X[0].atoms) > 2000) or use_sparse == True :
            self.l_sub_matrix = sparse.BCOO.fromdense(self.l_sub_matrix)
            eye = sparse.BCOO.fromdense(eye)
            L = self.numlib.kron_sparse(eye, self.l_sub_matrix)
        else:
            L = np.kron(eye, self.l_sub_matrix)
        Rho, Rho_atoms = X_to_Rho(X, atoms_X, self.partition_idx)
        # k_xx_diag = self.numlib.diag(
        #     self.kernel.kernel_matrix2_isotropic(Rho_atoms[:1], Rho_atoms[:1], Rho[:1], Rho[:1],
        #                                          padding_size=self.pad_size))
        # k_nn_diag = self.numlib.repeat(k_xx_diag, len(Rho))
        Rho_m, Rho_atoms_m = self.calc_kmn(Rho, Rho_atoms)
        self.gp_atoms_m = Rho_atoms_m
        self.gp_xyz_m = Rho_m
        # Compute the kernel matrix
        K_mm = self.kernel.kernel_matrix2_isotropic(Rho_atoms_m, Rho_atoms_m, Rho_m, Rho_m,
                                                    incremental=inc_kernel,
                                                    padding_size=self.pad_size)
        if len(Rho_m) == len(Rho):
            K_mn = K_mm  # if no sparse
        else:
            K_mn = self.kernel.kernel_matrix2_isotropic(Rho_atoms_m, Rho_atoms, Rho_m, Rho, padding_size=self.pad_size)
        K_nm = K_mn.T

        # Regularize the kernel matrix
        if noise is not None:
            self.val_noise = noise

        # Subtract mean
        Y_p = self.numlib.concatenate([self.numlib.array(y) for y in Y])
        X_full = [self.numlib.array(atoms_x.set_unfrozen_position(self.numlib.numpy(xyz))) for xyz, atoms_x in
                  zip(X, atoms_X)]
        mu_p = self.batched_prior(self.gp_atoms, X_full)
        mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X))
        b = (Y_p - mu_p_frozen).reshape(-1, 1)
        # k_mm_inv = self.numlib.inv(K_mm + self.numlib.diag(noise))
        A = self.val_noise**2  # note if m strictly \in M, then A = noise. # TODO figure out how to do otherwise without K_nn
        A_inv = 1 / A  # avoid form NxN matrix by einsum
        right_side = K_mn@L@b*A_inv
        left_side = K_mm + (K_mn @ L)@(L.T *A_inv @ K_nm) # note avoid L@L.T this is huge
        diag_idx = self.numlib.diag_indices(left_side)
        left_side = self.numlib.element_addition(left_side, diag_idx, self.val_noise**2)
        # Solve the linear system
        if cg:
            self.gp_weights = self.numlib.cg_solve(left_side, right_side)
        else:
            D = self.pad_size
            if f_inc_cholesky and self.L is not None and D + 1 == b.shape[0] - self.L.shape[0]:
                self.L, self.last_col_idx, self.gp_weights = self.numlib.incremental_cholesky_solve(left_side, self.L,
                                                                                                    self.last_col_idx,
                                                                                                    right_side)
            else:
                self.L, self.gp_weights = self.numlib.cholesky_solve(left_side, right_side)
                self.last_col_idx = [0, self.L.shape[0]]

    def calc_kmn(self, Rho, Rho_Atoms) -> Tuple[List[T], List[MADGPAtoms]]:
        """
        Compute sparse kernel matrix K_{mn} for SoR. Overwrite this method to customize how to select subset.
        Vanilla version return exact K for non-sparse K.
        keep Rho_m and Rho_Atoms_m remain incremental to use in incremental GP
        , otherwise turn off incremental training
        :param Rho:
        :param Rho_Atoms:
        :return: Rho_m, Rho_atoms_m : sub-data
        """
        return Rho, Rho_Atoms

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
        # x_removed_frozen = atoms_x.removed_frozen_positions(x)
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        # print(x.shape, x_removed_frozen.shape)
        # k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.gp_xyz)
        rho, rho_atoms = X_to_Rho([x], [atoms_x], self.partition_idx)
        k = self.kernel.kernel_matrix2_isotropic(rho_atoms, self.gp_atoms_m, rho, self.gp_xyz_m,
                                                 padding_size=self.pad_size)

        f_kernel = (k @ self.gp_weights).squeeze() @ self.l_sub_matrix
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
            log_likelihood_gradient_dims = []
            # analytical gradient
            k_grad = self.kernel.kernel_theta_derivative(atoms_X, X, theta)
            inner_term = (alpha @ alpha.T)
            # K_inv = jnp.linalg.inv(k + 1e-6 * jnp.eye(len(y)))
            K_inv = self.numlib.cholesky_solve_only(L, self.numlib.eye(k.shape[0]))
            inner_term -= K_inv
            for i_th_grad in k_grad:
                # save memory by not calculating the full matrix
                log_likelihood_gradient_dims += [0.5 * self.numlib.einsum("ij,jil->l", inner_term, i_th_grad)]
                # last dimension is the gradient vector of hyps

            return log_likelihood, log_likelihood_gradient_dims
        else:
            return log_likelihood


class EFLocalSoRPES(EFLocalPES):
    def calc_kmn(self, Rho, Rho_Atoms) -> Tuple[List[T], List[MADGPAtoms]]:
        """
        naive SoR, use kernel value determine kernel distance for duplicate
        :param Rho:
        :param Rho_Atoms:
        :return: Rho_m, Rho_atoms_m : sub-data
        """
        Rho_m = Rho[:1]
        Rho_Atoms_m = Rho_Atoms[:1]
        kss = self.kernel.kernel_value_isotropic(Rho_Atoms_m, Rho_Atoms_m, Rho_m, Rho_m)[0, 0]
        for rho, rho_atoms in zip(Rho[1:], Rho_Atoms[1:]):
            ks = self.kernel.kernel_value_isotropic([rho_atoms], Rho_Atoms_m, [rho], Rho_m)
            if ks.max() < 0.995 * kss:
                Rho_m += [rho]
                Rho_Atoms_m += [rho_atoms]
            else:
                pass
        return Rho_m, Rho_Atoms_m
