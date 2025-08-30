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

import jax
import jax.numpy as jnp
from ase.atoms import Atoms
from jax import Array
import torch
import types
from typing import *

from madgp.gplib.prior.gppes_prior import PriorType
from madgp.geoopt.internal_coord.utils import timeit
from madgp.gplib.gp_pes import GPPES, Strategy, MultiGPPES
from madgp.gplib.kernel.torch_base_kernel import TorchValueGradKernel
from madgp.gplib.kernel.jax_base_kernel import JaxValueGradKernel
from madgp.gplib.prior.external import MorsePrior, ExternalPrior, ExternalSmartPrior
from madgp.gplib.prior.torch_base_prior import TorchValueGradPrior
from madgp.gplib.prior.jax_base_prior import JaxValueGradPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import prior_vec_remove_frozen, is_partition_need_update, batch_inc_cho_solve, batch_cho_solve
import logging
import numpy as np

logger = logging.getLogger(__name__)
T = TypeVar('T', Array, torch.Tensor)

class EnergyForceRBCMMultiGPPES(MultiGPPES[T]):
    def predict(self, atoms_x: MADGPAtoms, x: T) -> Tuple[float, T]:
        raise NotImplementedError('Use predict_f_df_cov instead\n'
                                  'BCM prediction come with _free_ variance')

    def __init__(self,
                 prior_func: Union[List[PriorType],PriorType],
                 kernel_func: Callable[[Atoms, Atoms, T, T, Tuple], T],
                 num_pes: Optional[int] = None,
                 numlib=JaxNumLib,
                 update_prior_strategy: Union[List[Strategy],Strategy] = 'maximum',
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: Sequence = [1.0, 1.0],
                 max_size: int = 100,
                 heteroscedastic: float = 0.):
        """

        :param prior_func:  Union[List[PriorType],PriorType]
                            List[PriorType * N]: N is number of PES. single PriorType means use same for all PES
                            PriorType = Union[Callable[[Atoms, T], T], 'GPPES[T]', ExternalPrior]
        :param kernel_func: Union[List[Strategy],Strategy]
                                List[Strategy * N]: N is number of PES. single strategy means use same for all PES
        :param numlib:
        :param update_prior_strategy:
        :param val_noise:
        :param grad_noise:
        :param hyper_parameters:
        :param max_size:
        """
        if not isinstance(prior_func, (types.FunctionType, GPPES, ExternalPrior)):
            if hasattr(prior_func, '__len__'):
                for prior in prior_func:
                    if not isinstance(prior, (types.FunctionType, GPPES, ExternalPrior)):
                        raise TypeError(f'Expected function or GPPES for prior_func but found {type(prior)} instead ...')
            elif not isinstance(prior_func, (types.FunctionType, GPPES, ExternalPrior)):
                raise TypeError(f'Expected function or GPPES for prior_func but found {type(prior_func)} instead ...')
        if not isinstance(kernel_func, types.FunctionType):
            raise TypeError(f'Expected function for kernel_func but found {type(kernel_func)} instead ...')
        if not (numlib is JaxNumLib or numlib is TorchNumLib):
            raise ValueError(f'Numeric libary {numlib} does not exist.')
        if not isinstance(val_noise, float):
            raise TypeError(f'Expected float for val_noise but found {type(val_noise)} instead ...')
        if not isinstance(grad_noise, float):
            raise TypeError(f'Expected float for grad_noise but found {type(grad_noise)} instead ...')
        if not hasattr(hyper_parameters, '__len__'):
            raise TypeError(
                f'Expected float or Sequence for length_scale but found {type(hyper_parameters)} instead ...')
        if not isinstance(prior_func, list) or not isinstance(update_prior_strategy, list) and num_pes is None:
            raise ValueError(f'num_pes is required when prior_func or update_prior_strategy is not list')
        prior_func = prior_func if isinstance(prior_func, list) else [prior_func] * num_pes
        update_prior_strategy = update_prior_strategy if isinstance(update_prior_strategy, list) else [update_prior_strategy] * num_pes
        self.kernel_func = kernel_func  # type: Callable[[Atoms, Atoms, T, T, Tuple], T]
        self.max_size = max_size
        self.num_pes = num_pes
        self.partioned_data = []  # [MADGPAtoms, X, Y, L, weights]
        self.f_update = []  # [2, 1, 0, ...]  2 complete training, 1 inc training, 0 no training
        # training need be done when: prior changed, data changed, data added, data removed
        self.old_partioned_data = []
        if numlib == JaxNumLib:
            jax_prior = [JaxValueGradPrior(cast(Callable[[Atoms, Array], Array], prior_func_)) for prior_func_ in prior_func]
            jax_kernel = JaxValueGradKernel(
                kernel_func=cast(Callable[[MADGPAtoms, MADGPAtoms, Array, Array, Tuple], Array], kernel_func))
            MultiGPPES.__init__(cast(MultiGPPES[Array], self),
                                numlib,
                                prior=jax_prior,
                                kernel=jax_kernel,
                                prior_func=prior_func,
                                update_prior_strategy=update_prior_strategy,
                                val_noise=val_noise,
                                grad_noise=grad_noise,
                                avoid_close_atom=False,
                                heteroscedastic=heteroscedastic)
        else:
            raise 'Torch not supported yet'
            # torch_prior = TorchValueGradPrior(
            #     prior_func=cast(Callable[[Atoms, torch.Tensor], torch.Tensor], prior_func))
            # torch_kernel = TorchValueGradKernel(kernel_func=kernel_func)
            # MultiGPPES.__init__(cast(GPPES[torch.Tensor], self),
            #                numlib,
            #                prior=torch_prior,
            #                prior_func=prior_func,
            #                update_prior_strategy=update_prior_strategy,
            #                kernel=torch_kernel,
            #                val_noise=val_noise,
            #                grad_noise=grad_noise,
            #                avoid_close_atom=False)
        self.init_prior_strategy()
        self.set_hyps(hyper_parameters)

    def _partition(self, atoms_X: List[MADGPAtoms],
                   X: List[T],
                   Y: List[T]) \
            -> List[Tuple[List[MADGPAtoms], List[T], List[T], bool]]:
        # todo rewrite this with index
        """naive partition the data into chunks of size max_size. label all chunks as need update to self.f_update

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.
            max_size (int): The maximum size of each chunk.

        Returns:
            List[Tuple[List[MADGPAtoms], List[T], List[T]]]: The partitioned data.
        """
        max_size = self.max_size
        if len(X) <= max_size:
            partioned_data = [(atoms_X.copy(), X.copy(), Y.copy())]
        else:
            partioned_data = [(atoms_X[i:i + max_size].copy(), X[i:i + max_size].copy(), Y[i:i + max_size].copy()) for i
                              in
                              range(0, len(X), max_size)]
        # for naive partition, incremental training is enough.
        if 'init' not in self.update_prior_strategy:  # if prior shifted, we need to retrain.
            # maybe we can do better here. e.g., min_shift and max not always shift prior.
            self.f_update = [1] * len(partioned_data)
            for i, data in enumerate(self.old_partioned_data):
                self.f_update[i] = max(is_partition_need_update(data, partioned_data[i], self.numlib),self.f_update[i])
        else:
            self.f_update = self.f_update + [1] * (len(partioned_data) - len(self.f_update))
            for i, data in enumerate(self.old_partioned_data):
                self.f_update[i] = is_partition_need_update(data, partioned_data[i], self.numlib)
        self.old_partioned_data = partioned_data.copy()  # shallow copy is enough
        return zip(partioned_data, self.f_update)




    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None,
              f_inc_cholesky=False, inc_kernel=True, cg=False) -> None:
        # deal with incremental later
        """Compute posterior:
            f ~ GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T)
            GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X. As List[[n x (3N+1)]]  n is number of PES, N is number of atoms
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X.copy()
        self.gp_xyz = X
        if noise is not None:
            self.val_noise = noise

        batched_data = self._partition(atoms_X, X, Y)
        old_partioned_data = self.partioned_data.copy()
        self.partioned_data = []
        # Compute the kernel matrix
        for i, ((atoms_X, X, Y), f_train) in enumerate(batched_data):
            if f_train:
                if incremental := (f_train == 1) and len(old_partioned_data) > i:
                    L, last_col_idx, old_k = old_partioned_data[i][-3:]
                else:
                    L, last_col_idx, old_k = None, None, False
                # if only prior shifted this inc_kernel will skip recalc cov mat.
                K = self.kernel.kernel_matrix(atoms_X, X, incremental=old_k)  # need fix here
                old_k = K.copy()
                diag_idx = self.numlib.diag_indices(K)
                K = self.numlib.element_addition(K, diag_idx, self.grad_noise ** 2)
                diag_idx_value = diag_idx[0][::atoms_X[0].dof + 1]
                K = self.numlib.element_addition(K, (diag_idx_value, diag_idx_value),
                                                 self.val_noise ** 2 - self.grad_noise ** 2)

                # handle Y
                Y = [list(row) for row in zip(*Y)]
                Y_p = self.numlib.array([self.numlib.array(y) for y in Y])
                # Y_p = Y_p.transpose(1, 0, 2)
                Y_p = Y_p.reshape(Y_p.shape[0],-1)
                X_full = [self.numlib.array(atoms_x.set_unfrozen_position(self.numlib.numpy(xyz))) for xyz, atoms_x in
                          zip(X, atoms_X)]
                mu_p = self.batched_prior(self.gp_atoms, X_full)
                mu_p_frozen = [self.numlib.array(prior_vec_remove_frozen(mu_p_, atoms_X)) for mu_p_ in mu_p]
                b = self.numlib.array([Y_p_ - mu_p_frozen_ for Y_p_,mu_p_frozen_ in zip(Y_p,mu_p_frozen)])
                D = 3 * len(self.gp_atoms[-1].atoms)
                if incremental and f_inc_cholesky and self.L is not None and D + 1 == b[0].shape[0] - L.shape[0]:
                    L, weights = batch_inc_cho_solve(K, L, last_col_idx, b)
                else:
                    L, weights = batch_cho_solve(K, b)
                    last_col_idx = [0, L.shape[1]]
                self.partioned_data.append((atoms_X, X, Y, weights, L, last_col_idx, old_k))
            else:
                self.partioned_data.append(old_partioned_data[i])

    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        return self.predict(atoms_x, x)[0]

    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        return self.predict(atoms_x, x)[1]

    def predict_f_df_cov(self, atoms_x: MADGPAtoms, x: T) -> Tuple[T, T, T]:
        """Computes posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        # x_removed_frozen = atoms_x.removed_frozen_positions(x)
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        # print(x.shape, x_removed_frozen.shape)
        # k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.gp_xyz)

        f_prior = self.numlib.array([prior.potential_vec([atoms_x], [x_full]) for prior in self.prior])
        cov_m1_ls = []
        beta_ls = []
        var_prior = self.numlib.diag(self.kernel.kernel_matrix2([atoms_x], [atoms_x], [x], [x]))
        sum_kernel = self.numlib.zeros(x.shape[0] + 1)
        for atoms_X, X, Y, weights, L, _, _ in self.partioned_data:
            k = self.kernel.kernel_vector(atoms_x, atoms_X, x, X)  # should be able to batch this
            f_kernel = (k @ weights.T).T
            var = self.calc_var(atoms_x, x, atoms_X, X, L)
            beta = self.beta_k(atoms_X, X, Y, weights, L, var_prior, var_posterior=var)
            beta_ls.append(beta)
            cov_m1 = 1 / var
            cov_m1 *= beta  # effective 1/var*=beta  where beta is the adjusted weight
            cov_m1_ls.append(cov_m1)
            sum_kernel += f_kernel * cov_m1
        kss_m1 = 1 / var_prior
        cov_m1_ls = self.numlib.array(cov_m1_ls)
        beta_ls = self.numlib.array(beta_ls)
        cov_q = 1 / (cov_m1_ls.sum(0) - (beta_ls.sum(0) - 1) * kss_m1)
        kernel = sum_kernel * cov_q + f_prior
        e = kernel[:, 0]
        g = kernel[:, 1:]

        # Book-keeping
        self.total_prior_calls += 1
        return e, g, cov_q ** 0.5  # var seems should include force

    def calc_var(self, atoms_x: MADGPAtoms, x: T, atoms_X, X, L) -> T:
        """
        Calc the energy/force std_dev of the GP at a given point x. Force not supported.
        Args:
            atoms_x (MADGPAtoms):
            x:

        Returns: variance of the GP at x. For Energy Force GP. it is [stdv_E, stdv_F] at x.
        stdv_E= sqrt(Var_E), stdv_F = sqrt(Var_F)
        """
        # Only support JAX now
        # x = atoms_x[0].batch_remove_frozen_positions(X) # maybe support frozen atoms?
        kss = self.kernel.kernel_matrix2([atoms_x], [atoms_x], [x], [x])
        k = self.kernel.kernel_matrix2([atoms_x], atoms_X, [x], X)
        Lk = jax.scipy.linalg.solve_triangular(L, k.T, lower=True)
        # Use einsum to avoid explicitly forming the large matrix
        var = kss.diagonal() - jnp.einsum('ij,ji->i', Lk.T, Lk)
        var = jnp.array(var)
        return var

    def batch_predict(self, atoms_X: List[MADGPAtoms], X: List[T]) -> List[Tuple[float, T]]:
        raise NotImplementedError('Not implemented yet')

    def _get_prior_thread(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        self.r = self.prior.potential_vec(atoms_X, X)

    def train_use_ase_traj(self, trajs: List['ase.io.Trajectory'], noise: Union[float, None] = None,
                           f_inc_cholesky=False, inc_kernel=True) -> None:
        """Train the GP using an ASE trajectories. note they should share same geometry but different PES

        Args:
            traj (ase.io.Trajectory): The trajectory to train on.
            noise (Union[float, None], optional): The noise of the GP.
        """

        X_atoms = [MADGPAtoms(atoms) for atoms in trajs[0]]
        X = [self.numlib.array(atoms.get_positions().flatten()) for atoms in trajs[0]]
        Y = [
    [
        self.numlib.array([atoms.get_potential_energy(), *-atoms.get_forces().flatten()])
        for atoms in traj
    ]
    for traj in trajs
]
        Y = [list(row) for row in zip(*Y)]
        self.init_prior_strategy()
        self.update_prior(Y, X, X_atoms, )
        self.train(X_atoms, X, Y, noise, f_inc_cholesky, inc_kernel)

    def beta_k(self, atoms_X, X, Y, weights, L, var_prior, var_posterior):
        return 0.5 * (jnp.log(var_prior / var_posterior))


class EnergyForceBCMMultiGPPES(EnergyForceRBCMMultiGPPES):

    def beta_k(self, atoms_X, X, Y, weights, L, var_prior, var_posterior):
        return 1.0

class EnergyPartitionBCMPESS(EnergyForceRBCMMultiGPPES):

    def train_use_ase_traj(self, trajs: List['ase.io.Trajectory'], noise: Union[float, None] = None,
                           f_inc_cholesky=False, inc_kernel=True) -> None:
        if len(trajs[0]) % 20 ==0:
            jax.clear_caches()
        self.update_prior_strategy = ['init'] * len(self.prior) # force init prior so we can shift for each batch
        super().train_use_ase_traj(trajs, noise, f_inc_cholesky, inc_kernel)


    def predict_f_df_cov(self, atoms_x: MADGPAtoms, x: T) -> Tuple[T, T, T]:
        """Computes posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        # x_removed_frozen = atoms_x.removed_frozen_positions(x)
        x_full = self.numlib.array(atoms_x.set_unfrozen_position(x))
        # print(x.shape, x_removed_frozen.shape)
        # k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.gp_xyz)

        f_prior = self.numlib.array([prior.potential_vec([atoms_x], [x_full]) for prior in self.prior])
        cov_m1_ls = []
        beta_ls = []
        var_prior = self.numlib.diag(self.kernel.kernel_matrix2([atoms_x], [atoms_x], [x], [x]))
        sum_mu_k = self.numlib.zeros(x.shape[0] + 1)
        for (atoms_X, X, Y, weights, L,
             # _,
             # _,
             shift) in self.partioned_data:
            k = self.kernel.kernel_vector(atoms_x, atoms_X, x, X)  # should be able to batch this
            f_kernel = (k @ weights.T).T
            var = self.calc_var(atoms_x, x, atoms_X, X, L)
            beta = self.beta_k(atoms_X, X, Y, weights, L, var_prior, var_posterior=var)
            beta_ls.append(beta)
            cov_m1 = 1 / var
            cov_m1 *= beta  # effective 1/var*=beta  where beta is the adjusted weight
            cov_m1_ls.append(cov_m1)
            f_kernel = f_kernel.at[:,0].set(f_kernel[:,0]+ shift)
            sum_mu_k += (f_kernel+f_prior) * cov_m1 # now we weighted the entire posterior
        kss_m1 = 1 / var_prior
        cov_m1_ls = self.numlib.array(cov_m1_ls)
        beta_ls = self.numlib.array(beta_ls)
        cov_q = 1 / (cov_m1_ls.sum(0) - (beta_ls.sum(0) - 1) * kss_m1)
        kernel = sum_mu_k * cov_q
        e = kernel[:, 0]
        g = kernel[:, 1:]

        # Book-keeping
        self.total_prior_calls += 1
        return e, g, cov_q ** 0.5  # var seems should include force

    def _partition(self, atoms_X: List[MADGPAtoms],
                   X: List[T],
                   Y: List[T],
                   dE=0.5,
                   dE_overlap=0.05) \
            -> List[Tuple[np.ndarray, int,np.ndarray]]:
        """energy based partition the data
        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.

        Returns:
            List[Tuple[List[MADGPAtoms], List[T], List[T]]]: The partitioned data.
        """
        dE = 0.50
        dE_overlap = 0.05 # overlap
        energy_y = np.array(Y)[:,0,0]
        lowest_Y = min(energy_y) ; highest_Y = max(energy_y)
        # partition data by Y_min,Y_min+dE,Y_min+2dE,...,Y_max
        partioned_data = [] ; shift = []
        for i in range(int((highest_Y-lowest_Y)/dE)+1):
            mask = (energy_y > lowest_Y- dE_overlap + i*dE ) & (energy_y < lowest_Y + dE_overlap + (i+1)*dE)
            if not np.any(mask):  # empty set
                continue
            # if np.sum(mask) > self.max_size:
            #     return self._partition(atoms_X, X, Y, dE=dE/2, dE_overlap=dE_overlap/2)
            partioned_data.append(mask)
            first_x = next((([x_a],[x]) for x_a,x,m in zip(atoms_X,X, mask) if m), None)
            prior_e = self.batched_prior(*first_x)[:,0]
            shift += [np.mean(np.array(Y)[:,:,0][mask],axis=0)-prior_e]

        self.f_update = [2] * len(partioned_data)


        return zip(partioned_data, self.f_update,shift)




    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None,
              f_inc_cholesky=False, inc_kernel=True, cg=False) -> None:
        # deal with incremental later
        """Compute posterior:
            f ~ GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T)
            GP([prior, grad prior], [kernel, grad kernel] * [kernel, grad_kernel]^T) | f(X) = Y

        Args:
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X. As List[[n x (3N+1)]]  n is number of PES, N is number of atoms
            noise (Union[float, None], optional): The noise of the GP.
        """
        # Book-keeping
        self.gp_atoms = atoms_X.copy()
        self.gp_xyz = X
        if noise is not None:
            self.val_noise = noise

        batched_data = self._partition(atoms_X, X, Y)
        self.partioned_data = []
        # Compute the kernel matrix
        for i, (mask, f_train,shift) in enumerate(batched_data):
            if True:#f_train:

                # todo fix incremental training
                L, last_col_idx, old_k = None, None, False
                atoms_X_batch = [d for d, m in zip(atoms_X, mask) if m]
                X_batch = [d for d, m in zip(X, mask) if m]
                Y_batch = [d for d, m in zip(Y, mask) if m]
                K = self.kernel.kernel_matrix(atoms_X_batch, X_batch, incremental=False)  # need fix here
                diag_idx = self.numlib.diag_indices(K)
                diag_idx_value = diag_idx[0][::atoms_X[0].dof + 1]
                if self.heteroscedastic:
                    e_gap_noise = jnp.clip(self.heteroscedastic/self.calc_energy_gap(Y_batch)  * 0.01, self.val_noise,0.05)** 2
                    e_gap_noise_boardcast = e_gap_noise.repeat(K.shape[0]//e_gap_noise.shape[0])
                    K = self.numlib.element_addition(K, diag_idx, e_gap_noise_boardcast )
                    K = self.numlib.element_addition(K, (diag_idx_value, diag_idx_value),
                                                     self.grad_noise ** 2 - e_gap_noise)
                else:
                    K = self.numlib.element_addition(K, diag_idx, self.grad_noise ** 2)
                    K = self.numlib.element_addition(K, (diag_idx_value, diag_idx_value),
                                                     self.val_noise ** 2 - self.grad_noise ** 2)

                # handle Y
                Y_batch = [list(row) for row in zip(*Y_batch)] # Transpose
                Y_p = self.numlib.array([self.numlib.array(y) for y in Y_batch])
                # Y_p = Y_p.transpose(1, 0, 2)
                Y_p = Y_p.at[:, :, 0].set(Y_p[:,:,0] -shift[:, None])
                Y_p = Y_p.reshape(Y_p.shape[0],-1)
                X_full = [self.numlib.array(atoms_x.set_unfrozen_position(self.numlib.numpy(xyz))) for xyz, atoms_x in
                          zip(X_batch, atoms_X_batch)]
                mu_p = self.batched_prior(self.gp_atoms, X_full) # note, gp atoms need to be sliced if later we do use this for prior
                mu_p_frozen = [self.numlib.array(prior_vec_remove_frozen(mu_p_, atoms_X_batch)) for mu_p_ in mu_p]
                b = self.numlib.array([Y_p_ - mu_p_frozen_ for Y_p_,mu_p_frozen_ in zip(Y_p,mu_p_frozen)])
                # D = 3 * len(self.gp_atoms[-1].atoms)
                # if incremental and f_inc_cholesky and self.L is not None and D + 1 == b[0].shape[0] - L.shape[0]:
                #     L, weights = batch_inc_cho_solve(K, L, last_col_idx, b)
                # else:
                L, weights = batch_cho_solve(K, b)
                last_col_idx = [0, L.shape[1]]
                self.partioned_data.append((atoms_X_batch, X_batch, Y_batch, weights, L,
                                            # last_col_idx,
                                            # old_k,
                                            shift))
            # else:
            #     self.partioned_data.append(old_partioned_data[i])

    @staticmethod
    def calc_energy_gap(Y_batch:List[List[Array]]) -> float:
        """
        Calculate the smallest energy gap in the batch of energies.
        Args:
            Y_batch: The batch of energies.
        Returns:
            The dynamic noise.
        """
        energy = jnp.array(Y_batch)[:,:,0]
        return jnp.min(jnp.abs(jnp.diff(energy)),1)