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
import optax
from ase.atoms import Atoms
from jax import Array
import numpy as np
import torch
from typing import *


from madgp.gplib.gp_pes import GPPES

from madgp.gplib.prior.external import MorsePrior, ExternalPrior

from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
from madgp.gplib.utils import bond_length_check, prior_vec_remove_frozen
from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
import jax
import jax.numpy as jnp


T = TypeVar('T', Array, torch.Tensor)



def kl_normal(mu0, L_sigma0, mu1, L_sigma1):
    D = L_sigma0.shape[0]
    log_det_sigma0 = 2.*jnp.sum(jnp.log(jnp.diag(L_sigma0)))
    log_det_sigma1 = 2.*jnp.sum(jnp.log(jnp.diag(L_sigma1)))
    c = - D + log_det_sigma1 - log_det_sigma0
    inv_L_sigma1 = jnp.linalg.inv(L_sigma1)
    mu_diff = mu1 - mu0
    return 0.5 * (jnp.trace(inv_L_sigma1.transpose() @ inv_L_sigma1 @ L_sigma0 @ L_sigma0.transpose()) + mu_diff.transpose() @ inv_L_sigma1.transpose() @ inv_L_sigma1 @ mu_diff + c)


class VariationalEnergyForceGPPES(EnergyForceGPPES[T]):
    def __init__(self,
                 prior_func: Union[Callable[[Atoms, T], T], GPPES[T], ExternalPrior],
                 kernel_func: Callable[[float, Atoms, Atoms, T, T], T],
                 numlib=JaxNumLib,
                 val_noise: float = 0.002,
                 grad_noise: float = 0.005,
                 hyper_parameters: float = 1.0,
                 avoid_close_atom: bool = False,
                 train_z : bool = False):
        EnergyForceGPPES.__init__(self,
                                  prior_func,
                                  kernel_func,
                                  numlib=numlib,
                                  val_noise=val_noise,
                                  grad_noise=grad_noise,
                                  hyper_parameters=hyper_parameters,
                                  avoid_close_atom=avoid_close_atom)
        self.train_z = train_z # TODO: make this work
        self.m = None
        self.LA = None
        self.Z = None
        self.L_K_ZZ_inv = None

    def elbo(self, X: List[T], Y: T, Z: List[T], m: T, LA: T, noise: Union[float, None]=None):
        # Compute mean of approximating distribution
        K_ZZ = self.kernel.kernel_matrix2(self.gp_atoms, self.gp_atoms, Z, Z) # NOTE(deh): atoms is kludge
        K_XZ = self.kernel.kernel_matrix2(self.gp_atoms, self.gp_atoms, X, Z) # NOTE(deh): atoms is kludge
        K_ZZ = K_ZZ + np.diag(noise * np.ones(K_ZZ.shape[0]))
        L_ZZ = self.numlib.cholesky(K_ZZ)
        inv_L_ZZ = self.numlib.inv(L_ZZ)
        inv_L_ZZ_T = self.numlib.transpose(inv_L_ZZ)
        mu = (K_XZ @ inv_L_ZZ_T) @ (inv_L_ZZ @ m)
    
        # Compute covariance of approximating distribution
        K_XX = self.kernel.kernel_matrix2(self.gp_atoms, self.gp_atoms, X, X)
        K_ZX = self.numlib.transpose(K_XZ)
        A = LA @ LA.transpose()
        sigma = K_XX + (K_XZ @ inv_L_ZZ_T) @ inv_L_ZZ @ (A - K_ZZ) @ inv_L_ZZ_T @ (inv_L_ZZ @ K_ZX)
        
        # Compute E_{q(f)} p(y | f)
        elp = -.5 * self.numlib.sum((((Y - mu) ** 2 + self.numlib.diag(sigma)) / noise + self.numlib.log(2*self.numlib.pi()) + self.numlib.log(noise)))

        # Compute KL(q(u) || p(u))
        kl = kl_normal(m, LA, self.numlib.zeros(m.shape[0]), L_ZZ)

        return elp - kl

    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Union[float, None] = None, f_inc_cholesky=False) -> None:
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
        self.gp_atoms = atoms_X
        self.gp_xyz = X
        X_full = [self.numlib.array(atoms_x.set_unfrozen_position(xyz)) for xyz, atoms_x in zip(X, atoms_X)]
        # Variational parameters
        if self.train_z:
            # Pick 1/5 of the X to be inducing points
            Z = [x for i, x in enumerate(X) if i % 5 == 0]
        else:
            Z = X
        # NOTE(deh): not learning inducing parameters right now
        m = jnp.zeros(len(Z) * (1 + Z[0].shape[0]))
        LA = jnp.eye(len(Z) * (1 + Z[0].shape[0]))
        
        # Shifted y
        Y_p = self.numlib.concatenate([self.numlib.array(y) for y in Y])
        mu_p = self.prior.potential_vec(self.gp_atoms, X_full)
        mu_p_frozen = self.numlib.array(prior_vec_remove_frozen(mu_p, atoms_X))
        b = (Y_p - mu_p_frozen)

        # optax solver/
        lr = 0.5
        opted_para =self.elbo_jaxopt(m,LA, X, b, Z, noise= 1e-4,lr =lr,opt_z=self.train_z)
        self.m = opted_para['m']
        self.LA = opted_para['LA']
        self.Z = opted_para.get('Z', Z)
        K_ZZ = self.kernel.kernel_matrix2(self.gp_atoms, self.gp_atoms, Z, Z) # NOTE(deh): atoms is kludge
        K_ZZ = K_ZZ + np.diag(1e-10 * np.ones(K_ZZ.shape[0]))
        self.L_K_ZZ_inv = self.numlib.inv(self.numlib.cholesky(K_ZZ))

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
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        x_removed_frozen = self.numlib.array(atoms_x.removed_frozen_positions(x))
        # k = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.gp_xyz)
        K_xZ = self.kernel.kernel_vector(atoms_x, self.gp_atoms, x_removed_frozen, self.Z)

        if self.avoid_close_atom:
            if self.numlib == TorchNumLib:
                raise NotImplementedError('Torch Not implemented yet')
            if atoms_x.frozen_index:
                # logger.warning('Frozen avoid close atom not supported yet, skip')
                bond_length_reasonble = True
            else:
                bond_length_reasonble = bond_length_check(x)
            if not bond_length_reasonble:
                prior = MorsePrior()
                # f = (k @ self.gp_weights).squeeze() + prior.get_energy_gradient(atoms_x, x)
                f = ((K_xZ @ self.numlib.transpose(self.L_K_ZZ_inv)) @ (self.L_K_ZZ_inv @ self.m)).squeeze() + prior.get_energy_gradient(atoms_x, x)
                f_for_e = self.prior.potential_vec([atoms_x], [self.gp_xyz[0]])  # TODO(deh): Chong is this right?
                # We use init x0 energy when unreasonable bond length exit
                return f_for_e[0] + 1, f[1:]

        # f_kernel = (k @ self.gp_weights).squeeze()
        f_kernel = (K_xZ @ self.numlib.transpose(self.L_K_ZZ_inv)) @ (self.L_K_ZZ_inv @ self.m)
        f_prior = self.prior.potential_vec([atoms_x], [x])
        f_removed_frozen = self.numlib.array(atoms_x.removed_frozen_force(f_prior[1:]))
        e = f_kernel[0] + f_prior[0]
        g = f_kernel[1:] + f_removed_frozen
        self.total_prior_calls += 1
        g = self.numlib.array(atoms_x.frozen_force_to_full_force(g).flatten())
        # print("Predicting", g)
        return e, g

    def elbo_jaxopt(self,m,LA, X, b, Z, noise,lr =1e-3,opt_z = False):
        """
        Test ELBO maximization scheme with manual Gradient following
        Returns:

        """
        def f(para, X, b, Z, noise):
            """ELBO function for optax solver"""
            m,LA = para['m'],para['LA']
            value = -self.elbo(X, b, Z, m, LA, noise) # FLIP SIGN FOR MAXIMIZATION
            return value
        def f2(para, X, b, noise):
            """ELBO function for optax solver"""
            m,LA,Z = para['m'],para['LA'],para['Z']
            value = -self.elbo(X, b, Z, m, LA, noise)
            return value

        if opt_z:
            para = {'m': m, 'LA': LA, 'Z': Z}
            grad_f = jax.grad(f2)
            # grad_f = jit(jax.grad(f2), static_argnums=(3,))
        else:
            para = {'m': m, 'LA': LA}
            grad_f = jax.grad(f)
            # grad_f = jit(jax.grad(f), static_argnums=(2,))
        opt = optax.adamax(lr)
        opt_state = opt.init(para)
        # f = jax.jit(f) # NOTE cannot jit here, cause issue
        for i in range(500):
            if opt_z:
                x0_shape = len(X[0])
                # b_idx_i = i%len(X) * (x0_shape+1)
                # b_idx_f = (i%len(X)+1) * (x0_shape+1)
                # x , b_ = [X[i%len(X)]], b[b_idx_i:b_idx_f]
                grad = grad_f(para, X, b, noise)
            else:
                # x0_shape = len(X[0])
                # b_idx_i = i % len(X) * (x0_shape + 1)
                # b_idx_f = (i % len(X) + 1) * (x0_shape + 1)
                # x, b_ = [X[i % len(X)]], b[b_idx_i:b_idx_f]
                grad = grad_f(para, X, b,Z, noise)
            if (abs(grad['m']).max() < 1e-4) and (abs(grad['LA']).max() < 1e-4):
                print('Converged')
                break
            updates, opt_state = opt.update(grad, opt_state)
            para = optax.apply_updates(para, updates)
         # TODO setup minibatch for SGD
        return para