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


from abc import abstractmethod, ABC
import logging
import pickle
from typing import *

from ase import Atoms
from jax import Array
import numpy as np
import scipy as sp
import torch
import jax
import jax.numpy as jnp

from madgp.gplib.prior import ExternalASEPrior
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.prior import ExternalPrior, ExternalSmartPrior
from madgp.gplib.prior.base_prior import MADGPPrior
from madgp.gplib.kernel.base_kernel import MADGPKernel
from madgp.gplib.numlib import JaxNumLib, TorchNumLib
import madgp.gplib.prior.prior_strategy as prior_strategy
Strategy = Literal['average', 'maximum', 'add-maximum', 'init', 'init_shift', 'shift', 'min_shift']
PriorType = Union['GPPES', ExternalASEPrior,Callable]
T = TypeVar('T', Array, torch.Tensor)
logger = logging.getLogger(__name__)


class GPPES(Generic[T]):
    def __init__(self,
                 numlib,
                 prior: MADGPPrior[T],
                 kernel: MADGPKernel[T],
                 prior_func: Union[Callable[[Atoms, T], T], 'GPPES[T]', Type[ExternalPrior]],
                 update_prior_strategy: Strategy = 'maximum',
                 val_noise: float = 0.005,
                 grad_noise: float = 0.005,
                 avoid_close_atom: bool = False) -> None:
        if not (numlib is JaxNumLib or numlib is TorchNumLib):
            raise ValueError(f'Numeric libary {numlib} does not exist.')

        assert isinstance(prior, MADGPPrior)
        assert isinstance(kernel, MADGPKernel)
        assert isinstance(val_noise, float)
        assert isinstance(grad_noise, float)
        assert isinstance(avoid_close_atom, bool)

        self.numlib = numlib

        # GP noise hyper-parameters
        self.val_noise = val_noise
        self.grad_noise = grad_noise

        # GP parameters
        self.prior = prior  # type: MADGPPrior[T]
        self.kernel = kernel  # type: MADGPKernel[T]
        self.prior_func = prior_func
        self.update_prior_strategy = update_prior_strategy
        self.update_prior_flag = True
        # GP training state
        self.gp_atoms = []  # type: List[MADGPAtoms]  # Surrogate atoms
        self.gp_xyz = []  # type: List[T]           # Surrogate molecule positions
        self.gp_weights = np.eye(0)  # type: T                 # Surrogate weights
        self.prior_min_shift = {}

        self.L = None  # type: T                 # Cholesky decomposition
        self.last_col_idx = []  # type: List[int]         # For Cholesky decomposition

        # GP options
        self.avoid_close_atom = avoid_close_atom  # type bool  # turn on atom distance constrain
        self.bad_prior_flag = False  # type: bool              # Used for geo-opt to detect bad prior.

        # GP statistic
        self.total_prior_calls = 0

        self.cached_prior = {}  # type: Dict[int, np.ndarray] # cache prior calls {hash:value}
        self.predict_time = []
        self.prior_wall_time = []
        self.prior_cpu_time = []

    # =========================================================
    # GP Methods
    # =========================================================
    def set_hyps(self, hyper_parameters: Sequence) -> None:
        self.kernel.hyp_para = self.numlib.array(hyper_parameters)

    def init_prior_strategy(self) -> None:
        # update this, refer to prior_strategy.py
        def average(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
            av_e = np.mean(np.array([energy_grad[0] for energy_grad in qm_energy_grad_ls]))
            self.prior.set_prior(lambda x_atoms, x: av_e)

        def maximum(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
            max_e = np.max(np.array([energy_grad[0] for energy_grad in qm_energy_grad_ls]))
            self.prior.set_prior(lambda x_atoms, x: max_e)

        def add_maximum(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
            max_e = np.max(np.array([energy_grad[0] for energy_grad in qm_energy_grad_ls]))
            self.prior.set_prior(self.prior_func, max_e)  # changelog avoid stacking lambda anf fix surrogate dump

        def init(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
            self.prior.set_prior(self.prior_func)
            self.update_prior_flag = False

        def shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, n: int, use_min=False, safe=False):
            """

            :param n: index to shift the energy. eg:
            >>> shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls,-1)
            will shift Prior = PES(n-1) - E_prior(n-1) + E_qm(n-1) before the prediction call of n steps
            >>> shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0)
            will shift Prior = PES(N) - E_prior(n0) + E_qm(n0) to align E_qm(0) = E_prior(0)
            :param use_min: use min shift from all n
            >>> shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1,True)
            will shift Prior = _n(PES(n-1) - E_prior(n-1) + E_qm(n-1)) to align E_qm(0) = E_prior(0)
            :param safe:  avoid unreasonable shift by ignore the abs(deltaE - E_average) > 0.5 eV
            :return: None

            """
            prior_func = self.prior_func
            qm_e = qm_energy_grad_ls[n][0]
            from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
            from madgp.gplib.energy_force_internal_gp_pes import EnergyForceInternalGPPES
            if isinstance(prior_func, EnergyForceGPPES) or isinstance(prior_func, EnergyForceInternalGPPES):
                prior_e = prior_func.predict_val(qm_atoms_ls[n], self.numlib.array(qm_xyz_ls[n]))
            else:
                prior_e = prior_func(qm_atoms_ls[n],
                                     qm_atoms_ls[n].atoms.get_positions().reshape(-1))
            shift = -prior_e + qm_e
            if use_min:
                if isinstance(prior_func, ExternalSmartPrior):
                    prior_obj = prior_func.calc
                else:
                    prior_obj = self.prior_func
                if self.prior_min_shift.get(prior_obj) and safe:
                    if self.prior_min_shift.get(prior_obj) < shift - 2 or self.prior_min_shift.get(
                            prior_obj) > shift + 2:
                        return
                self.prior_min_shift.update({prior_obj: max(self.prior_min_shift.get(prior_obj, -np.inf), shift)})
                shift = self.prior_min_shift.get(prior_obj)
                self.prior.set_prior(self.prior_func, shift)
                logger.debug(f'PES shift: {shift}')
            else:
                self.prior.set_prior(self.prior_func, shift)

                logger.debug(f'PES shift: {shift}')

        def init_shift(qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
            # shift surrogate PES using 1st point of QM Energy. Prior = PES(N) - E_prior(N0) + E_qm(N0)
            shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0)
            self.update_prior_flag = False

        def shift(qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
            # there is some performance issues here
            # shift surrogate PES using previous point of QM Energy. Prior = PES(N) - E_prior(N-1) + E_qm(N-1)
            shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1)

        def min_shift(qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
            # there is some performance issues here
            # shift surrogate PES using previous point of QM Energy. Prior = PES(N) - E_prior(N-1) + E_qm(N-1)
            shift_prior(qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1, True, )

        self.update_prior_fns = {
            'average': average,
            'maximum': maximum,
            'add-maximum': add_maximum,
            'init': init,
            'init_shift': init_shift,
            'shift': shift,
            'min_shift': min_shift,
        }

        if self.update_prior_strategy not in self.update_prior_fns:
            raise ValueError(f'Prior strategy needs to be in f{self.update_prior_fns.keys()}')

    def update_prior(self, qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None) -> None:
        """Sets the prior update strategy.
        """
        if self.update_prior_flag:
            self.update_prior_fns[self.update_prior_strategy](qm_energy_grad_ls=qm_energy_grad_ls,
                                                              qm_xyz_ls=qm_xyz_ls,
                                                              qm_atoms_ls=qm_atoms_ls)

    @abstractmethod
    def train(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], noise: Optional[float] = None,
              f_inc_cholesky=False,
              cg: bool = False) -> None:
        """Compute posterior:

            f ~ GP(prior, kernel)
            GP(prior, kernel) | f(X) = Y

        Args:
            cg: conjugate gradient solver
            f_inc_cholesky: use incremental cholesky to solve or not.
            atoms_X (List[MADGPAtoms]): The atoms meta-data.
            X (List[T]): The list of points to evaluate the GP at.
            Y (List[T]): The values at X.
            noise (Union[float, None], optional): The noise of the GP.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_val(self, atoms_x: MADGPAtoms, x: T) -> float:
        """Compute posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            float: g(x)
        """
        raise NotImplementedError

    @abstractmethod
    def predict_grad(self, atoms_x: MADGPAtoms, x: T) -> T:
        """Compute posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            T: dg(x)/x
        """
        raise NotImplementedError

    @abstractmethod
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
        raise NotImplementedError

    @abstractmethod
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
        raise NotImplementedError

    def minimize(self, atoms_x: MADGPAtoms, r0: np.ndarray, fmax: float) -> np.ndarray:
        """Find minima on GP starting at r0.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            r0 (np.ndarray): Geometry to search from.
            fmax (float): Maximum force converge threshold for surrogate minimizer.

        Returns:
            np.ndarray: Found minima on GP surrogate.
        """

        # Minimize
        def acquisition(r: np.ndarray) -> Tuple[np.float64, np.ndarray]:
            e, grad_e = self.predict(atoms_x, self.numlib.array(r))
            return e, self.numlib.numpy(grad_e)

        # Note(Chong): ftol disabled here since Energy of QM system is arbitrary,
        # so deltaE/E should not be used. We use 0.1 * max(g_r-1), 0.1 max force
        # from last QM solver. 1e-2~1e-4 is the clip range for SPES optimizer.
        result = sp.optimize.minimize(acquisition,
                                      r0,
                                      method='BFGS',
                                      jac=True,
                                      options={'gtol': np.clip(1e-4, 1e-2, fmax)})

        if not result.success:
            logger.warning(f'The minimization of the SPES has not converged with BFGS: {result.message}'
                            f'Switch to L-BFGS-B')
            self.bad_prior_flag = True
            result = sp.optimize.minimize(acquisition,
                                          r0,
                                          method='L-BFGS-B',
                                          jac=True,
                                          options={
                                              'gtol': np.clip(1e-4, 1e-2, fmax),
                                              'ftol': 0,
                                              'maxls': 50,
                                          })
            if not result.success:
                logger.warning(f'The minimization of the SPES has not converged with L-BFGS-B: {result.message}')
                self.bad_prior_flag = True
        logger.debug(f'surrogate PES search : \n {result}')

        return atoms_x.set_unfrozen_position(result.x)
        # return result.x

    def predict_stdv_batch(self, atoms_X: List[MADGPAtoms], X: List[T]) -> T:
        """
        Calc the energy/force std_dev of the GP at a given point x. Force not supported.
        Args:
            atoms_x (MADGPAtoms):
            x:

        Returns: variance of the GP at x. For Energy Force GP. it is [stdv_E, stdv_F] at x.
        stdv_E= sqrt(Var_E), stdv_F = sqrt(Var_F)
        """
        # Only support JAX now
        X = atoms_X[0].batch_remove_frozen_positions(X)
        kss = self.kernel.kernel_matrix2(atoms_X, atoms_X, X, X)
        k = self.kernel.kernel_matrix2(atoms_X, self.gp_atoms, X, self.gp_xyz)
        Lk = jax.scipy.linalg.solve_triangular(self.L, k.T, lower=True)
        # Use einsum to avoid explicitly forming the large matrix
        var = kss.diagonal() - jnp.einsum('ij,ji->i', Lk.T, Lk)
        var = np.array(var)
        var_negative = var < 0
        if np.any(var_negative):
            logger.warning(
                "Predicted variances smaller than 0. "
                "Setting those variances to 0."
            )
            var[var_negative] = 0.0
        var = var.reshape(len(X), -1)
        return np.sqrt(var)

    def predict_stdv(self, atoms_x: MADGPAtoms, x: T) -> Tuple[T]:
        """
        Calc the energy/force std_dev of the GP at a given point x. Force not supported.
        Args:
            atoms_x (MADGPAtoms):
            x:

        Returns: variance of the GP at x. For Energy Force GP. it is [stdv_E, stdv_F] at x.
        stdv_E= sqrt(Var_E), stdv_F = sqrt(Var_F)
        """
        return self.predict_stdv_batch([atoms_x], [x])[0]

    def dump(self, file):
        """
        deprecated
        """
        logger.warning('deprecated, use dill pickle instead')
        pkl_dict = {}
        for i in self.__dict__:
            attr = self.__getattribute__(i)
            try:
                pickle.dumps(attr)
                pkl_dict.update({i: attr})
            except pickle.PicklingError:
                # Some lambda function and jax function cannot be serialized
                pass
            except AttributeError:
                pass

        with open(file, 'wb') as handle:
            pickle.dump(pkl_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def calc_marginal_likelihood(self,
                                 atoms_X: List[MADGPAtoms],
                                 X: List[T],
                                 Y: List[T],
                                 theta,
                                 gradient=False,
                                 prior_subtracted=False) -> Union[T, Tuple[T, T]]:
        """
        gpbook eq (5.9)
        Calc the marginal likelihood
        Args:
            prior_subtracted:
            gradient: calculate gradient ,extra O(N ** 2) cost:  N is the dimension of the hyps
            Y: fitting target, should be after subtraction of prior mean . Y = y - mu
            X:
            atoms_X:
            theta:
        Returns:

        """
        raise NotImplementedError

    def calc_marginal_likelihood_with_gradient(self, atoms_X: List[MADGPAtoms], X: List[T], Y: List[T], theta,
                                               prior_subtracted=False):
        """Compute posterior predictive:

            g ~ GP(prior, kernel) | f(X) = Y
            g(x)

        Args:
            atoms_x (MADGPAtoms): Geometry meta-data.
            x (T): Current geometry with shape given by atoms_x.

        Returns:
            Tuple[float, T]: g(x), dg(x)/x
        """
        return self.calc_marginal_likelihood(atoms_X, X, Y, theta, gradient=True, prior_subtracted=prior_subtracted)

    def _hash_prior(self, x: T):
        prior_type = type(self.prior_func)
        if issubclass(prior_type, ExternalSmartPrior):
            prior_ = self.prior_func.calc
        else:
            prior_ = self.prior_func
        return hash((prior_, self.numlib.to_hashable(x)))

    def batched_prior(self, Atoms_X: List[MADGPAtoms], X: List[T]):
        """
        Batched prior call for training, avoid repeated prior call at same x. only implemented for GP_EF for now.
        Args:
            Atoms_X:
            X:

        Returns:

        """
        if self.numlib is TorchNumLib or 'shift' not in self.update_prior_strategy:  # not implemented for torch
            return self.prior.potential_vec(Atoms_X, X)
        r = []
        for atoms_x, i in zip(Atoms_X, X):
            if self.cached_prior.get(self._hash_prior(i)) is None:
                value = self.numlib.numpy(self.prior.potential_vec([atoms_x], [i]))
                value[..., 0] -= self.prior.shift_value
                self.cached_prior.update({self._hash_prior(i): value.copy()})
            else:
                value = self.cached_prior.get(self._hash_prior(i)).copy()
            value[..., 0] += self.prior.shift_value
            r.append(self.numlib.array(value))
        return self.numlib.hstack(r)

    @abstractmethod
    def train_use_ase_traj(self, traj: 'ase.io.Trajectory', noise: Union[float, None] = None,
                           f_inc_cholesky=False, inc_kernel=True) -> None:
        """Train the GP using an ASE trajectory.

        Args:
            traj (ase.io.Trajectory): The trajectory to train on.
            noise (Union[float, None], optional): The noise of the GP.
        """

    @abstractmethod
    def opt_hyper_parameters_use_ase_traj(self,
                                          traj: 'ase.io.Trajectory',
                                          theta0=None,
                                          prior_subtracted=False,
                                          bounds=None,
                                          skip_idx: Optional[Sequence[int]] = (0,),
                                          optimizer='BFGS'
                                          ) -> None:
        """Optimize the hyper-parameters of the GP.

        Args:
           :param optimizer:
           :param skip_idx:
           :param bounds:
           :param prior_subtracted:
           :param traj: The trajectory to train on.
           :param theta0:
        """
        raise NotImplementedError


class MultiGPPES(GPPES[T], ABC):
    def __init__(self,
                 numlib,
                 prior: List[MADGPPrior[T]],
                 kernel: MADGPKernel[T],
                 prior_func: List[PriorType],
                 update_prior_strategy: List[Strategy],
                 val_noise: float = 0.005,
                 grad_noise: float = 0.005,
                 avoid_close_atom: bool = False,
                 heteroscedastic=0.) -> None:
        if not (numlib is JaxNumLib or numlib is TorchNumLib):
            raise ValueError(f'Numeric libary {numlib} does not exist.')

        assert isinstance(prior, List)
        assert isinstance(kernel, MADGPKernel)
        assert isinstance(val_noise, float)
        assert isinstance(grad_noise, float)
        assert isinstance(avoid_close_atom, bool)

        self.numlib = numlib
        # GP noise hyper-parameters
        self.val_noise = val_noise
        self.grad_noise = grad_noise
        self.heteroscedastic = heteroscedastic
        # GP parameters
        self.prior = prior  # type: List[MADGPPrior[T]]
        self.kernel = kernel  # type: MADGPKernel[T]
        self.prior_func = prior_func
        self.update_prior_strategy = update_prior_strategy # type: List[Strategy]

        # GP training state
        self.gp_atoms = []  # type: List[MADGPAtoms]  # Surrogate atoms
        self.gp_xyz = []  # type: List[T]           # Surrogate molecule positions
        self.gp_weights = np.eye(0)  # type: T                 # Surrogate weights
        # self.prior_min_shift = {} # adaptive prior not supported for multiGP

        self.L = None  # type: T                 # Cholesky decomposition
        self.last_col_idx = []  # type: List[int]         # For Cholesky decomposition

        # GP options
        self.avoid_close_atom = avoid_close_atom  # type bool  # turn on atom distance constrain
        self.bad_prior_flag = False  # type: bool              # Used for geo-opt to detect bad prior.

        # GP statistic
        self.total_prior_calls = 0


        self.predict_time = []
        self.prior_wall_time = []
        self.prior_cpu_time = []


    def init_prior_strategy(self) -> None:
        self.update_prior_fns = {
            'average': prior_strategy.average,
            'maximum': prior_strategy.maximum,
            'add-maximum': prior_strategy.add_maximum,
            'init': prior_strategy.init,
            'init_shift': prior_strategy.init_shift,
            'shift': prior_strategy.shift,
            'min_shift': prior_strategy.min_shift,
        }

        for strategy in self.update_prior_strategy:
            if strategy not in self.update_prior_fns:
                raise ValueError(f'Prior strategy needs to be in f{self.update_prior_fns.keys()}')

    def update_prior(self, qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None) -> None:
        """Sets the prior update strategy.
        """
        qm_energy_grad_ls_ = list(zip(*qm_energy_grad_ls))  # transpose
        for (prior,stra,qm_energy_grad_ls_i,) in zip(self.prior,self.update_prior_strategy,qm_energy_grad_ls_):
            if prior.update_prior_flag:

                self.update_prior_fns[stra](prior,qm_energy_grad_ls=qm_energy_grad_ls_i,
                                                                  qm_xyz_ls=qm_xyz_ls,
                                                                  qm_atoms_ls=qm_atoms_ls)

    def batched_prior(self, Atoms_X: List[MADGPAtoms], X: List[T]):
        """
        Batched prior call for training, avoid repeated prior call at same x. only implemented for GP_EF for now.
        Args:
            Atoms_X:
            X:

        Returns:

        """
        r = []
        for prior in self.prior:
            r += [prior.potential_vec(Atoms_X, X)]
        return self.numlib.array(r)
