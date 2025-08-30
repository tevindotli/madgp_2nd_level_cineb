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
import time
from abc import abstractmethod
from typing import Tuple

import scipy
from ase.atoms import Atoms
from ase.io.jsonio import write_json
from ase.optimize.optimize import Dynamics
from ase.optimize.optimize import Optimizer
from ase.parallel import world
import logging

from numpy import ndarray

from madgp.gplib.gp_pes import GPPES
import numpy as np
import rmsd
from typing import *
import warnings

from madgp.geoopt.qm_calc import QMCalc
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.prior import ExternalSmartPrior
from madgp.gplib.utils import reorient

logger = logging.getLogger(__name__)

class GeoOpt(Optimizer):
    """Wrapper around ASE Optimizer.
    """

    def __init__(self,
                 surrogate: GPPES,
                 update_prior_strategy: str = 'maximum',
                 max_kernel_size: Optional[int] = None,
                 adaptive_length_scale: bool = False,
                 f_reorient=False,
                 restart=None, logfile='-', trajectory=None, master=None, force_consistent=None, maxretry=30,
                 cg: bool = False,
                 save_restart: Optional[str] = None):
        if not isinstance(surrogate, GPPES):
            raise TypeError(f'Expected GPPES but received f{type(surrogate)} instead ...')
        # GP surrogate
        self.prior_func = surrogate.prior_func
        self.surrogate = surrogate

        # Optimizer state
        self.is_stuck = False
        self.force_consistent = force_consistent
        self.save_restart = save_restart
        # Optimizer prior strategy
        self.update_prior = True  # type: bool
        self.surrogate.update_prior_strategy = update_prior_strategy
        self.surrogate.init_prior_strategy()
        # Optimizer size
        self.keep_last_n = max_kernel_size
        self.MAX_STEPS = 250
        self.maxretry = maxretry
        self.cg = cg
        atoms = None  # NOTE(deh): so that Optimizer doesn't have atoms, should probably rewrite Optimizer
        Optimizer.__init__(self, atoms, restart, logfile, trajectory, master, force_consistent)

        # Optimizer statistics
        self.total_scf_calls = 0  # Total number of SCF calls for this optimization
        self.trajectory = []  # Trajectory of optimizer
        self.step_norm = []  # Norm of steps during optimization

        # QM calculator state
        self.f_reorient = f_reorient
        self.qm_atoms_ls = []  # type: List[MADGPAtoms]  # QM atoms
        self.qm_xyz_ls = []  # type: List[np.ndarray]  # QM molecule positions
        self.qm_energy_grad_ls = []  # type: List[np.ndarray]  # QM energy + gradient evaluations
        self.frozen_atoms = []
        self.qm_time = []
        self.train_time = []

    @property
    def prior_wall_time(self):
        return self.surrogate.prior_wall_time
    @property
    def prior_cpu_time(self):
        return self.surrogate.prior_cpu_time
    @property
    def predict_time(self):
        return self.surrogate.predict_time
    # =========================================================
    # Calculations obtained from calclator
    # =========================================================

    def _call_qm_calc(self, r: np.ndarray) -> Tuple[np.float64, np.ndarray]:
        time_1 = time.time()
        e, f = self.qm_calc.call_qm_calc(r=r)
        self.qm_time += [time.time() - time_1]
        self._append_atoms_state(r, e, f)
        self.trajectory += [r]
        self.total_scf_calls += 1
        return e, f

    def _delete_atoms_state(self) -> None:
        self.qm_atoms_ls.pop()
        self.qm_xyz_ls.pop()
        self.qm_energy_grad_ls.pop()

    def _append_atoms_state(self, r: np.ndarray, e: np.float64, f: np.ndarray) -> None:
        """Update the current state.

        Args:
            r (np.ndarray): geometry
            e (np.float64): energy
            f (np.ndarray): force
        """
        if self.f_reorient and len(self.qm_xyz_ls) > 0:
            r2 = reorient(r.reshape(-1, 3) - rmsd.centroid(r.reshape(-1, 3)), self.qm_xyz_ls[0].reshape(-1, 3)).reshape(
                -1)
        else:
            # NOTE(deh): always offset geometries offset by centroid
            # r2 = (r.reshape(-1, 3) - rmsd.centroid(r.reshape(-1, 3))).reshape(-1)
            r2 = r

        # NOTE(deh): Currently assuming that all the atoms are the same.
        atoms = self.atoms.copy()
        atoms.positions = r2.reshape(-1, 3)
        self.qm_atoms_ls.append(MADGPAtoms(atoms))

        self.qm_xyz_ls.append(r2)
        y = np.append(np.array(e).reshape(-1), -f.reshape(-1))
        self.qm_energy_grad_ls.append(y)

        # Keep the last self.keep_last_n points.
        if self.keep_last_n:
            self.qm_atoms_ls = self.qm_atoms_ls[-self.keep_last_n:]
            self.qm_xyz_ls = self.qm_xyz_ls[-self.keep_last_n:]
            self.qm_energy_grad_ls = self.qm_energy_grad_ls[-self.keep_last_n:]

    def _last_atoms_state(self) -> Tuple[MADGPAtoms, ndarray, Any, Any]:
        """Retrieves the last state.

        Returns:
            Tuple[np.ndarray, np.float64, np.ndarray]:
                atoms, position, energy, gradient of energy
        """
        atoms = self.qm_atoms_ls[-1]
        r = self.qm_xyz_ls[-1]
        e = self.qm_energy_grad_ls[-1][0]
        e_grad = self.qm_energy_grad_ls[-1][1:]
        return atoms, r, e, e_grad

    # =========================================================
    # Geometry Optimization Methods
    # =========================================================

    def _auto_switch_prior(self):
        if issubclass(type(self.prior_func), ExternalSmartPrior):
            if self.surrogate.update_prior_strategy == 'init_shift':
                raise ValueError('single shift strategy cannot be combine with smart prior')
            self._remove_bad_prior_from_smart_prior()
            best_g_diff = np.inf
            prior_calc_ls: List = self.prior_func.calc_ls  # Fix type hint
            best_prior = self.prior_func.calc
            if len(prior_calc_ls) == 1:
                return
            for prior in prior_calc_ls:
                self.prior_func.calc = prior
                g_prior = self.surrogate.prior.potential(self.qm_atoms_ls[-1],
                                                         self.qm_atoms_ls[-1].atoms.get_positions())[1:]
                g_diff = (abs(g_prior - self.qm_energy_grad_ls[-1][1:])).mean()
                logger.debug(f'Detect prior quality:\n  prior:{prior.label}  mae_gradient:{g_diff}')
                if g_diff < best_g_diff:
                    best_g_diff = g_diff
                    best_prior = prior
            logger.info(f'Auto Switch to prior: {best_prior.label}')

            self.prior_func.calc = best_prior
            return

    def _remove_bad_prior_from_smart_prior(self):
        self.prior_func: ExternalSmartPrior
        if self.surrogate.bad_prior_flag and len(self.prior_func.calc_ls) > 1:
            logger.warning(f'Bad prior detected, removing {self.prior_func.calc.label}')
            self.prior_func.remove_current_prior()
            self.surrogate.bad_prior_flag = False

    def _update_prior(self, qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None) -> None:
        """Sets the prior update strategy.
        """
        qm_energy_grad_ls = qm_energy_grad_ls or self.qm_energy_grad_ls
        qm_xyz_ls = qm_xyz_ls or self.qm_xyz_ls
        qm_atoms_ls = qm_atoms_ls or self.qm_atoms_ls
        # we let surrogate decide if itself needs update or not
        self.surrogate.update_prior(qm_energy_grad_ls=qm_energy_grad_ls,
                                    qm_xyz_ls=qm_xyz_ls,
                                    qm_atoms_ls=qm_atoms_ls)

    @abstractmethod
    def train_model(self) -> None:
        """Train the GP surrogate.
        """
        raise NotImplementedError

    @abstractmethod
    def relax_model(self, r0: np.ndarray) -> np.ndarray:
        """Find minima on PES starting at r0.

        Args:
            r0 (np.ndarray): Geometry to search from.

        Returns:
            np.ndarray: Discovered minima on GP surrogate.
        """
        raise NotImplementedError

    def converged(self, forces: Optional[np.ndarray] = None) -> bool:
        """Tests if the geometry optimization converged.

        Args:
            forces (Optional[np.ndarray], optional):

        Returns:
            bool: Did the geometry optimization converge?
        """

        if forces is None:
            forces = self.atoms.get_forces()
        forces_sq = (forces ** 2).sum(axis=1)
        return forces_sq.max() < self.fmax ** 2 and forces_sq.sum() < self.fnorm ** 2

    def step(self, restart_if_worse: bool = True) -> None:
        """Take one step of geometry optimization.

        Args:
            restart_if_worse (bool, optional): Set to True if you want to search for
                another minima if we did not find a better minima on the current step.
        """
        if self.total_scf_calls > self.MAX_STEPS:
            raise RuntimeError(f'More than {self.MAX_STEPS} steps.  ...')

        # Find the next minimum on the GP surrogate.
        # NOTE(deh): the last state found has not been fit.
        atoms0, r0, e0, f0 = self._last_atoms_state()
        self._auto_switch_prior()
        self.train_model()
        r1 = self.relax_model(r0)

        # Obtain energy and force of minimum on surrogate.
        e1, f1 = self._call_qm_calc(r1)
        self.step_norm += [np.linalg.norm(r1 - r0)]

        # Restart the search for the minimum?
        if not self.converged(f1.reshape(-1, 3)) and restart_if_worse:
            # Check to see if we improved the energy.
            retry = 0
            while e1 >= e0:
                logger.info(
                    f'Found higher energy {e1}  . Restarting search [{retry}] from current atoms configuration ...')
                self.nsteps +=1
                self.log()
                self.call_observers()
                # Find another minimum on the GP surrogate starting from r0.
                # NOTE(deh): the last state found has not been fit.
                self.train_model()
                r1 = self.relax_model(r0)

                # Obtain energy and force.
                e1, f1 = self._call_qm_calc(r1)
                self.step_norm += [np.linalg.norm(r1 - r0)]

                # Stop searching if we converged.
                if self.converged(f1.reshape(-1, 3)):
                    break

                # Raise error if we are stuck.
                retry += 1
                if retry >= self.maxretry:
                    raise RuntimeError('A descent model could not be built from current atoms configuration ...')

                # Raise error if hit the maximum GP size.
                if self.total_scf_calls > self.MAX_STEPS:
                    raise RuntimeError(f'More than {self.MAX_STEPS} steps.  ...')
        self.dump()

    def conflict_check(self):
        if self.atoms.constraints and self.f_reorient:
            logger.warning('constraints exist, reorient turn off')
            self.f_reorient = False

    def reset_stat(self):
        self.surrogate.prior_cpu_time = []
        self.surrogate.prior_wall_time = []
        self.surrogate.predict_time = []
        self.qm_time = []
        self.train_time = []

    def run(self,# noqa
            atoms: Atoms,
            fmax: float = 0.05,
            fnorm: float = float('inf'),
            steps: Optional[int] = None,
            verbose: bool = False) -> Tuple[bool, Atoms]:
        """Run geometry optimization.

        Args:
            atoms (Atom):
            fmax (float, optional): Force max convergence condition.
            fnorm (float, optional): Force norm convergence condition. sqrt(sum(fi**2))
            steps (Optional[int], optional): Maximum number of steps.

        Returns:
            Tuple[bool, Atom]: If the optimization converged and the final geometry.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError(f'Expected ase.Atoms but received {type(atoms)} instead ...')
        if len(atoms) > 100:
            warnings.warn(f'There are more than 100 atoms in the unit cell ...')

        if verbose:
            print(f'number of atoms = {len(atoms)}')
            print(f'formula = {atoms.get_chemical_symbols()}')
            print(f'fmax = {fmax} eV/A')
            print(f'fnorm = {fnorm} eV/A')
            print(f'surrogate size = {len(self.surrogate.gp_xyz)}')
            print(f'update_prior_strategy = {self.surrogate.update_prior_strategy}')

        # -----------------------------------------------------
        # NOTE(deh): kludge to set atoms
        self.atoms = atoms.copy()
        self.conflict_check()
        self.atoms.set_calculator(atoms.get_calculator())
        # -----------------------------------------------------

        # Construct qm_calculator
        self.qm_calc = QMCalc(self.atoms, force_consistent=self.force_consistent)
        self.reset_stat()
        if not self.qm_atoms_ls:
            # Update qm calculator state with initial position, energy, force
            r0 = self.atoms.get_positions().reshape(-1)
            e0, f0 = self._call_qm_calc(r0)
        elif len(self.qm_atoms_ls[-1].atoms) != len(self.atoms):
            # NOTE(deh): the last atoms state is from a different run and was not fit
            #            in other words, it's converged but on a different molecule
            self._delete_atoms_state()

            r0 = self.atoms.get_positions().reshape(-1)
            e0, f0 = self._call_qm_calc(r0)

        elif not np.allclose(self.qm_atoms_ls[-1].atoms.get_positions(), self.atoms.get_positions()):
            # NOTE(deh): the last atoms state is from a different run and was not fit
            #            in other words, it's converged
            self._delete_atoms_state()

            r0 = self.atoms.get_positions().reshape(-1)
            # e0, f0 = self.qm_calc.call_qm_calc(r0)
            e0, f0 = self._call_qm_calc(r0)

        self.fmax = fmax
        self.fnorm = fnorm
        if steps:
            self.MAX_STEPS = steps

        converged = Dynamics.run(self)
        atoms_p = self.atoms

        # -----------------------------------------------------
        # NOTE(deh): kludge to set atoms
        del self.__dict__['atoms']
        # -----------------------------------------------------

        return converged, atoms_p

    # =========================================================
    # ASE Book-keeping
    # =========================================================

    def fit_to_batch(self):
        raise RuntimeError('Don\'t call me ...')
        # NOTE(deh): from ASE GPMin
        # ratio = self.val_noise / self.kernel.weight
        # self.fit_hyperparameters(np.array(self.qm_xyz_ls), np.array(self.qm_energy_grad_ls), eps=self.eps)
        # self.val_noise = ratio * self.kernel.weight

    def dump(self):  # fix this two for dump and load
        # NOTE(deh): from ASE GPMin
        if world.rank == 0 and self.restart is not None:
            with open(self.restart, 'wb') as fd:
                write_json(fd, (self.qm_calc.qm_xyz_ls, self.qm_calc.qm_energy_grad_ls))

    def read(self):  # fix this two for dump and load
        # NOTE(deh): from ASE GPMin
        self.qm_calc.qm_xyz_ls, self.qm_calc.qm_energy_grad_ls = self.load()

    def call_observers(self):
        if self.save_restart:
            import dill as pickle
            with open(self.save_restart, 'wb') as f:
                pickle.dump(self, f)
        for function, interval, args, kwargs in self.observers:
            if 'atoms' in kwargs:
                kwargs.__delitem__('atoms')
            call = False
            # Call every interval iterations
            if interval > 0:
                if (self.nsteps % interval) == 0:
                    call = True
            # Call only on iteration interval
            elif interval <= 0:
                if self.nsteps == abs(interval):
                    call = True
            if call:
                function(self.atoms, *args, **kwargs)

    def opt_hyperparameters(self,
                            qm_atoms_ls: Union[None, List[MADGPAtoms]] = None,
                            qm_xyz_ls: Union[None, List[np.array]] = None,
                            qm_energy_grad_ls: Union[None, List[np.array]] = None,
                            theta0=None,
                            prior_subtracted=False,
                            bounds=None,
                            skip_idx: Optional[Sequence[int]] = (0,)):
        skip_idx = skip_idx or []
        qm_atoms_ls = qm_atoms_ls or self.qm_atoms_ls
        qm_xyz_ls = qm_xyz_ls or self.qm_xyz_ls
        qm_energy_grad_ls = qm_energy_grad_ls or self.qm_energy_grad_ls
        theta0 = theta0 if theta0 is not None else self.surrogate.kernel.hyp_para
        # len_ls = [len(x) if x.shape else 1 for x in theta0]
        x0 = self.surrogate.numlib.array(theta0)
        qm_xyz_ls = [self.surrogate.numlib.array(x) for x in qm_xyz_ls]
        qm_energy_grad_ls = [self.surrogate.numlib.array(x) for x in qm_energy_grad_ls]
        def f(theta):
            x = self.surrogate.numlib.array(theta)
            f, grad = self.surrogate.calc_marginal_likelihood_with_gradient(qm_atoms_ls, qm_xyz_ls,
                                                                            qm_energy_grad_ls, x,
                                                                            prior_subtracted=prior_subtracted)
            logger.debug(f'Optimization of hyperparameters:theta= {x} f = {f}, grad = {grad}')
            grad = np.hstack(grad)
            # for idx in skip_idx:
            grad[skip_idx] = 0
            return -f, -grad

        r = scipy.optimize.minimize(f, x0, jac=True, method='SLSQP' if bounds else 'BFGS', options={'disp': True},
                                    tol=1e-2
                                    , bounds=bounds)
        if r.success:
            # xf = [r.x[i:i + len_ls[i]] for i in range(len(len_ls))]
            return r.x
        else:
            logger.warning('Optimization of hyperparameters failed, using initial values ...')
            return theta0
