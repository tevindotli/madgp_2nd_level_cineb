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
import logging
import threading

try:
    import os

    # optional  tblite import,we need import it before torch to avoid issue. https://github.com/tblite/tblite/issues/110
    os.environ['OMP_NUM_THREADS'] = '16'
    from tblite.ase import TBLite
except ImportError:
    pass
import multiprocessing
import os
import psutil
from typing import Union, List
import socket
from tempfile import mkdtemp

try:
    from xtb.ase.calculator import XTB
except ImportError:
    pass
import ase.calculators.calculator
from ase import Atoms
import numpy as np
from ase.calculators.calculator import Calculator

from madgp.gplib.madgp_atoms import MADGPAtoms
from jax import numpy as jnp
from madgp.gplib.utils import MOPAC_FIX as MOPAC
from madgp.gplib.utils import Gaussian_fix as Gaussian
from madgp.gplib.utils import Dftb_fix as Dftb
from ase.calculators.morse import MorsePotential
from abc import ABC, abstractmethod
import pathlib


class ExternalPrior(ABC):
    """
    This is abstract class for external prior, all prior should implement all abstractmethod.
    """

    @abstractmethod
    def get_energy(self,
                   x_atoms: Union[Atoms, MADGPAtoms],
                   x: np.ndarray,
                   shift: float = 0.0,
                   ) -> float:
        """

        Args:
            shift: Energy shift :E_prior' = E_prior + shift
            x_atoms: MADGPAtoms atoms object
            x: 3N position jnp or np array

        Returns: Energy [ev]!

        """

    @abstractmethod
    def get_gradient(self,
                     x_atoms: Union[Atoms, MADGPAtoms],
                     x: np.ndarray
                     ) -> Union[np.ndarray, jnp.ndarray]:
        """

        Args:
            x_atoms: MADGPAtoms atoms object
            x: 3N position jnp or np array


        Returns: 3N array of gradient [dE/dq_1, dE/dq_2...dE/dq_n] [ev/A]

        """

    @abstractmethod
    def get_energy_gradient(self,
                            x_atoms: Union[Atoms, MADGPAtoms],
                            x: np.ndarray,
                            shift: float = 0.0
                            ) -> Union[np.ndarray, jnp.ndarray]:
        """

        Args:
            shift: Energy shift :E_prior' = E_prior + shift
            x_atoms: MADGPAtoms atoms object
            x: 3N position jnp or np array


        Returns: 1+3N array of [energy+shift, gradient] [E,dE/dq_1, dE/dq_2...dE/dq_n] [ev,ev/A]

        """

    def __call__(self,
                 atoms: Union[Atoms, MADGPAtoms],
                 x: np.ndarray):
        """
        for compatibility, do not use, do not delete

        Args:
            atoms: atoms
            x: coord

        Returns: Energy [ev]

        """
        return self.get_energy(atoms, x)


class ExternalASEPrior(ExternalPrior, ABC):
    thread_safe = False

    def __init__(self, *args, **kwargs):
        self._atoms: Union[Atoms, None] = None
        self.last_x: Union[np.ndarray, jnp.ndarray, None] = None  # reserved for future
        self.last_calc = None
        self.max_e = 0
        self.tmp_prefix = 'tmp'  # Deprecated
        if os.getenv('TMPDIR'):
            self.tmp_prefix = os.getenv('TMPDIR')

    @property
    def get_calc_label(self):
        hostname = socket.gethostname()
        return self.tmp_prefix + f'/{hostname}_{os.getpid()}_{threading.get_ident()}'

    @property
    def atoms(self) -> Union[Atoms, None]:
        return self._atoms

    @atoms.setter
    def atoms(self, x_atoms: Union[MADGPAtoms, Atoms]):
        if isinstance(x_atoms, MADGPAtoms):
            x_atoms = x_atoms.atoms
        if self._atoms:
            if not np.array_equal(self._atoms.get_atomic_numbers(), x_atoms.get_atomic_numbers()):
                # refresh max_e in case prior is repeated used, which should not.
                self.max_e = 0
        self._atoms = x_atoms.copy()
        self._atoms.calc = self.calc
        self._atoms.calc.parameters['charge'] = x_atoms.info.get('charge', 0)
        self._atoms.calc.parameters['mult'] = x_atoms.info.get('mult', 1)

    def get_energy(self, x_atoms: Union[Atoms, MADGPAtoms], x: np.ndarray, shift: float = 0.0) -> float:
        x = np.array(x)
        try:
            if not np.array_equal(x, self.last_x) or self.last_calc != self.calc:
                self.atoms = x_atoms
                self.atoms.set_positions(x.reshape(-1, 3))
                self.last_x = x
            e = self.atoms.get_potential_energy()
            self.max_e = max(e, self.max_e)
            self.last_x = x
            self.last_calc = self.atoms.calc
            return e + shift
        except Exception as e:
            logging.warning(f'prior crashed, using backup calc,trackback:{e}')
            self.atoms = x_atoms
            self.atoms.calc = self.backup_calc()
            self.atoms.set_positions(x.reshape(-1, 3))
            e = self.atoms.get_potential_energy() + self.max_e
            return e + shift

    def get_gradient(self, x_atoms: Union[Atoms, MADGPAtoms], x: np.ndarray) -> jnp.ndarray:
        x = np.array(x)
        try:
            self.atoms = x_atoms  # This may not be needed every time
            self.atoms.set_positions(x.reshape(-1, 3))
            self.last_x = x
            grad = np.array(-self.atoms.get_forces().reshape(-1))
            if grad.shape != x.flatten().shape:
                raise ValueError('Gradient shape does not match x shape')
            return grad
        except Exception as e:
            logging.warning(f'prior crashed, using backup calc,trackback:{e}')
            self.atoms = x_atoms
            self.atoms.calc = self.backup_calc()
            self.atoms.set_positions(x.reshape(-1, 3))
            grad = np.array(-self.atoms.get_forces().reshape(-1))
            return grad

    def get_energy_gradient(self, x_atoms: Union[Atoms, MADGPAtoms], x: np.ndarray, shift: float = 0.0) -> np.ndarray:
        try:
            self.atoms = x_atoms
            x = np.array(x)
            self.atoms.set_positions(x.reshape(-1, 3))
            grad = np.array(-self.atoms.get_forces().reshape(-1))
            if grad.shape != x.flatten().shape:
                raise ValueError('Gradient shape does not match x shape')
            e = self.atoms.get_potential_energy()
            self.max_e = max(e, self.max_e)
            if isinstance(shift, (float, np.floating)) or shift.shape == ():
                return np.concatenate([jnp.array([e + shift]), grad])
            else:
                return np.array([[e + s, *grad] for s in shift])
        except Exception as e:
            logging.warning(f'prior crashed, using backup calc,trackback:{e}')
            self.atoms = x_atoms
            self.atoms.calc = self.backup_calc()
            self.atoms.set_positions(x.reshape(-1, 3))
            grad = self.get_gradient(x_atoms, x)
            e = self.atoms.get_potential_energy() + self.max_e
            if isinstance(shift, (float, np.floating)):
                return np.concatenate([jnp.array([e + shift]), grad])
            elif isinstance(shift, np.ndarray):
                return np.array([[e + s, *grad] for s in shift])

    @property
    @abstractmethod
    def calc(self) -> ase.calculators.calculator.Calculator:
        """

        Returns:calc obj from ase

        """
        ...

    @property
    def backup_calc(self) -> Union[None, ase.calculators.calculator.Calculator]:
        """
        backup calc is required here to avoid undefined PES since ASE may crash
        Returns: a fallback Calculator obj
        """
        return None


class MopacPrior(ExternalASEPrior):

    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return MOPAC(label=f'{self.get_calc_label}/mopac_prior', task='UHF GRAD 1SCF')

    def backup_calc(self):
        return MorsePotential()


class GaussianPM7Prior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_pm7_prior', method='pm7',
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)')

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianPM3Prior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_pm3_prior', method='pm3',
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)')

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianPM6Prior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_pm6_prior', method='pm6',
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)')

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class DFTBPrior(ExternalASEPrior):

    @property
    def calc(self):
        # PID for multiple job overwrite issue
        # kpts may need for pbc
        return Dftb(label=f'{self.get_calc_label}/dftbprior', )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()
class DFTBSCCPrior(ExternalASEPrior):


    @property
    def calc(self):
        # PID for multiple job overwrite issue
        # kpts may need for pbc
        return Dftb(label=f'{self.get_calc_label}/dftbprior',
        Hamiltonian_SCC='Yes',
        Hamiltonian_SCCTolerance = 1e-5,
        Hamiltonian_MaxAngularMomentum_ = '',
        Hamiltonian_MaxAngularMomentum_H = 's',
        Hamiltonian_MaxAngularMomentum_C = 'p',
        Hamiltonian_MaxAngularMomentum_O = 'p',
        Hamiltonian_MaxAngularMomentum_Mg = 'p',
        Hamiltonian_MaxAngularMomentum_F = 'p',
        Hamiltonian_MaxAngularMomentum_N = 'p',
        Hamiltonian_MaxAngularMomentum_S = 'd',
        Hamiltonian_ThirdOrderFull = 'Yes',
        Hamiltonian_HCorrection_ = '',
        Hamiltonian_HCorrection_Damping_ = '',
        Hamiltonian_HCorrection_Damping_Exponent  = 4.00,
        Hamiltonian_HubbardDerivs_  = '',
        Hamiltonian_HubbardDerivs_H=-0.1857,
        Hamiltonian_HubbardDerivs_O=-0.1575,
        Hamiltonian_HubbardDerivs_Mg=-0.02,
        Hamiltonian_HubbardDerivs_F=-0.1623,
        Hamiltonian_HubbardDerivs_N=-0.1535,
        Hamiltonian_HubbardDerivs_S=-0.11,
        Hamiltonian_HubbardDerivs_C=-0.1492,
                    )


    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()

class GaussianAM1Prior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_am1_prior', method='AM1',
                        mem='8GB',
                        nprocshared=8,
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)')

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianB3LYPPrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_b3lyp_prior',
                        method='UB3LYP',
                        basisfile=os.path.dirname(os.path.realpath(__file__)) + '/MG3S.gbs',
                        mem='8GB',
                        nprocshared=8,
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)'
                        )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianM062XPrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_M062X_prior',
                        method='UM062X',
                        basisfile=os.path.dirname(os.path.realpath(__file__)) + '/MG3S.gbs',
                        mem='8GB',
                        nprocshared=8,
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)'
                        )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianMN15LPrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_MN15L_prior',
                        method='UMN15L',
                        basisfile=os.path.dirname(os.path.realpath(__file__)) + '/MG3S.gbs',
                        mem='8GB',
                        nprocshared=8,
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)'
                        )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianPBEPrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_pbe_prior',
                        method='UPBE0',
                        basisfile=os.path.dirname(os.path.realpath(__file__)) + '/MG3S.gbs',
                        mem='8GB',
                        nprocshared=8,
                        extra='SCF(xqc) IOp(2/9=2000, 2/12=1,2/15=3)'
                        )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class GaussianUFFPrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return Gaussian(label=f'{self.get_calc_label}/gaussian_uff_prior',
                        method='uff IOp(2/12=1 2/15=3)',
                        )

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class Xtb2Prior(ExternalASEPrior):
    """Note set OMP_STACKSIZE=10G or less to avoid oom error.
    See Also:https://github.com/grimme-lab/xtb/issues/877"""
    thread_safe = True
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._calc = XTB(method="GFN2-xTB", verbosity=0)

    @property
    def calc(self):
        return self._calc

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()

    def __setstate__(self, state):
        """Restore the unpicklable entries."""
        self.__dict__.update(state)
        self._calc = XTB(method="GFN2-xTB", verbosity=0)
        self.last_calc = None
        if hasattr(self, '_atoms'):
            if self._atoms:
                self._atoms.calc = self._calc

    def __getstate__(self):
        """Remove the unpicklable entries."""
        dct = self.__dict__.copy()
        dct.pop('_calc')
        dct.pop('last_calc')
        if dct.get('_atoms'):
            dct['_atoms'].calc = None
        return dct

class GFNFFPrior(ExternalASEPrior):
    thread_safe = True
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._calc = XTB(method="GFNFF", verbosity=0)

    @property
    def calc(self):
        return self._calc

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()

    def __setstate__(self, state):
        """Restore the unpicklable entries."""
        self.__dict__.update(state)
        self._calc = XTB(method="GFNFF", verbosity=0)
        self.last_calc = None
        if hasattr(self, '_atoms'):
            self._atoms.calc = self._calc

    def __getstate__(self):
        """Remove the unpicklable entries."""
        dct = self.__dict__.copy()
        dct.pop('_calc')
        dct.pop('last_calc')
        if dct.get('_atoms'):
            dct['_atoms'].calc = None
        return dct

class MorsePrior(ExternalASEPrior):
    thread_safe = True
    @property
    def calc(self) -> ase.calculators.calculator.Calculator:
        return MorsePotential()


class ExternalSmartPrior(ExternalASEPrior, ABC):

    def __init__(self, disable_prior=True):
        """

        Args:
            disable_prior: bool default True
                turn on auto remove prior or not
                use for conformer search paper
        """
        super().__init__()
        self._calc = self.calc_ls[0]
        self.disable_prior = disable_prior

    @property
    @abstractmethod
    def calc_ls(self) -> List[Calculator]:
        ...

    @property
    def calc(self) -> ase.calculators.calculator.Calculator:
        return self._calc

    @calc.setter
    def calc(self, calc: Calculator):
        self._calc = calc

    def remove_current_prior(self):
        if self.disable_prior:
            self.calc_ls.remove(self.calc)


class SemiEmpiricalSmartPrior(ExternalSmartPrior):
    thread_safe = True
    GaussianPM7 = GaussianPM7Prior().calc
    GaussianPM6 = GaussianPM6Prior().calc
    GaussianPM3 = GaussianPM3Prior().calc
    _calc_ls = [GaussianPM7, GaussianPM6, GaussianPM3]

    @property
    def calc_ls(self) -> List[Calculator]:
        return self._calc_ls

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


class DFTSmartPrior(ExternalSmartPrior):
    thread_safe = True
    B3LYP = GaussianB3LYPPrior().calc
    MN15L = GaussianMN15LPrior().calc
    PBE = GaussianPBEPrior().calc
    GaussianPM7 = GaussianPM7Prior().calc
    GaussianPM6 = GaussianPM6Prior().calc
    GaussianPM3 = GaussianPM3Prior().calc
    _calc_ls = [B3LYP, PBE, MN15L, GaussianPM7, GaussianPM6, GaussianPM3]

    @property
    def calc_ls(self) -> List[Calculator]:
        return self._calc_ls

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()
