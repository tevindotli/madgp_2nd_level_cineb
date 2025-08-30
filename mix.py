import logging
import os
import socket
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from ase.data import vdw_radii

from madgp.gplib.utils import Gaussian_fix as Gaussian
from ase.calculators.morse import MorsePotential
from madgp.gplib.prior.force_fields import CustomLjAB, CustomLjAB2

from madgp.gplib.prior import ExternalASEPrior
from madgp.gplib.utils import Dftb_fix as Dftb

AtomFilterType = List  # Callable[[Atoms],Atoms]
CalcType = Tuple[AtomFilterType, Calculator]
CalcsType = List[CalcType]
logger = logging.getLogger(__name__)

class MixCalc(Calculator):
    implemented_properties = ['energy', 'forces']

    def __init__(self, calcs: CalcsType, *args, label='mixcalc', **kwargs):
        super().__init__(*args, label=label, **kwargs)
        self.calcs: CalcsType = calcs

    def calculate(self, atoms=None, *args, **kwargs):
        """Do the calculation.
        Subclasses need to implement this, but can ignore properties
        and system_changes if they want.  Calculated properties should
        be inserted into results dictionary like shown in this dummy
        example::

            self.results = {'energy': 0.0,
                            'forces': np.zeros((len(atoms), 3)),
                            }

        The subclass implementation should first call this
        implementation to set the atoms attribute and create any missing
        directories.
        """

        if atoms is not None:
            self.atoms: Atoms = atoms.copy()
        if not os.path.isdir(self._directory):
            os.makedirs(self._directory)
        energy = 0
        forces = np.zeros((len(atoms), 3))
        for atoms_idx, calc in self.calcs:
            calc.label = self.label
            atoms_partial = self.atoms[atoms_idx]
            if len(atoms_partial) == 0:
                # Avoid empty system
                continue
            calc.calculate(atoms_partial.copy(), properties=['energy', 'forces'])
            energy += calc.results['energy']
            forces[atoms_idx] += calc.results['forces']
        self.results = {'energy': energy,
                        'forces': forces}

    def __getstate__(self):
        """
        Remove get_spin_polarized from state, which is not pickleable
        Returns:
        """

        state = self.__dict__.copy()
        try: ### Tevin Li
            del state['get_spin_polarized']
        except: ### Tevin Li
            pass #### Tevin Li
        return state


def gen_surface_mix_calc(mol: Atoms) -> MixCalc:
    """
    Generate surface chemistry calculator for prior
    Args:
        mol: Ase.Atoms

    Returns: MixCalc
    MixCalc is an Ase Calculator subtype
    """
    # DFTB 3ob support list ref :https://dftb.org/parameters/download
    dftb_enable = [35, 6, 20, 17, 9, 1, 53, 19, 12, 7, 11, 8, 15, 16, 30]
    gf2n_enable = [14, ]
    all_organic_enable = dftb_enable + gf2n_enable
    r = mol.get_positions()
    organic_idx = np.where(np.isin(mol.get_atomic_numbers(), all_organic_enable))[0]
    full_idx = np.arange(len(mol))
    soild_idx = np.setdiff1d(full_idx, organic_idx)
    soild_idx_for_lj = []
    # only consider r_ij < r_vdw * 1.5 in LJ potential
    for i in soild_idx:
        for j in organic_idx:
            r = mol.get_distance(i, j)
            vdw = vdw_radii[mol[i].number] + vdw_radii[mol[j].number]
            if np.isnan(vdw):
                vdw = 3.0
            if r < 1.5 * vdw:
                soild_idx_for_lj.append(i)
                break
    soild_idx_for_lj = np.array(soild_idx_for_lj)
    lj_calc = CustomLjAB2(mol, organic_idx, soild_idx_for_lj)
    kpts = [1, 1, 1] if mol.pbc is not None else None
    calcs = []
    if organic_idx.any():
        if np.isin(mol.get_atomic_numbers()[organic_idx], dftb_enable).all():
            calcs += [(organic_idx, Dftb(kpts=kpts, Hamiltonian_SCC='No',
                                         Hamiltonian_MaxAngularMomentum_='',
                                         Hamiltonian_MaxAngularMomentum_H='s',
                                         Hamiltonian_MaxAngularMomentum_C='p',
                                         Hamiltonian_MaxAngularMomentum_O='p',
                                         Hamiltonian_MaxAngularMomentum_Mg='p',
                                         Hamiltonian_MaxAngularMomentum_F='p',
                                         Hamiltonian_MaxAngularMomentum_N='p',
                                         Hamiltonian_MaxAngularMomentum_S='d',
                                         Hamiltonian_MaxAngularMomentum_Cl='d',
                                         Hamiltonian_MaxAngularMomentum_Br='d',
                                         Hamiltonian_MaxAngularMomentum_P='d',
                                         Hamiltonian_ThirdOrderFull='Yes',
                                         Hamiltonian_HCorrection_='',
                                         Hamiltonian_HCorrection_Damping_='',
                                         Hamiltonian_HCorrection_Damping_Exponent=4.00,
                                         Hamiltonian_HubbardDerivs_='',
                                         Hamiltonian_HubbardDerivs_H=-0.1857,
                                         Hamiltonian_HubbardDerivs_O=-0.1575,
                                         Hamiltonian_HubbardDerivs_Mg=-0.02,
                                         Hamiltonian_HubbardDerivs_F=-0.1623,
                                         Hamiltonian_HubbardDerivs_Cl=-0.0697,
                                         Hamiltonian_HubbardDerivs_N=-0.1535,
                                         Hamiltonian_HubbardDerivs_S=-0.11,
                                         Hamiltonian_HubbardDerivs_P=-0.14,
                                         Hamiltonian_HubbardDerivs_Br=-0.0573,
                                         Hamiltonian_HubbardDerivs_C=-0.1492, ))]
        else:
            logger.warning('Some atoms are not supported by DFTB, use GFN2-XTB instead')
            try:
                import os
                # optional  tblite import,we need import it before torch to avoid issue. https://github.com/tblite/tblite/issues/110
                os.environ['OMP_NUM_THREADS'] = '16'
                from tblite.ase import TBLite
            except ImportError:
                pass
            calcs += [(organic_idx, TBLite(method="GFN2-xTB", verbosity=0))]
    if soild_idx.any():
        calcs += [(soild_idx, EMT())]
    if soild_idx.any() and organic_idx.any():
        calcs += [(list(range(len(mol))), lj_calc)]

    calc = MixCalc(calcs)
    return calc


class SurfaceMixPrior(ExternalASEPrior):

    def __init__(self, atoms: Atoms, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._calc = gen_surface_mix_calc(atoms)
        self._calc.label = f'{self.tmp_prefix}/dftbprior{os.getpid()}{socket.gethostname()}/SurfaceMixPrior'  # deal with multi-thread later

    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return self._calc

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()


def gen_surface_mix_calc2(mol: Atoms, organic_idx: List) -> MixCalc:
    """
    Generate surface chemistry calculator for prior
    Args:
        mol: Ase.Atoms

    Returns: MixCalc
    MixCalc is an Ase Calculator subtype
    """
    try:
        import os
        # optional  tblite import,we need import it before torch to avoid issue. https://github.com/tblite/tblite/issues/110
        os.environ['OMP_NUM_THREADS'] = '16'
        from tblite.ase import TBLite
    except ImportError:
        pass
    dftb_enable = [35, 6, 20, 17, 9, 1, 53, 19, 12, 7, 11, 8, 15, 16, 30]
    organic_idx = np.array(organic_idx)
    # rest of atoms are handled seprately
    full_idx = np.arange(len(mol))
    soild_idx = np.setdiff1d(full_idx, organic_idx)
    lj_calc = CustomLjAB2(mol, organic_idx, soild_idx)
    kpts = [1, 1, 1] if mol.pbc is not None else None
    calcs = []
    if organic_idx.any():
        if np.isin(mol.get_atomic_numbers()[organic_idx], dftb_enable).all():
            calcs += [(organic_idx, Dftb(kpts=kpts))]
        else:
            logger.warning('Some atoms are not supported by DFTB, use GFN2-XTB instead')
            calcs += [(organic_idx, TBLite(method="GFN2-xTB", verbosity=0))]
    if soild_idx.any():
        calcs += [(soild_idx, EMT())]
    if soild_idx.any() and organic_idx.any():
        calcs += [(list(range(len(mol))), lj_calc)]

    calc = MixCalc(calcs)
    return calc


class SurfaceMixPrior2(ExternalASEPrior):
    """
    LJ cross term version2.

    """

    def __init__(self, atoms: Atoms, partition, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.partition = partition
        self._calc = gen_surface_mix_calc2(atoms, partition)
        self._calc.label = f'{self.tmp_prefix}/dftbprior{os.getpid()}{socket.gethostname()}/SurfaceMixPrior'  # deal with multi-thread later

    @property
    def calc(self):
        # PID for multiple job overwrite issue
        return self._calc

    def backup_calc(self):
        """

        Returns:

        """
        return MorsePotential()
