from typing import Union, List, Iterable,Callable

import numpy as np
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError, Calculator
from plum import dispatch

from madgp.gplib.gp_pes import GPPES, PriorType
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.prior import  ExternalSmartPrior, ExternalASEPrior
from ase.calculators.morse import MorsePotential



class FakeCalc(Calculator):
    implemented_properties = ['energy']

    def set_acq(self, gppes: GPPES):
        self.gppes = gppes
        self.last_e = None
        self.last_r = [0]
        self.last_f = []
        self.label = str(gppes)


    def get_potential_energy(self, atoms: Atoms = None, force_consistent=False):
        if force_consistent:
            raise PropertyNotImplementedError
        r = atoms.get_positions().flatten()
        if not np.allclose(r, self.last_r,rtol=0):
            self.last_r = r
            self.last_e, self.last_f = self.gppes.predict(MADGPAtoms(atoms), r)
            # for i in atoms.constraints:
            #     i: FixAtoms
            #     i.adjust_forces(self,self.last_f)
        else:
            pass
        return self.last_e

    def get_forces(self, atoms: Atoms = None):
        r = atoms.get_positions().flatten()
        if not np.allclose(r, self.last_r,rtol=0):
            self.last_r = r
            self.last_e, self.last_f = self.gppes.predict(atoms_x=MADGPAtoms(atoms), x=r)
            # for i in atoms.constraints:
            #     i: FixAtoms
            #     i.adjust_forces(self,self.last_f)
        else:
            pass
        return - self.last_f.reshape(-1,3)


@dispatch
def convert_gppes_ase_calc(prior: GPPES) -> FakeCalc:
    calc = FakeCalc()
    calc.set_acq(prior)
    return calc


@dispatch
def convert_gppes_ase_calc(prior: ExternalASEPrior) -> Calculator:
    calc = prior.calc
    return calc


class GPPESPrior(ExternalSmartPrior):
    def __init__(self, priors: Union[PriorType, Iterable[PriorType]]):
        """
        GPPESPrior is a wrapper for GPPES to be used as a prior in madgp.
        :param priors: Union[PriorType, Iterable[PriorType]]    a GPPES or a list of GPPES
        """
        if not isinstance(priors, Iterable):
            priors = [priors]
        self.gppes = priors
        self._calc_ls = []
        self.init_all_calcs()
        super().__init__(disable_prior=False) # avoid disable any prior from adaptive GPPES priors.

    def init_all_calcs(self):
        for pes in self.gppes:
            self._calc_ls += [convert_gppes_ase_calc(pes)]

    @property
    def calc_ls(self) -> List[Calculator]:
        return self._calc_ls

    def backup_calc(self):
        return MorsePotential()

    def remove_pes_prior(self):
        """
        Remove PES prior from the prior of this 'prior'
        use to avoid stacking surrogate PES in meta-opt

        :return: None
        """
        for calc in self._calc_ls: # loop current prior's calc
            if type(calc) is FakeCalc:
                    self._calc_ls.remove(calc)




