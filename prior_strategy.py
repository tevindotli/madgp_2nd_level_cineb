import numpy as np
from typing import Union, List
from madgp.gplib.prior import MADGPPrior, ExternalSmartPrior
import logging

logger = logging.getLogger(__name__)

def average(prior:MADGPPrior, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
    av_e = np.array(qm_energy_grad_ls)[:, 0]
    av_e = np.mean(av_e, axis=0)
    prior.set_prior(lambda x_atoms, x: av_e)


def maximum(prior:MADGPPrior, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
    max_e = np.array(qm_energy_grad_ls)[:, 0]
    max_e = np.max(max_e, axis=0)
    prior.set_prior(lambda x_atoms, x: max_e)


def add_maximum(prior:MADGPPrior, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
    max_e = np.array(qm_energy_grad_ls)[:, 0]
    max_e = np.max(max_e, axis=0)
    prior.set_prior(prior.prior_func_, max_e)  # changelog avoid stacking lambda anf fix surrogate dump

def add_minimum(prior:MADGPPrior, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
    min_e = np.array(qm_energy_grad_ls)[:, 0]
    min_e = np.min(min_e, axis=0)
    prior.set_prior(prior.prior_func_, min_e)  # changelog avoid stacking lambda anf fix surrogate dump

def init(prior:MADGPPrior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls):
    prior.set_prior(prior.prior_func_)
    prior.update_prior_flag = False


def shift_prior(prior:MADGPPrior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, n: int, excited_shift: float, excited_index: int, use_min=False):
    """

    :param n: index to shift the energy. eg:
    >>> shift_prior(prior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls,-1)
    will shift Prior = PES(n-1) - E_prior(n-1) + E_qm(n-1) before the prediction call of n steps
    >>> shift_prior(prior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0)
    will shift Prior = PES(N) - E_prior(n0) + E_qm(n0) to align E_qm(0) = E_prior(0)
    :param use_min: use min shift from all n
    >>> shift_prior(prior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1,True)
    will shift Prior = _n(PES(n-1) - E_prior(n-1) + E_qm(n-1)) to align E_qm(0) = E_prior(0)
    :param safe:  avoid unreasonable shift by ignore the abs(deltaE - E_average) > 0.5 eV
    :return: None

    """
    prior_func = prior.prior_func_
    qm_e = qm_energy_grad_ls[n][0]
    from madgp.gplib.energy_force_gp_pes import EnergyForceGPPES
    from madgp.gplib.energy_force_internal_gp_pes import EnergyForceInternalGPPES
    from madgp.CI.CI_ef_bcm_multi import EnergyForceRBCMMultiGPPES
    if isinstance(prior_func, EnergyForceGPPES) or isinstance(prior_func, EnergyForceInternalGPPES):
        raise NotImplementedError('EnergyForceGPPES and EnergyForceInternalGPPES not supported')
        # prior_e = prior_func.predict_val(qm_atoms_ls[n], self.numlib.array(qm_xyz_ls[n]))
    if isinstance(prior_func, EnergyForceRBCMMultiGPPES):
        prior_e, prior_g, cov = prior_func.predict_f_df_cov(qm_atoms_ls[n], qm_xyz_ls[n])
        if excited_index is None:
            excited_index = 0
        prior_e = prior_e[excited_index]
    else:
        prior_e = prior_func(qm_atoms_ls[n],
                             qm_atoms_ls[n].atoms.get_positions().reshape(-1))
    if excited_shift is None: ##initial shift for ground state prior
        print("not excited")
        shift = -prior_e + qm_e ## "shift" for ground state prior 
    #initial_prior_func = prior_list[0].prior_func_
    #shift = initial_prior_func(qm_atoms_ls[n], qm_atoms_ls[n].atoms.get_positions().reshape(-1))
    #max_e = np.array(qm_energy_grad_ls)[:, 0]
    #max_e = np.max(max_e, axis=0)
    #shift = max_e

    if excited_shift is not None:
        print("excited")
        max_e = np.array(qm_energy_grad_ls)[:, 0]
        max_e = np.max(max_e, axis=0)
        shift = max_e + excited_shift - np.array(qm_energy_grad_ls)[:, 0][0] + np.array(e_grad_list[0])[:, 0][0]
    #if prior_list is not None:
        if isinstance(prior_func, EnergyForceRBCMMultiGPPES):
            initial_prior_func = prior_func.prior[0].prior_func_
        else:
            initial_prior_func = prior_list[0].prior_func_
        shift = shift - initial_prior_func(qm_atoms_ls[0], qm_atoms_ls[0].atoms.get_positions().reshape(-1))
    #if update_prior_strategy is not None:
    #    if update_prior_strategy[0] == 'add-maximum':
    #        print("add max found")
    #        max_e = np.array(e_grad_list[0])[:, 0]
    #        max_e = np.max(max_e, axis=0)
    #        print(max_e)
    #        shift = shift + max_e
#        if update_prior_strategy[0] == 'init_shift':
#            init_shift = np.array(e_grad_list[0])[:, 0]
#            init_shift = init_shift[0]
#            shift = shift + init_shift
    print("shift")
    print(shift)
    if use_min:
        shift = min(shift,prior.shift_value)
        prior.set_prior(prior.prior_func_, shift)
        logger.debug(f'PES shift: {shift}')
    elif excited_shift is not None:
        prior.set_prior(initial_prior_func, shift)
        logger.debug(f'PES shift: {shift}')
    else:
        prior.set_prior(prior.prior_func_, shift)
        logger.debug(f'PES shift: {shift}')

def init_shift(prior:MADGPPrior,qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
    # shift surrogate PES using 1st point of QM Energy. Prior = PES(N) - E_prior(N0) + E_qm(N0)
    prior_list=None#list containing (ground state prior, excited state prior); not needed for shifting of ground state prior
    update_prior_strategy=None #list containing (ground state prior strategy, excited state prior strategy); not needed for shifting of ground state prior
    e_grad_list=None #list containing ([energy-gradient vectors for ground state], [energy-gradient vectors for excited state]); not needed for shifting of ground state prior
    shift=None ##Meaning: excited shift is none, do not implement excited shift (essentially, a flag to turn on or off)
    excited_index=None #### excited state energy (if calculated)- only for excited state priors, not applicable for ground state
    shift_prior(prior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0, shift, excited_index) 
    #shift_prior(prior, prior_list=None, update_prior_strategy=None, e_grad_list=None, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0)
    prior.update_prior_flag = False

def excited_shift(prior:MADGPPrior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None, shift=None, excited_index=None):
    # provides the shift and excitation of a ground state surrogate PES that has undergone an init_shift: Excited State Prior = [PES(N) - E_prior(N0) + E_qm(N0)] + (E_exc(N0) - E_ground(N0))+ max(E_exc(xi) |i = 0, 1, 2, ...N) - E_exc(N0)
    shift_prior(prior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, 0, shift, excited_index)
    prior.update_prior_flag = False


def shift(prior:MADGPPrior,qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
    # shift surrogate PES using previous point of QM Energy. Prior = PES(N) - E_prior(N-1) + E_qm(N-1)
    prior_list=None
    update_prior_strategy=None
    e_grad_list=None
    shift=None
    excited_index=None
    shift_prior(prior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1, shift, excited_index)
    #:shift_prior(prior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1)


def min_shift(prior:MADGPPrior,qm_energy_grad_ls=None, qm_xyz_ls=None, qm_atoms_ls=None):
    # shift surrogate PES using previous point of QM Energy. Prior = PES(N) - E_prior(N-1) + E_qm(N-1)
    prior_list=None
    update_prior_strategy=None
    e_grad_list=None
    shift=None
    excited_index=None
    shift_prior(prior, prior_list, update_prior_strategy, e_grad_list, qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1, shift, excited_index, True)

    #shift_prior(prior,qm_energy_grad_ls, qm_xyz_ls, qm_atoms_ls, -1, True, )
