from typing import List

import jax.numpy as jnp

from madgp.gplib.madgp_atoms import MADGPAtoms
from jax import jacfwd
import jax.numpy as jnp


def _x_to_rho(x, idxs:  List[List[int]]):
    x = x.reshape(-1, 3)
    return [x[jnp.array(idx)].flatten() for idx in idxs]


def _x_atoms_to_rho_atoms(x_atoms, idxs:  List[List[int]]):
    return [MADGPAtoms(x_atoms.atoms[idx]) for idx in idxs]


def X_to_Rho(X, X_atoms, idxs:  List[List[int]]):
    r = []
    r_atoms = []
    for x, x_atoms in zip(X, X_atoms):
        r += _x_to_rho(x, idxs)
        r_atoms += _x_atoms_to_rho_atoms(x_atoms, idxs)
    return r, r_atoms


def generate_sub_l(atoms, idxs: List[List[int]]):
    pad_size = max([len(idx) for idx in idxs]) * 3 + 1

    def adgen_l(idx_):
        test_array = jnp.zeros(len(atoms.positions) * 3 + 1)

        def test(x):
            x_ = x[1:].reshape(-1, 3)
            x_ = x_[jnp.array(idx_)]
            r = jnp.array([x[0], *x_.flatten()])
            rows_to_add = max(0, pad_size - r.shape[0])
            return jnp.pad(r, (0, rows_to_add), 'constant')

        return jacfwd(test)(test_array)

    sub_matrix = jnp.concatenate([adgen_l(idx) for idx in idxs]).T
    return sub_matrix