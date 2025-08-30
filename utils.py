import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, atomic_names, atomic_masses, covalent_radii , vdw_alvarez

def pairwise_distance(atoms:Atoms,x,a,b):
    """
    generate LJ potential parameters r and eps for each atom pair
    Args:
        atoms:
        x: np.ndarray
        a: List
        b: List

    Returns:
        r : np.ndarray[len(a)*[len(b)]]
        eps: np.ndarray[len(a)*[len(b)]]
    flattened pairwise distance between X_a,X_b in which X_a  = X[a] X_b = X[b]
    flattened pairwise epsilon between X_a,X_b
    """
    n_atomic = atoms.get_atomic_numbers()
    r_covalent = np.array(list(map(lambda x:covalent_radii[x],n_atomic)))
    r_covalent_a = r_covalent[a]
    r_covalent_b = r_covalent[b]
    r_ij = (r_covalent_a[:, None] + r_covalent_b).flatten()
    x = x.reshape(-1, 3)
    x1 = x[a]
    x2 = x[b]
    r_2 = ((x1[:, None, :] - x2) ** 2).sum(-1)
    r_2 = r_2.flatten()
    eps = np.ones(r_2.shape) * 0.5
    r = np.sqrt(r_2)
    # r[r > r_ij] = 3
    eps[r > 1.2 * r_ij] = 0.02
    return r, eps