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


from ase.atoms import Atoms
import jax
import jax.numpy as jnp
from jax import Array
from typing import *

from madgp.gplib.numlib import JaxNumLib
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.prior.base_prior import MADGPPrior
from madgp.gplib.prior.external import ExternalPrior


class JaxMADGPPrior(MADGPPrior[Array]):
    def __init__(self, prior_func):
        MADGPPrior.__init__(self, JaxNumLib, prior_func)

    def _create_potential(self, prior_func: Callable[[Atoms, Array], Array], shift: float = 0.0) -> None:
        """Convert a user-supplied prior function into a GP prior function.

        Args:
            prior_func (Callable[[Atoms, Array], Array]): user-supplied prior function.
            shift (float) shift prior to new level. f'(x)=f(x)+shift
        """
        self.shift_value = shift
        from madgp.gplib.gp_pes import GPPES

        if isinstance(prior_func, GPPES):
            def _prior_func(atoms_x: MADGPAtoms, x: Array) -> float:
                x = atoms_x.removed_frozen_positions(x) #TSL, to help NEB
                return prior_func.predict_val(atoms_x, x) + shift

            self.prior_func = _prior_func

            def potential(atoms_x: MADGPAtoms, x: Array) -> Array:
                x = atoms_x.removed_frozen_positions(x) #TSL, to help NEB
                e, grad_e = prior_func.predict(atoms_x, x)
                return jnp.concatenate([jnp.array([e]) + shift, grad_e])

            self._potential = potential  # type: Callable[[MADGPAtoms, Array], Array]
        elif issubclass(type(prior_func), ExternalPrior):
            prior_func: ExternalPrior
            self._potential = lambda x_atoms, x: prior_func.get_energy_gradient(x_atoms, x, shift)
            self.prior_func = lambda x_atoms, x: prior_func.get_energy(x_atoms, x, shift)
        else:
            self.prior_func = lambda x_atoms, x, func=prior_func: func(x_atoms.atoms, x)
            def potential(atoms_x: MADGPAtoms, x: Array) -> Array:
                y = prior_func(atoms_x, x) + shift
                grad_x = jax.jacrev(prior_func, argnums=1)(atoms_x, x)
                if grad_x.ndim == 1:
                    return jnp.concatenate([jnp.array([y]), grad_x])
                elif grad_x.ndim == 2:
                    # Both a and b are 2D
                    return jnp.hstack([jnp.array(y).reshape(-1, 1), grad_x])
                else:
                    raise ValueError("Prior function should return a scalar or a 1D array.")

            self._potential = jax.jit(potential, static_argnums=(0,))  # type: Callable[[MADGPAtoms, Array], Array]

    def potential_val(self, atoms_x: MADGPAtoms, x: Array) -> float:
        """Evaluate the potential function at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            float: energy
        """
        return self.potential(atoms_x, x)[0]

    def potential_grad(self, atoms_x: MADGPAtoms, x: Array) -> Array:
        return self.potential(atoms_x, x)[1:]

    def potential(self, atoms_x: MADGPAtoms, x: Array) -> Array:
        """Evaluate the potential function and its gradient at geometry x.

        Args:
            atoms_x (MADGPAtoms): Geometry metadata.
            x (T): Current geometry.

        Returns:
            T: [energy, d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        return self._potential(atoms_x, x)

    def set_prior(self, prior_func: Callable[[Atoms, Array], Array], shift: float = 0.0) -> None:
        """Set the prior function.

        Args:
            prior_func (Callable[[Atoms, Array], Array]):
            shift (float) shift prior to new level. f'(x)=f(x)+shift
        """
        self._create_potential(prior_func, shift=shift)

    def __setstate__(self, state):
        """Restore the unpicklable entries."""
        self.__dict__.update(state)
        if hasattr(self, 'prior_func_'):
            self.prior_func = lambda atoms_x, x: self.prior_func_(atoms_x.atoms, x)
            self._create_potential(self.prior_func_, shift=self.shift_value)
        else:  # backward compatibility
            pass

    def __getstate__(self):
        """Remove the unpicklable entries."""
        dct = self.__dict__.copy()
        dct.pop('prior_func')
        dct.pop('_potential')
        return dct


# =============================================================================
# Value Prior
# =============================================================================

class JaxValuePrior(JaxMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Array], Array]) -> None:
        JaxMADGPPrior.__init__(self, prior_func)
        self._create_potential(prior_func)


# =============================================================================
# Grad Prior
# =============================================================================

class JaxGradPrior(JaxMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Array], Array]):
        JaxMADGPPrior.__init__(self, prior_func)
        self._create_potential(prior_func)


# =============================================================================
# Value + Grad Prior
# =============================================================================

class JaxValueGradPrior(JaxMADGPPrior):
    def __init__(self, prior_func: Callable[[Atoms, Array], Array]) -> None:
        JaxMADGPPrior.__init__(self, prior_func)
        self._create_potential(prior_func)


# =============================================================================
# JAX Prior internal coord.
# =============================================================================

class JaxInternalPrior(JaxValueGradPrior):

    def potential_vec_xyz(self, atoms_X: List[MADGPAtoms], X: Array) -> Array:
        return jnp.hstack([self.potential_xyz(a, x) for a, x in zip(atoms_X, cast(Iterable[Array], X))])

    def potential(self, atoms_x: MADGPAtoms, x: Array) -> Array:
        """Evaluate the prior function and its gradient with coordinates x.

        Args:
            atoms_x (MADGPAtoms): Jax wrapper around atoms.
            x (Array): current geometry.

        Returns:
            Array: [energy, d prior_func/d_x1, ..., d prior_func/d_x1]
        """
        xyz_1 = x.reshape(-1)
        xyz_e_f = self._potential(atoms_x, xyz_1)
        e = xyz_e_f[:1]
        f_internal = atoms_x.internal_adapter.f_xyz_to_q(xyz_e_f[1:], xyz_1.reshape(-1, 3))
        return jnp.concatenate([e, f_internal])

    def potential_xyz(self, atoms_x: MADGPAtoms, x: Array) -> Array:
        """Evaluate the prior function and its gradient with coordinates x.

        Args:
            atoms_x (MADGPAtoms): Jax wrapper around atoms.
            x (Array): current geometry.

        Returns:
            Array: [energy, d prior_func/d_x1, ..., d prior_func/d_x1]
        """

        return self._potential(atoms_x, x)
