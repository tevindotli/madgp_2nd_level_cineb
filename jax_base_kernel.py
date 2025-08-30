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


from functools import partial

import jax
from jax import jit, jacfwd, jacrev
import jax.numpy as jnp
from jax import Array
from jax import Array
import numpy as np
from typing import *

from typing import Tuple

from madgp.gplib.kernel.util import all_eq_array
from madgp.gplib.numlib import JaxNumLib
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.kernel.base_kernel import MADGPKernel
from madgp.gplib.utils import reorient


def jax_dot_prod_kernel(atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                        x2: Array, hyps: Tuple) -> Array:
    return jnp.dot(x1, x2)


# =============================================================================
# Value-only Kernels
# =============================================================================

@partial(jit, static_argnums=(1, 2, 5,))
def value_kern_blk(hyps: Tuple, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array, x2: Array,
                   k: Callable[[MADGPAtoms, MADGPAtoms, Array, Array, Tuple], Array]) -> Array:
    return k(atoms_x1, atoms_x2, x1, x2, hyps)


@partial(jit, static_argnums=(1, 2, 5,))
def _kernel_grad_arg1(hyps: Tuple, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array, x2: Array,
                      k: Callable[
                          [float, MADGPAtoms, MADGPAtoms, Array, Array], Array]) -> Array:
    return jacrev(k, argnums=2)(atoms_x1, atoms_x2, x1, x2,hyps)


@partial(jit, static_argnums=(1, 2, 5,))
def _kernel_grad_arg2(hyps: Tuple, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array, x2: Array,
                      k: Callable[
                          [float, MADGPAtoms, MADGPAtoms, Array, Array], Array]) -> Array:
    return jacrev(k, argnums=3)(atoms_x1, atoms_x2, x1, x2, hyps)


class JaxValueKernel(MADGPKernel[Array]):
    def __init__(self, kernel_func: Callable[
        [float, MADGPAtoms, MADGPAtoms, Array, Array], Array] = jax_dot_prod_kernel) -> None:
        MADGPKernel.__init__(self, JaxNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2,
                                                                                hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Array,
                      X: List[Array]) -> Array:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Array): given by atoms_x
            X (List[Array]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            Array: shape=N
        """
        return self.kernel_matrix2([atoms_x], atoms_X, jnp.stack([x]), X)

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Array], incremental=False) -> Array:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Array]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            Array: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Array],
                       X2: List[Array], hyps=None, ) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (Array): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (Array): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Array: shape=N1xN2
        """
        a = atoms_X1[0]  # for now we do not support meta-atoms for vmap

        # revsion note, use vmap speed up more than 1000x faster here but not in EF kernel, idk why
        def f(x1, x2):
            return jnp.array(reorient(np.array(x1).reshape(-1, 3), np.array(x2).reshape(-1, 3))).reshape(-1)

        def f_vamp_re(x, y):
            return value_kern_blk(self.hyp_para, a, a, f(x, y), x, self.kernel_func)

        def f_vamp(x, y):
            return value_kern_blk(self.hyp_para, a, a, x, y, self.kernel_func)

        if self.f_reorient:
            map_ = jax.vmap(jax.vmap(f_vamp_re, in_axes=(None, 0)), in_axes=(0, None))
        else:
            map_ = jax.vmap(jax.vmap(f_vamp, in_axes=(None, 0)), in_axes=(0, None))
        data1 = jnp.stack([x for a, x in zip(atoms_X1, X1)])
        data2 = jnp.stack([x for a, x in zip(atoms_X2, X2)])
        r = map_(data1, data2)
        # r_trans = jnp.transpose(r, (0, 2, 1, 3))
        # r = r.reshape(len(X1),len(X2))
        return r

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx1
        """
        return _kernel_grad_arg1(self.hyp_para, atoms_x1, atoms_x2, x1, x2, self.kernel_func)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx2
        """
        return _kernel_grad_arg2(self.hyp_para, atoms_x1, atoms_x2, x1, x2, self.kernel_func)


# =============================================================================
# Grad-only Kernels
# =============================================================================

@partial(jit, static_argnums=(1, 2, 5,))
def grad_kern_blk(hyps: float, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array, x2: Array,
                  k: Callable[[float, MADGPAtoms, MADGPAtoms, Array,
                               Array], Array] = jax_dot_prod_kernel) -> Array:
    return jacfwd(jacrev(k, argnums=2), argnums=3)(atoms_x1, atoms_x2, x1, x2, hyps)


class JaxGradKernel(MADGPKernel[Array]):
    def __init__(self, kernel_func: Callable[
        [MADGPAtoms, MADGPAtoms, Array, Array, Tuple], Array] = jax_dot_prod_kernel) -> None:
        MADGPKernel.__init__(self, JaxNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2,
                                                                                hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Array,
                      X: List[Array]) -> Array:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Array): given by atoms_x
            X (Array): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Array]: shape=N
        """
        return self.kernel_matrix2([atoms_x], atoms_X, jnp.stack([x]), X)

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Array], incremental=False) -> Array:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Array]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Array]: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Array],
                       X2: List[Array], incremental=False) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Array]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Array]): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Array: shape=N1xN2
        """

        def f(x1, x2):
            return jnp.array(reorient(np.array(x1).reshape(-1, 3), np.array(x2).reshape(-1, 3))).reshape(-1)

        if self.f_reorient:
            return jnp.concatenate([jnp.concatenate(
                [grad_kern_blk(self.hyp_para, a1, a2, f(x1, x2), x2, self.kernel_func) for a2, x2 in
                 zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                zip(atoms_X1, cast(Iterable[Array], X1))])
        else:
            return jnp.concatenate([jnp.concatenate(
                [grad_kern_blk(self.hyp_para, a1, a2, x1, x2, self.kernel_func) for a2, x2 in
                 zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                zip(atoms_X1, cast(Iterable[Array], X1))])

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx1
        """
        return _kernel_grad_arg1(self.hyp_para, atoms_x1, atoms_x2, x1, x2, k=self.kernel_func)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx2
        """
        return _kernel_grad_arg2(self.hyp_para, atoms_x1, atoms_x2, x1, x2, k=self.kernel_func)


# =============================================================================
# Value+Grad Kernels
# =============================================================================


@partial(jit, static_argnums=(1, 2, 5))
def kern_blk_inline_hessian2(hyps: Tuple[Array], a1: MADGPAtoms, a2: MADGPAtoms, x1: Array, x2: Array,
                             k: Callable[[float, MADGPAtoms, MADGPAtoms, Array,
                                          Array], Array]) -> Array:
    kern = jnp.array([k(a1, a2, x1, x2, hyps)])
    jac2 = jacrev(k, argnums=3)(a1, a2, x1, x2, hyps)
    f_jac1 = jacrev(k, argnums=2)
    jac1 = f_jac1(a1, a2, x1, x2, hyps).reshape(-1, 1)
    hes = jacfwd(f_jac1, argnums=3)(a1, a2, x1, x2, hyps)

    # Put everything together
    top = jnp.concatenate([kern, jac2]).reshape(1, -1)
    bot = jnp.concatenate([jac1, hes], axis=1)
    K = jnp.concatenate([top, bot])
    return K

def kern_blk_inline_hessian2_isotropic(hyps: Tuple[Array], a1: MADGPAtoms, a2: MADGPAtoms, x1: Array, x2: Array,
                             k: Callable[[float, MADGPAtoms, MADGPAtoms, Array,
                                          Array], Array]) -> Array:
    if len(x1) == len(x2):
        return kern_blk_inline_hessian2(hyps, a1, a2, x1, x2, k)
    else:
        return jnp.zeros((len(x1)+1,len(x1)+1))

class JaxValueGradKernel(MADGPKernel[Array]):
    """Base Jax kernel for fitting values + gradients with GP.
    """

    def __init__(self, kernel_func: Callable[
        [MADGPAtoms, MADGPAtoms, Array, Array, Tuple], Array] = jax_dot_prod_kernel):
        MADGPKernel.__init__(self, JaxNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2,
                                                                                hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Array,
                      X: List[Array]) -> Array:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Array): given by atoms_x
            X (List[Array]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Array]: shape=N
        """
        return self.kernel_matrix2([atoms_x], atoms_X, jnp.stack([x]), X)

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Array], incremental=False) -> Array:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Array]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Array]: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X, hyps=self.hyp_para, incremental=incremental)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Array],
                       X2: List[Array], hyps=None, incremental: Union[bool, Array] = False) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            incremental: if True, use the old kernel matrix and add the new rows and columns. only use for training NxN
            hyps: specific length scale to use or None to use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Array]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Array]): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Array: shape=N1xN2
        """
        if hyps is None:
            hyps = self.hyp_para
        if type(incremental) is not bool:  # if incremental is an array, use it as the old k.
            self.old_k = incremental
            self.old_n = self.old_k.shape[0] // (atoms_X1[0].dof + 1)
            incremental = True

        def f(x1, x2):
            return jnp.array(reorient(np.array(x1).reshape(-1, 3), np.array(x2).reshape(-1, 3))).reshape(-1)

        if all_eq_array(self.old_l, hyps) and incremental and self.old_k is not None:
            if len(X1) == self.old_n:
                k = self.old_k
            else:
                if self.f_reorient:
                    k = jnp.concatenate([self.old_k] + [jnp.concatenate(
                        [kern_blk_inline_hessian2(hyps, a1, a2, f(x1, x2), x2, self.kernel_func) for a2, x2 in
                         zip(atoms_X2[self.old_n:], cast(Iterable[Array], X2[self.old_n:]))], axis=1) for a1, x1 in
                        zip(atoms_X1[:self.old_n], cast(Iterable[Array], X1[:self.old_n]))])
                    k = jnp.concatenate([k] + [jnp.concatenate(
                        [kern_blk_inline_hessian2(hyps, a1, a2, f(x1, x2), x2, self.kernel_func) for a2, x2 in
                         zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                        zip(atoms_X1[self.old_n:], cast(Iterable[Array], X1[self.old_n:]))])

                else:
                    k = jnp.concatenate([self.old_k] + [jnp.concatenate([jnp.concatenate(
                        [kern_blk_inline_hessian2(hyps, a1, a2, x1, x2, self.kernel_func) for a2, x2 in
                         zip(atoms_X2[self.old_n:], cast(Iterable[Array], X2[self.old_n:]))], axis=1) for a1, x1 in
                        zip(atoms_X1[:self.old_n], cast(Iterable[Array], X1[:self.old_n]))])]
                                        , axis=1)
                    k = jnp.concatenate([k] + [jnp.concatenate([jnp.concatenate(
                        [kern_blk_inline_hessian2(hyps, a1, a2, x1, x2, self.kernel_func) for a2, x2 in
                         zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                        zip(atoms_X1[self.old_n:], cast(Iterable[Array], X1[self.old_n:]))])]
                                        )
        else:
            if self.f_reorient:
                k = jnp.concatenate([jnp.concatenate(
                    [kern_blk_inline_hessian2(hyps, a1, a2, f(x1, x2), x2, self.kernel_func) for a2, x2 in
                     zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                    zip(atoms_X1, cast(Iterable[Array], X1))])
            else:
                k = jnp.concatenate([jnp.concatenate(
                    [kern_blk_inline_hessian2(hyps, a1, a2, x1, x2, self.kernel_func) for a2, x2 in
                     zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                    zip(atoms_X1, cast(Iterable[Array], X1))])
        if incremental is True:
            self.old_k = k.copy()
            self.old_n = len(X1)
            self.old_l = hyps
        # if k.shape[0] == k.shape[1] and jnp.concatenate([jnp.equal(x1, x2) for x1, x2 in zip(X1, X2)]).all():
        #     k = 0.5 * (k.transpose(-1, -2) + k)
        return k


    def kernel_matrix2_isotropic(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Array],
                          X2: List[Array], hyps=None, incremental: Union[bool, Array] = False,
                                 padding_size:Optional[int] = None) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            incremental: if True, use the old kernel matrix and add the new rows and columns. only use for training NxN
            hyps: specific length scale to use or None to use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Array]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Array]): N2 items of potentially varying dimensions (given in atoms_X2)
            padding_size: the size of the padding, if None, find it
        Returns:
            Array: shape=N1xN2
        """
        if padding_size is None:
            padding_size = max([len(x) for x in X1 + X2])+1  # 3N + 1
        # this way of padding may cause performance issue
        if hyps is None:
            hyps = self.hyp_para
        if type(incremental) is not bool:  # if incremental is an array, use it as the old k.
            self.old_k = incremental
            self.old_n = self.old_k.shape[0] // (atoms_X1[0].dof + 1)
            incremental = True
        if self.f_reorient:
            raise NotImplementedError

        if all_eq_array(self.old_l, hyps) and incremental and self.old_k is not None:
            if len(X1) == self.old_n: # if the new X1 is the same as the old one, just return the old k
                k = self.old_k
            else: # if the new X1 is different from the old one, calculate the new k block and concatenate it with the old k
                k = jnp.concatenate([self.old_k] + [jnp.concatenate([jnp.concatenate(
                    [jnp.pad(kern_blk_inline_hessian2_isotropic(hyps, a1, a2, x1, x2, self.kernel_func),
                             pad_width=((0,padding_size-len(x1) -1 ),(0,padding_size-len(x1) -1))) for a2, x2 in
                     zip(atoms_X2[self.old_n:], cast(Iterable[Array], X2[self.old_n:]))], axis=1) for a1, x1 in
                    zip(atoms_X1[:self.old_n], cast(Iterable[Array], X1[:self.old_n]))])]
                                    , axis=1)
                k = jnp.concatenate([k] + [jnp.concatenate([jnp.concatenate(
                    [jnp.pad(kern_blk_inline_hessian2_isotropic(hyps, a1, a2, x1, x2, self.kernel_func),
                             pad_width=((0, padding_size - len(x1) - 1), (0, padding_size - len(x1) - 1))) for a2, x2 in
                     zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                    zip(atoms_X1[self.old_n:], cast(Iterable[Array], X1[self.old_n:]))])]
                                    )
        else: # if the hyps is different from the old one, calculate the new k
            k = jnp.concatenate([jnp.concatenate(
                    [jnp.pad(kern_blk_inline_hessian2_isotropic(hyps, a1, a2, x1, x2, self.kernel_func),
                             pad_width=((0, padding_size - len(x1) - 1), (0, padding_size - len(x1) - 1))) for a2, x2 in
                     zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                    zip(atoms_X1, cast(Iterable[Array], X1))])
        if incremental is True:
            self.old_k = k.copy()
            self.old_n = len(X1)
            self.old_l = hyps
        # if k.shape[0] == k.shape[1] and jnp.concatenate([jnp.equal(x1, x2) for x1, x2 in zip(X1, X2)]).all():
        #     k = 0.5 * (k.transpose(-1, -2) + k)
        return k

    def kernel_value_isotropic(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Array],
                          X2: List[Array], hyps=None, incremental: Union[bool, Array] = False) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            incremental: if True, use the old kernel matrix and add the new rows and columns. only use for training NxN
            hyps: specific length scale to use or None to use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Array]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Array]): N2 items of potentially varying dimensions (given in atoms_X2)
            padding_size: the size of the padding, if None, find it
        Returns:
            Array: shape=N1xN2
        """
        if hyps is None:
            hyps = self.hyp_para
        if type(incremental) is not bool:  # if incremental is an array, use it as the old k.
            self.old_k = incremental
            self.old_n = self.old_k.shape[0] // (atoms_X1[0].dof + 1)
            incremental = True
        if self.f_reorient:
            raise NotImplementedError


        k = jnp.concatenate([jnp.concatenate(
                    [value_kern_blk(hyps, a1, a2, x1, x2, self.kernel_func).reshape(1,1) if len(x1) == len(x2) else jnp.zeros((1,1))  for a2, x2 in
                     zip(atoms_X2, cast(Iterable[Array], X2))], axis=1) for a1, x1 in
                    zip(atoms_X1, cast(Iterable[Array], X1))])

        # if k.shape[0] == k.shape[1] and jnp.concatenate([jnp.equal(x1, x2) for x1, x2 in zip(X1, X2)]).all():
        #     k = 0.5 * (k.transpose(-1, -2) + k)
        return k

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx1
        """
        return _kernel_grad_arg1(self.hyp_para, atoms_x1, atoms_x2, x1, x2, self.kernel_func)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Array,
                         x2: Array) -> Array:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Array):
            x2 (Array):

        Returns:
            Array: dk(x1, x2)/dx2
        """
        return _kernel_grad_arg2(self.hyp_para, atoms_x1, atoms_x2, x1, x2, self.kernel_func)

    def kernel_theta_derivative(self, atoms_x: List[MADGPAtoms], X: List[Array],
                                theta) -> Array:
        """
        Calc the dk/dtheta
        Args:
            ...
        Returns:

        """
        k_l = lambda theta_: self.kernel_matrix2(atoms_x, atoms_x, X, X, theta_)
        return jax.jacfwd(k_l)(theta)
