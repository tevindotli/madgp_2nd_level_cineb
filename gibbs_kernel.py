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
from typing import Optional, Callable

import jax.numpy as jnp
from jax import Array
import torch


# =============================================================================
# Jax kernel
# =============================================================================

def jax_gibbs_kernel(x: Array, y: Array,
                     weight=1.0,
                     length_func: Optional[Callable[[Array], Array]] = None) -> float:
    """
    Gibbs kernel function.
    ```math
k(x, x'; l) = weight**2 * exp(-0.5 * (x - x')**2 / (l(x)**2 * l(x')**2))
    ```
    :param x:
    :param y:
    :param weight:
    :param length_func:
    :return:
    """
    length_scale1 = length_func(x) if length_func is not None else 1.0
    length_scale2 = length_func(y) if length_func is not None else 1.0
    exp = (x - y) ** 2 / (length_scale1 ** 2 + length_scale2 ** 2)
    c = weight * weight ** 2
    e = jnp.exp(-0.5 * exp.sum())
    return c * e


def jax_gibbs_kernel_diag(x: Array, y: Array,
                          weight=1.0,
                          length_func: Optional[Callable[[Array], Array]] = None) -> float:
    """
    Gibbs kernel function.
    ```math
k(x, x'; l) = k(x, x'; l) = sigma^2 |Sigma_i|^{1/4} * |Sigma_j|^{1/4} ((Sigma_i + Sigma_j) /2 ) ^{-1/2} *
                            exp[ (x_i - x_j)^T (Sigma_i + Sigma_j)/2 ) ^{-1} (x_i - x_j)]
    ```
    in diagonal form, we only consider diag of Sigma_i,j
    :param x:
    :param y:
    :param weight:
    :param length_func:
    :return:
    """
    length_scale1 = length_func(x) if length_func is not None else 1.0
    length_scale2 = length_func(y) if length_func is not None else 1.0
    avg_l = (length_scale1 + length_scale2) / 2
    prefactor = weight ** 2 * jnp.linalg.norm(length_scale1) ** 0.25 * jnp.linalg.norm(
        length_scale2) ** 0.25 / jnp.linalg.norm(avg_l) ** 0.5
    exp = (x - y) ** 2 / avg_l
    return prefactor.sum() * jnp.exp(-exp.sum())


def dyn_length_func_factory(a=0.5, b=1., c=1.0, d=1.0, cutoff=1) -> Callable[[Array], Array]:
    def jax_gibbs_dyn_length(x: Array) -> Array:
        x_input = x[:cutoff]
        length = (-a * jnp.exp(-(x_input - c) ** 2 * b) + 1) * d
        print(length)
        return jnp.append(length, jnp.ones(x.shape[0] - cutoff))
    return jax_gibbs_dyn_length


def dyn_length_func_factory_(sigma, mu, min_, cutoff) -> Callable[[Array], Array]:
    """
    three parameters gaussian function
    - N(mu,sigma) + min + 1/(sigma* sqrt(2pi))
    :param sigma:
    :param mu:
    :param cutoff:
    :return:
    """

    def jax_dyn_length(x: Array) -> Array:
        # 1/sqrt(2pi) = .3989422804
        x_input = x[:cutoff]
        length = min_ + 1 / sigma * .3989 - .3989 * 1/sigma * jnp.exp(-0.5 * (x_input - mu) ** 2 / sigma ** 2)
        return jnp.append(length, jnp.ones(x.shape[0] - cutoff))

    return jax_dyn_length


def lj_length_func_factory(r_min, eps, scale, cutoff) -> Callable[[Array], Array]:
    """
    three parameters lengthscale function based on lj exp**6
    lj = A_n * r**-12 - B_n * r**-6
    d^2 lj/dr^2 = 156 * A_n * r**-14 - 42 * B_n * r **-8
    only consider **-6 avoid the singularity
    :param sigma:
    :param mu:
    :param cutoff:
    :return:
    """
    sigma = r_min * 2 ** -(1 / 6)
    # A_n = 4 * eps * sigma ** 12
    B_n = 4 * eps * sigma ** 6

    def jax_dyn_length(x: Array) -> Array:
        # 1/sqrt(2pi)
        x_input = x[:cutoff]
        dldx2 = - 42 * B_n * x_input ** -8 * scale
        length = (dldx2 * -1) ** (-0.25)
        return jnp.append(length, jnp.ones(x.shape[0] - cutoff))

    return jax_dyn_length


def lj_length_func_factory_(r_min, eps, scale, cutoff) -> Callable[[Array], Array]:
    """
    three parameters lengthscale function based on lj exp**6
    lj = A_n * r**-12 - B_n * r**-6
    d^2 lj/dr^2 = 156 * A_n * r**-14 - 42 * B_n * r **-8
    only consider **-6 avoid the singularity
    :param sigma:
    :param mu:
    :param cutoff:
    :return:
    """
    sigma = r_min * 2 ** -(1 / 6)
    # A_n = 4 * eps * sigma ** 12
    B_n = 4 * eps * sigma ** 6

    def jax_dyn_length(x: Array) -> Array:
        # 1/sqrt(2pi)
        x_input = x[:cutoff]
        dldx2 = - 30 * B_n * x_input ** 4 * scale
        length = 0.7 * ((dldx2 * -1) ** (-0.25))
        return jnp.append(length, jnp.ones(x.shape[0] - cutoff))

    return jax_dyn_length
