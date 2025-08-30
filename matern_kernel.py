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


import jax
import jax.numpy as jnp
from jax import Array
import torch


# =============================================================================
# Jax
# =============================================================================

def jax_safe_norm(r: Array) -> Array:
    norm2 = jnp.dot(r, r)
    return jax.lax.cond(norm2 == 0.0, lambda x: jnp.sqrt(x + 1e-8), lambda x: jnp.sqrt(x), norm2)


def jax_matern_kernel(x: Array, y: Array, weight=1.0, length_scale=1.0) -> float:
    scaled_diff = (x - y) / length_scale
    radius2 = jnp.dot(scaled_diff, scaled_diff)
    radius = jnp.sqrt(radius2 + 1e-8)  # NOTE(yw): need to add 1e-8 for when radius2 = 0
    # radius = jax.lax.cond(radius2 == 0.0, lambda r: jnp.sqrt(r + 1e-8), lambda r: jnp.sqrt(r), radius2)
    root_five = 2.23606798
    # NOTE(deh): if radius2 instead of radius * radius, AD bugs out ...
    c = jnp.dot(weight, weight) * (1.0 + root_five * radius + 5.0 / 3.0 * radius * radius)
    e = jnp.exp(-root_five * radius)
    return c * e


def jax_matern_kernel_grad_arg1(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    return -jax_matern_kernel_grad_arg2(x, y, weight=weight, length_scale=length_scale)


def jax_matern_kernel_grad_arg2(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    diff = x - y
    radius2 = jnp.dot(diff, diff)
    radius = jnp.sqrt(radius2 + 1e-8)
    root_five = 2.23606798
    prefactor = 5./(3. * length_scale ** 3) * (x - y) * (length_scale + root_five * radius)
    c = weight ** 2
    e = jnp.exp(-root_five * radius / length_scale)
    return c * prefactor * e


def jax_matern_kernel_hessian(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    diff = x - y
    radius2 = jnp.dot(diff, diff)
    radius = jnp.sqrt(radius2 + 1e-8)
    root_five = 2.23606798
    P = 5. * jnp.outer(diff, diff)
    prefactor = 5. / (3. * length_scale ** 4) * (jnp.identity(P.shape[0]) * (length_scale + root_five * radius) * length_scale - P)
    c = weight ** 2
    e = jnp.exp(-root_five * radius / length_scale)
    return c * prefactor * e


# (p+i)!/(i! * (p-i)!)
MATERN_P_COEFFS = jnp.array([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 6.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 12.0, 60.0, 120.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 20.0, 180.0, 840.0, 1680.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 30.0, 420.0, 3360.0, 15120.0, 30240.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 42.0, 840.0, 10080.0, 75600.0, 332640.0, 665280.0, 0.0, 0.0, 0.0],
    [1.0, 56.0, 1512.0, 25200.0, 277200.0, 1995840.0, 8648640.0, 17297280.0, 0.0, 0.0],
    [1.0, 72.0, 2520.0, 55440.0, 831600.0, 8648640.0, 60540480.0, 259459200.0, 518918400.0, 0.0],
    [1.0, 90.0, 3960.0, 110880.0, 2162160.0, 30270240.0, 302702400.0, 2075673600.0, 8821612800.0, 17643225600.0]
])


def jax_matern_p_kernel(x: Array, y: Array, p=2, weight=1.0, length_scale=1.0) -> float:
    # 18 operations
    # p!/2p!
    c = jnp.array([1.00000000e+00, 5.00000000e-01, 8.33333333e-02, 8.33333333e-03, 5.95238095e-04, 3.30687831e-05,
                   1.50312650e-06, 5.78125578e-08, 1.92708526e-09, 5.66789782e-11], dtype=jnp.float64)
    # (p+i)!/(i! * (p-i)!)
    cs = MATERN_P_COEFFS[p]

    radius = jax_safe_norm(x - y)
    factor = jnp.sqrt(2.*p + 1.)*radius / length_scale
    return (weight ** 2 * jnp.exp(-factor) * c[p] * jnp.sum(cs * jnp.power(2.*factor, p - jnp.arange(10)))).sum()


def jax_matern_3_kernel(x: Array, y: Array, weight=1.0, length_scale=1.0) -> float:
    # 25
    diff = x - y
    r = jax_safe_norm(diff)
    root_seven = jnp.sqrt(7.)
    l2 = length_scale ** 2
    l3 = l2 * length_scale
    c = (1. + root_seven * r / length_scale + 14. * r ** 2 / (5. * l2) + 7. * root_seven * r ** 3 / (15. * l3))
    e = jnp.exp(-root_seven * r / length_scale)
    return weight ** 2 * c * e


def jax_matern_3_kernel_grad_arg1(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    # 23 operations
    diff = x - y
    r = jax_safe_norm(diff)
    root_seven = jnp.sqrt(7.)
    l2 = length_scale ** 2
    l4 = l2 * l2
    c = -7. * diff * (3 * l2 + 3 * root_seven * length_scale * r + 7. * r ** 2)
    e = jnp.exp(-root_seven * r / length_scale) / (15. * l4)
    return weight**2 * c * e


def jax_matern_3_kernel_grad_arg2(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    return -jax_matern_3_kernel_grad_arg1(x, y, weight=weight, length_scale=length_scale)


def jax_matern_3_hessian(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    # 32 operations
    diff = x - y
    r = jax_safe_norm(diff)
    root_seven = jnp.sqrt(7.)
    P = jnp.outer(diff, diff) * (-35. * length_scale - 7. * root_seven * r)
    b = 3 * length_scale ** 3 + 3 * root_seven * length_scale ** 2 * r + 7 * length_scale * r ** 2
    c = 7. * (P + jnp.identity(P.shape[0]) * b)
    e = jnp.exp(-root_seven * r / length_scale) / (15. * length_scale ** 5)
    return weight**2 * c * e


# =============================================================================
# Torch
# =============================================================================

def torch_safe_norm(r: torch.Tensor) -> torch.Tensor:
    norm2 = torch.dot(r, r)
    if norm2 == torch.zeros(1):
        return torch.sqrt(norm2 + 1e-8)
    else:
        return torch.sqrt(norm2)


def torch_matern_kernel(x: torch.Tensor, y: torch.Tensor, weight=1.0, length_scale=1.0) -> float:
    norm = torch_safe_norm(x - y)
    scaled_radius = norm / length_scale
    root_five = 2.23606798  # torch.sqrt(torch.tensor(5.0))
    c = weight*weight*(1.0 + root_five*scaled_radius + 5.0/3.0*scaled_radius*scaled_radius)
    e = torch.exp(-root_five*scaled_radius)

    return (c * e * torch.ones(1, dtype=x.dtype)).squeeze()
