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


import jax.numpy as jnp
from jax import Array
import torch


# =============================================================================
# Jax kernel
# =============================================================================

def jax_squared_exp_kernel(x: Array, y: Array, weight=1.0, length_scale=1.0) -> float:
    scaled_diff = (x - y) / length_scale
    radius2 = jnp.dot(scaled_diff, scaled_diff)
    c = (weight * weight).prod()
    e = jnp.exp(-0.5 * radius2)
    return c * e


def jax_squared_exp_kernel_grad_arg1(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    return -jax_squared_exp_kernel_grad_arg2(x, y, weight=weight, length_scale=length_scale)


def jax_squared_exp_kernel_grad_arg2(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    prefactor = (x - y) / length_scale ** 2
    return prefactor * jax_squared_exp_kernel(x, y, weight=weight, length_scale=length_scale)


def jax_squared_exp_kernel_hessian(x: Array, y: Array, weight=1.0, length_scale=1.0) -> Array:
    P = jnp.outer(x - y, x - y) / length_scale ** 2
    prefactor = (jnp.identity(P.shape[0]) - P) / length_scale ** 2
    return prefactor * jax_squared_exp_kernel(x, y, weight=weight, length_scale=length_scale)


# =============================================================================
# Torch kernel
# =============================================================================

def torch_squared_exp_kernel(x: torch.Tensor, y: torch.Tensor, weight=1.0, length_scale=1.0) -> float:
    # NOTE(deh): The reason we write it this way is because the second derivative when x=y does not seem to work ...
    scaled_diff = (x - y) / length_scale
    radius2 = torch.dot(scaled_diff, scaled_diff)
    c = weight * weight
    e = torch.exp(-0.5 * radius2)
    return c * e
