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
import jax.scipy
import jax.numpy as jnp
from jax import Array
import numpy as np
import scipy as sp
import torch
from jax.experimental import sparse
from torch.types import Device
from typing import *
jax.config.update("jax_enable_x64", True)
# =============================================================================
# Numeric Library Interface
# =============================================================================

T = TypeVar('T', Array, torch.Tensor)


class NumLib(Generic[T]):
    @classmethod
    def pi(cls) -> T:
        raise NotImplementedError

    @classmethod
    def repeat(cls, arr: T, repeats: Union[int, Tuple[int, ...]]) -> T:
        raise NotImplementedError
    @classmethod
    def array(cls, arr) -> T:
        raise NotImplementedError

    @classmethod
    def zeros(cls, shape) -> T:
        raise NotImplementedError

    @classmethod
    def numpy(cls, arr: T) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def transpose(cls, arr: T) -> T:
        raise NotImplementedError

    @classmethod
    def stack(cls, arr: Union[Tuple[T, ...], List[T]], dim=0) -> T:
        raise NotImplementedError

    @classmethod
    def hstack(cls, arr: Union[Tuple[T, ...], List[T]]) -> T:
        raise NotImplementedError

    @classmethod
    def vstack(cls, arr: Union[Tuple[T, ...], List[T]]) -> T:
        raise NotImplementedError

    @classmethod
    def concatenate(cls, arr: Union[Tuple[T, ...], List[T]]) -> T:
        raise NotImplementedError

    @classmethod
    def diag(cls, arr: T) -> T:
        raise NotImplementedError

    @classmethod
    def kron(cls, arr1: T, arr2: T) -> T:
        raise NotImplementedError

    @classmethod
    def kron_sparse(cls, arr1: T, arr2: T) -> T:
        raise NotImplementedError

    @classmethod
    def eye(cls, shape) -> T:
        raise NotImplementedError

    @classmethod
    def max(cls, arr: T) -> T:
        raise NotImplementedError

    @classmethod
    def log(cls, arr: T) -> T:
        raise NotImplementedError

    @classmethod
    def sum(cls, arr: T) -> T:
        raise NotImplementedError

    @classmethod
    def einsum(cls, eqn: str, *arrs: T) -> T:
        raise NotImplementedError

    @classmethod
    def dot(cls, arr1: T, arr2: T) -> T:
        raise NotImplementedError

    @classmethod
    def cholesky(cls, A: T) -> T:
        raise NotImplementedError

    @classmethod
    def inv(cls, A: T) -> T:
        raise NotImplementedError

    @classmethod
    def to_hashable(cls, arr: T) -> Hashable:
        raise NotImplementedError

    @classmethod
    def cg_solve(cls, A: T, b: T) -> T:
        raise NotImplementedError
    @classmethod
    def cholesky_solve(cls, A: T, b: T) -> Tuple[T, T]:
        raise NotImplementedError

    @classmethod
    def cholesky_solve_only(cls, L: T, b: T) -> T:
        raise NotImplementedError

    @classmethod
    def diag_indices(cls, A: T) -> Tuple[T, T]:
        raise NotImplementedError

    @classmethod
    def element_addition(cls, arr1: T, idx: Tuple[T, T], value) -> None:
        raise NotImplementedError

    @classmethod
    def _incremental_cholesky(cls, A: np.ndarray, L: np.ndarray, col: List[np.ndarray],
                              col_idx: List[int]) -> np.ndarray:
        i = len(col) - 1
        Lis = [sp.linalg.solve_triangular(L[0:col_idx[1], 0:col_idx[1]], col[0], lower=True, check_finite=False)]
        for j in range(1, i):
            L_jj = L[col_idx[j]:col_idx[j + 1], col_idx[j]:col_idx[j + 1]]
            A_ji = col[j]
            for k in range(0, j):
                A_ji -= L[col_idx[j]:col_idx[j + 1], col_idx[k]:col_idx[k + 1]] @ Lis[k]
            Lis += [sp.linalg.solve_triangular(L_jj, A_ji, lower=True, check_finite=False)]
        new_L_col = np.concatenate(Lis)
        last = sp.linalg.cholesky(col[-1] - new_L_col.T @ new_L_col + 1e-8 * np.eye(col[-1].shape[0]), lower=True)
        new_L_row = np.concatenate([new_L_col.T, last], axis=1)
        return np.concatenate([np.concatenate([L, np.zeros(new_L_col.shape)], axis=1), new_L_row])

    @classmethod
    def incremental_cholesky_solve(cls, A: np.ndarray, last_L: np.ndarray, last_col_idx: List[int], b: np.ndarray) -> \
            Tuple[np.ndarray, List[int], T]:
        col_idx = last_col_idx + [A.shape[0]]
        col = [np.array(A[col_idx[j]:col_idx[j + 1], last_L.shape[0]:]) for j in range(len(col_idx) - 1)]
        new_L = cls._incremental_cholesky(np.array(A), last_L, col, col_idx)
        x = sp.linalg.cho_solve((new_L, True), b, overwrite_b=False, check_finite=False)
        return new_L, col_idx, cls.array(x)

    @classmethod
    def scipy_gd(cls, acquisition: Callable[[T], T], x: T, step_size: float = 1e-4) -> T:
        raise NotImplementedError

    @classmethod
    def array_equal(cls, arr1: T, arr2: T) -> bool:
        raise NotImplementedError

# =============================================================================
# Jax Implementation
# =============================================================================

class JaxNumLib(NumLib[Array]):
    @classmethod
    def pi(cls) -> T:
        return jnp.pi

    @classmethod
    def repeat(cls, arr: Array, repeats: Union[int, Tuple[int, ...]]) -> Array:
        return jnp.repeat(arr, repeats)
    @classmethod
    def array(cls, arr) -> Array:
        return jnp.array(arr)

    @classmethod
    def zeros(cls, shape) -> T:
        return jnp.zeros(shape)

    @classmethod
    def numpy(cls, arr: Array) -> np.ndarray:
        return np.array(arr)

    @classmethod
    def transpose(cls, arr: Array) -> Array:
        return arr.transpose()

    @classmethod
    def stack(cls, arr: Union[Tuple[Array, ...], List[Array]], dim=0) -> Array:
        return jnp.stack(arr, axis=dim)

    @classmethod
    def hstack(cls, arr: Union[Tuple[Array, ...], List[Array]]) -> Array:
        return jnp.hstack(arr)

    @classmethod
    def vstack(cls, arr: Union[Tuple[Array, ...], List[Array]]) -> Array:
        return jnp.vstack(arr)

    @classmethod
    def concatenate(cls, arr: Union[Tuple[Array, ...], List[Array]]) -> Array:
        return jnp.concatenate(arr)

    @classmethod
    def diag(cls, arr: Array) -> Array:
        return jnp.diag(arr)

    @classmethod
    def kron(cls, arr1: Array, arr2: Array) -> Array:
        return jnp.kron(arr1, arr2)

    @classmethod
    def kron_sparse(cls, arr1: Array, arr2: Array) -> Array:
        return sparse.sparsify(cls.kron)(arr1, arr2)


    @classmethod
    def eye(cls, shape) -> Array:
        return jnp.eye(shape)

    @classmethod
    def max(cls, arr: Array) -> Array:
        return jnp.max(arr)

    @classmethod
    def log(cls, arr: Array) -> Array:
        return jnp.log(arr)

    @classmethod
    def sum(cls, arr: Array) -> Array:
        return jnp.sum(arr)

    @classmethod
    def einsum(cls, eqn: str, *arrs: Array) -> Array:
        return jnp.einsum(eqn, *arrs)

    @classmethod
    def dot(cls, arr1: Array, arr2: Array) -> Array:
        return jnp.dot(arr1, arr2)

    @classmethod
    def cholesky(cls, A: Array) -> Array:
        return jnp.linalg.cholesky(A)

    @classmethod
    def inv(cls, A: Array) -> Array:
        return jnp.linalg.inv(A)

    @classmethod
    def to_hashable(cls, A: T) -> Hashable:
        return A.tobytes()
    @classmethod
    def cg_solve(cls, A: Array, b: Array) -> Array:
        return jax.scipy.sparse.linalg.cg(A, b, tol=1e-8, maxiter=100)[0]
    @classmethod
    def cholesky_solve(cls, A: Array, b: Array) -> Tuple[Array, Array]:
        L, lower = jax.scipy.linalg.cho_factor(A, lower=True, check_finite=True)
        x = jax.scipy.linalg.cho_solve((L, lower), b, overwrite_b=False, check_finite=True)
        return L, x

    @classmethod
    def cholesky_solve_only(cls, L: Array, b: Array) -> Array:
        return jax.scipy.linalg.cho_solve((L, True), b, overwrite_b=False, check_finite=False)

    @classmethod
    def scipy_gd(cls, acquisition: Callable[[Array], Array], x: Array,
                 step_size: float = 1e-4) -> Array:
        x_curr = x
        x_last = x
        count = 100
        while count < 100:
            count += 1
            e = acquisition(x_curr)
            y = e[0]
            grad_y = e[1:]
            x_last = x_curr
            x_curr = x_curr - step_size * grad_y
            if cls.max(x_last - x_curr) < 1e-4:
                break
        return x_curr

    @classmethod
    def diag_indices(cls, A: Array) -> Tuple[Array, Array]:
        return jnp.diag_indices(A.shape[0])

    @classmethod
    def element_addition(cls, arr1: Array, idx: Tuple[Array, Array], value) -> Array:
        arr1 = arr1.at[idx].add(value)
        return arr1

    @classmethod
    def array_equal(cls, arr1: Array, arr2: Array) -> bool:
        return jnp.array_equal(arr1, arr2)
# =============================================================================
# Torch Implementation
# =============================================================================

class TorchNumLib(NumLib[torch.Tensor]):
    @classmethod
    def array(cls, arr) -> torch.Tensor:
        return torch.tensor(arr)

    @classmethod
    def numpy(cls, arr: torch.Tensor) -> np.ndarray:
        return arr.detach().clone().numpy()

    @classmethod
    def transpose(cls, arr: torch.Tensor) -> torch.Tensor:
        return arr.T()

    @classmethod
    def stack(cls, arr: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim=0) -> torch.Tensor:
        return torch.stack(arr, dim=dim)

    @classmethod
    def hstack(cls, arr: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]]) -> torch.Tensor:
        return torch.hstack(arr)

    @classmethod
    def vstack(cls, arr: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]]) -> torch.Tensor:
        return torch.vstack(arr)

    @classmethod
    def concatenate(cls, arr: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]]) -> torch.Tensor:
        return torch.cat(arr)

    @classmethod
    def diag(cls, arr: torch.Tensor) -> torch.Tensor:
        return torch.diag(arr)

    @classmethod
    def eye(cls, shape) -> torch.Tensor:
        return torch.eye(shape, dtype=torch.float64)

    @classmethod
    def max(cls, arr: torch.Tensor) -> torch.Tensor:
        return torch.max(arr)

    @classmethod
    def sum(cls, arr: torch.Tensor) -> torch.Tensor:
        return torch.sum(arr)

    @classmethod
    def einsum(cls, eqn: str, *arrs: torch.Tensor) -> torch.Tensor:
        return torch.einsum(eqn, *arrs)

    @classmethod
    def dot(cls, arr1: torch.Tensor, arr2: torch.Tensor) -> torch.Tensor:
        return torch.dot(arr1, arr2)

    @classmethod
    def cholesky_solve(cls, A: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L = torch.linalg.cholesky(A)
        x = torch.cholesky_solve(b, L)
        return L, x

    @classmethod
    def cholesky(cls, A: torch.Tensor) -> torch.Tensor:
        return torch.linalg.cholesky(A)

    @classmethod
    def cholesky_solve_only(cls, L: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if b.ndim == 1:
            b = b.unsqueeze(1)
        return torch.cholesky_solve(b, L)

    @classmethod
    def diag_indices(cls, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.arange(A.size(0))
        return idx, idx

    @classmethod
    def element_addition(cls, arr1: torch.Tensor, idx: Tuple[torch.Tensor, torch.Tensor], value) -> torch.Tensor:
        arr1[idx] += value
        return arr1
    @classmethod
    def scipy_gd(cls, acquisition: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                 step_size: float = 1e-4) -> torch.Tensor:
        x_curr = x
        x_last = x
        count = 100
        while count < 100:
            count += 1
            e = acquisition(x_curr)
            y = e[0]
            grad_y = e[1:]
            x_last = x_curr
            x_curr = x_curr - step_size * grad_y
            if cls.max(x_last - x_curr) < 1e-4:
                break
        return x_curr

    @classmethod
    def to_hashable(cls, A: torch.Tensor) -> Hashable:
        return tuple(A.tolist())

    @classmethod
    def log(cls, arr: torch.Tensor) -> torch.Tensor:
        return torch.log(arr)

    @classmethod
    def pi(cls) -> torch.Tensor:
        return torch.Tensor([torch.pi])

    @classmethod
    def array_equal(cls, arr1: torch.Tensor, arr2: torch.Tensor) -> bool:
        return torch.equal(arr1, arr2)