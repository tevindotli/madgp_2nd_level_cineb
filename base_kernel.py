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


from abc import abstractmethod
from jax import Array
import torch
from typing import *

from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.numlib import JaxNumLib, TorchNumLib

T = TypeVar('T', Array, torch.Tensor)


class MADGPKernel(Generic[T]):
    def __init__(self, numlib, f_reorient) -> None:
        assert (numlib is JaxNumLib or numlib is TorchNumLib)
        self.numlib = numlib
        self.hyp_para = self.numlib.array([1., 1.])  # (weight,l) type: Tuple[Union[float,T],Union[float,T]]
        self.f_reorient = f_reorient
        self.old_k = None  # this has to be another copy, because noise will be added inplace
        self.old_l = None
        self.old_n = 0

    @abstractmethod
    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: T, X: List[T]) -> T:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms): shape=D
            atoms_X (List[MADGPAtoms]): shape=N
            x (T): shape=D
            X (List[T]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [T]: shape=N
        """
        raise NotImplementedError

    @abstractmethod
    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[T], incremental=False) -> T:
        """Compute kernel matrix K(X, X).

        Args:
            incremental:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[T]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [T]: shape=NxN
        """
        raise NotImplementedError

    @abstractmethod
    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[T], X2: List[T],
                       hyps=None, ) -> T:
        """Compute kernel matrix K(X1, X2).

        Args:
            var: sigma^2 hyperparameters if none use self.var
            hyps: hyperparameters if none use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[T]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[T]): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            T: shape=N1xN2
        """
        raise NotImplementedError

    @abstractmethod
    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: T, x2: T) -> T:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (T):
            x2 (T):

        Returns:
            T: dk(x1, x2)/dx1
        """
        raise NotImplementedError

    @abstractmethod
    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: T, x2: T) -> T:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (T):
            x2 (T):

        Returns:
            T: dk(x1, x2)/dx2
        """
        raise NotImplementedError

    def kernel_theta_derivative(self, atoms_x: List[MADGPAtoms], X: List[T],
                                theta) -> T:
        """Derivative of kernel w.r.t. hyps."""

        raise NotImplementedError

    def kernel_matrix2_isotropic(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[T],
                                 X2: List[T], hyps=None, incremental: Union[bool, T] = False,
                                 padding_size: Optional[int] = None) -> Array:
        """Compute kernel matrix K(X1, X2).

        Args:
            incremental: if True, use the old kernel matrix and add the new rows and columns. only use for training NxN
            hyps: specific length scale to use or None to use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[T]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[T]): N2 items of potentially varying dimensions (given in atoms_X2)
            padding_size: the size of the padding, if None, find it
        Returns:
            Array: shape=N1xN2
        """
        raise NotImplementedError

    def kernel_value_isotropic(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[T],
                               X2: List[T], hyps=None) -> Array:
        """Compute kernel value matrix K(X1, X2).

        Args:
            incremental: if True, use the old kernel matrix and add the new rows and columns. only use for training NxN
            hyps: specific length scale to use or None to use self.hyp_para
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[T]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[T]): N2 items of potentially varying dimensions (given in atoms_X2)
            padding_size: the size of the padding, if None, find it
        Returns:
            Array: shape=N1xN2
        """
        raise NotImplementedError
