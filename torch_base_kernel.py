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
from typing import List
import torch
from torch import Tensor

from madgp.gplib.numlib import TorchNumLib
from madgp.gplib.madgp_atoms import MADGPAtoms
from madgp.gplib.utils import jacobian, hessian2
from madgp.gplib.kernel.base_kernel import MADGPKernel


def torch_dot_prod_kernel(atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor,hyps) -> Tensor:
    return torch.dot(x1, x2)


# =============================================================================
# Value-only Kernels
# =============================================================================

class TorchValueKernel(MADGPKernel):
    def __init__(self, kernel_func=torch_dot_prod_kernel):
        MADGPKernel.__init__(self, TorchNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2, hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Tensor, X: List[Tensor]) -> Tensor:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Tensor): given by atoms_x
            X (List[Tensor]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            Tensor: shape=N
        """
        return torch.stack([self.kernel_func(atoms_x, a2, x, x2,self.hyp_para, ) for a2, x2 in zip(atoms_X, X)])

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Tensor], incremental=False) -> Tensor:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Tensor]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            Tensor: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Tensor],
                       X2: List[Tensor]) -> Tensor:
        """Compute kernel matrix K(X1, X2).

        Args:
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (Tensor): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (Tensor): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Tensor: shape=N1xN2
        """
        if self.f_reorient:
            raise NotImplementedError('Reorientation not implemented for Torch')

        K = torch.stack(
            [torch.tensor([self.kernel_func(a1, a2, x1, x2,self.hyp_para) for a2, x2 in zip(atoms_X2, X2)]) for
             a1, x1 in zip(atoms_X1, X1)])
        return K

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx1
        """
        x1 = x1.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(atoms_x1, atoms_x2, x1, x2,self.hyp_para), x1)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx2
        """
        x2 = x2.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(atoms_x1, atoms_x2, x1, x2,self.hyp_para, ), x2)


# =============================================================================
# Grad-only Kernels
# =============================================================================

class TorchGradKernel(MADGPKernel):
    def __init__(self, kernel_func=torch_dot_prod_kernel):
        MADGPKernel.__init__(self, TorchNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2,hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Tensor, X: List[Tensor]) -> Tensor:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Tensor): given by atoms_x
            X (Tensor): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Tensor]: shape=N
        """
        return self.kernel_matrix2([atoms_x], atoms_X, torch.stack([x]), X)

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Tensor], incremental=False) -> Tensor:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Tensor]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Tensor]: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms], atoms_X2: List[MADGPAtoms], X1: List[Tensor],
                       X2: List[Tensor], hyps=None,) -> Tensor:
        """Compute kernel matrix K(X1, X2).

        Args:
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Tensor]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Tensor]): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Tensor: shape=N1xN2
        """
        if self.f_reorient:
            raise NotImplementedError('Reorientation not implemented for Torch')

        n1 = len(atoms_X1)
        n2 = len(atoms_X2)

        X1_g = [x1.detach().clone().requires_grad_() for x1 in X1]
        X2_g = [x2.detach().clone().requires_grad_() for x2 in X2]

        # Covariance matrix of Hessian
        def k_p2(m, n):
            x1 = X1_g[m]
            x2 = X2_g[n]
            return hessian2(self.kernel_func(atoms_X1[m], atoms_X2[n], x1, x2,self.hyp_para), x1, x2)

        K = torch.cat([torch.cat([k_p2(m, n) for n in range(n2)], dim=1) for m in range(n1)])

        # Symmetrize for stability
        if n1 == n2 and torch.cat([torch.eq(x1, x2) for x1, x2 in zip(X1, X2)]).all():
            K = 0.5 * (K.transpose(-1, -2) + K)

        return K

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx1
        """
        x1 = x1.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(atoms_x1, atoms_x2, x1, x2,self.hyp_para), x1)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx2
        """
        x2 = x2.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(atoms_x1, atoms_x2, x1, x2,self.hyp_para), x2)


# =============================================================================
# Value+Grad Kernels
# =============================================================================

class TorchValueGradKernel(MADGPKernel):
    def __init__(self, kernel_func=torch_dot_prod_kernel):
        MADGPKernel.__init__(self, TorchNumLib, False)
        self.kernel_func = lambda atoms_x1, atoms_x2, x1, x2, hyps: kernel_func(atoms_x1.atoms, atoms_x2.atoms, x1, x2,
                                                                                hyps)

    def kernel_vector(self, atoms_x: MADGPAtoms, atoms_X: List[MADGPAtoms], x: Tensor, X: List[Tensor]) -> Tensor:
        """Compute kernel vector K(x, X).

        Args:
            atoms_x (MADGPAtoms):
            atoms_X (List[MADGPAtoms]): shape=N
            x (Tensor): given by atoms_x
            X (List[Tensor]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Tensor]: shape=N
        """
        return self.kernel_matrix2([atoms_x], atoms_X, torch.stack([x]), X)

    def kernel_matrix(self, atoms_X: List[MADGPAtoms], X: List[Tensor], incremental=False) -> Tensor:
        """Compute kernel matrix K(X, X).

        Args:
            atoms_X (List[MADGPAtoms]): shape=N
            X (List[Tensor]): N items of potentially varying dimensions (given in atoms_X)

        Returns:
            [Tensor]: shape=NxN
        """
        return self.kernel_matrix2(atoms_X, atoms_X, X, X)

    def kernel_matrix2(self, atoms_X1: List[MADGPAtoms],
                       atoms_X2: List[MADGPAtoms],
                       X1: List[Tensor],
                       X2: List[Tensor],
                       hyps=None) -> Tensor:
        """Compute kernel matrix K(X1, X2).

        Args:
            hyps:
            atoms_X1 (List[MADGPAtoms]): shape=N1
            atoms_X2 (List[MADGPAtoms]): shape=N2
            X1 (List[Tensor]): N1 items of potentially varying dimensions (given in atoms_X1)
            X2 (List[Tensor]): N2 items of potentially varying dimensions (given in atoms_X2)

        Returns:
            Tensor: shape=N1xN2
        """
        hyps = self.hyp_para if hyps is None else hyps
        if self.f_reorient:
            raise NotImplementedError('Reorientation not implemented for Torch')

        # Book-keeping
        n1 = len(atoms_X1)
        n2 = len(atoms_X2)

        X1_g = [x1.detach().clone().requires_grad_() for x1 in X1]
        X2_g = [x2.detach().clone().requires_grad_() for x2 in X2]

        def k(m, n):
            return self.kernel_func(atoms_X1[m], atoms_X2[n], X1[m], X2[n], hyps)

        def k_p(m, n):
            y = X2_g[n]
            return jacobian(self.kernel_func(atoms_X1[m], atoms_X2[n], X1_g[m], y, hyps), y)

        def k_pT(m, n):
            x = X1_g[m]
            return jacobian(self.kernel_func(atoms_X1[m], atoms_X2[n], x, X2_g[n], hyps), x)

        def k_pH(m, n):
            x = X1_g[m]
            y = X2_g[n]
            return hessian2(self.kernel_func(atoms_X1[m], atoms_X2[n], x, y, hyps), x, y)

        def make_blk(m, n):
            top = torch.hstack([k(m, n), k_p(m, n)])
            bot = torch.hstack([k_pT(m, n).reshape(-1, 1), k_pH(m, n)])
            return torch.vstack([top.reshape(1, -1), bot])

        K = torch.cat([torch.cat([make_blk(m, n) for n in range(n2)], dim=1) for m in range(n1)])

        # Symmetrize for stability
        if n1 == n2 and torch.cat([torch.eq(x1, x2) for x1, x2 in zip(X1, X2)]).all():
            K = 0.5 * (K.transpose(-1, -2) + K)

        return K

    def kernel_grad_arg1(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. first argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx1
        """
        x1 = x1.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(self.hyp_para, atoms_x1, atoms_x2, x1, x2), x1)

    def kernel_grad_arg2(self, atoms_x1: MADGPAtoms, atoms_x2: MADGPAtoms, x1: Tensor, x2: Tensor) -> Tensor:
        """Derivative of kernel w.r.t. second argument.

        Args:
            atoms_x1 (MADGPAtoms):
            atoms_x2 (MADGPAtoms):
            x1 (Tensor):
            x2 (Tensor):

        Returns:
            Tensor: dk(x1, x2)/dx2
        """
        x2 = x2.detach().clone().requires_grad_()
        return jacobian(self.kernel_func(self.hyp_para, atoms_x1, atoms_x2, x1, x2), x2)

    def kernel_theta_derivative(self, atoms_x: List[MADGPAtoms], X: List[Tensor],
                                theta) -> Tensor:
        """
        Calc the dk/dtheta
        Args:
            ...
        Returns:

        """
        k_l = lambda theta: self.kernel_matrix2(atoms_x, atoms_x, X, X, theta)
        joc = torch.autograd.functional.jacobian(k_l, theta, vectorize=True, strategy='forward-mode')
        return joc

    # def kernel_matrix3(self, atoms_X1, atoms_X2, X1, X2):
    #     """
    #     :param atoms_X1: [MADGPAtoms](N1)
    #     :param atoms_X2: [MADGPAtoms](N2)
    #     :param X1: torch.tensor[N1xD]
    #     :param X2: torch.tensor[N2xD]
    #     :return: torch.tensor[N1xN2]
    #         kernel_func(X1, X2)
    #     """
    #     # Book-keeping
    #     n1, d = X1.shape[-2:]
    #     n2 = X2.shape[-2:][0]

    #     # Covariance matrix
    #     K = torch.zeros(n1 * (d + 1), n2 * (d + 1), device=X1.device, dtype=X1.dtype)

    #     # 1) Kernel block
    #     K[:n1, :n2] = torch.stack([torch.tensor([self.kernel_func(self.hyp_para, a1, a2, x1, x2) for a2, x2 in zip(atoms_X2, X2)]) for a1, x1 in zip(atoms_X1, X1)])

    #     x1_g = X1.detach().clone().requires_grad_()
    #     x2_g = X2.detach().clone().requires_grad_()

    #     # 2) First gradient block
    #     def k_p(m, n):
    #         y = x2_g[n]
    #         return jacobian(self.kernel_func(self.hyp_para, atoms_X1[m], atoms_X2[n], x1_g[m], y), y)
    #     grad_blk = torch.stack([torch.cat([k_p(m, n) for n in range(n2)]) for m in range(n1)])
    #     K[:n1, n2:] = grad_blk

    #     # 3) Second gradient block
    #     def k_p(m, n):
    #         x = x1_g[m]
    #         return jacobian(self.kernel_func(self.hyp_para, atoms_X1[m], atoms_X2[n], x, x2_g[n]), x)
    #     grad_blk2 = torch.cat([torch.stack([k_p(m, n) for n in range(n2)]) for m in range(n1)], dim=1)
    #     K[n1:, :n2] = grad_blk2.T

    #     # 4) Hessian block
    #     def k_p2(m, n):
    #         x = x1_g[m]
    #         y = x2_g[n]
    #         return hessian2(self.kernel_func(self.hyp_para, atoms_X1[m], atoms_X2[n], x, y), x, y)
    #     hessian_blk = torch.cat([torch.cat([k_p2(m, n) for n in range(n2)], dim=1) for m in range(n1)])
    #     K[n1:, n2:] = hessian_blk

    #     # Symmetrize for stability
    #     if n1 == n2 and torch.eq(X1, X2).all():
    #         K = 0.5 * (K.transpose(-1, -2) + K)

    #     # Rearrange so that jacobians and hessians are grouped per point
    #     pi1 = torch.cat([torch.tensor([n] + [n1 + d * n + j for j in range(d)]) for n in range(n1)])
    #     pi2 = torch.cat([torch.tensor([n] + [n2 + d * n + j for j in range(d)]) for n in range(n2)])
    #     K = K[pi1, :][:, pi2]

    #     return K
