"""Layers and activations for the ``scale`` parameter of a continuous variable.

A :class:`~torch_concepts.nn.modules.mid.factors.cpd.ParametricCPD` applies no
activation, so each of its modules must output a value in the domain of its
parameter. A module for the scale is therefore a layer followed by an activation,
composed with :class:`~torch_concepts.nn.Sequential`. The activation depends on the
distribution:

* ``Normal`` has a positive ``scale`` per element, given by ``torch.nn.Softplus``;
* ``MultivariateNormal`` has a triangular matrix ``scale_tril`` with a positive
  diagonal, given by :class:`TrilActivation`.

:class:`GlobalScale` can be used as the layer. It returns a single value shared by
every sample and element, as in a homoscedastic Gaussian likelihood.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

# TODO: could these be implemented as PyC layers?

class TrilActivation(nn.Module):
    """Map a flat tensor to a Cholesky factor ``scale_tril``.

    ``MultivariateNormal`` is parametrized by the lower-triangular Cholesky
    factor :math:`L` of its covariance. The input holds the
    ``size * (size + 1) // 2`` free entries of :math:`L` in its last dimension,
    in the row-major order of :func:`torch.tril_indices`. The output is the
    ``(*leading, size, size)`` lower-triangular matrix. Its diagonal is made
    positive, so that :math:`L L^\\top` is a valid positive-definite covariance.

    Parameters
    ----------
    size : int
        Event width of the variable, i.e. the side length of :math:`L`.
    transform : callable, default ``F.softplus``
        Applied to the diagonal entries only. It must return non-negative values.
    floor : float, default 1e-6
        Added to the diagonal so that :math:`L` is never singular.

    Examples
    --------
    >>> import torch
    >>> from torch_concepts.nn import Sequential, TrilActivation
    >>> head = Sequential(torch.nn.Linear(4, 6), TrilActivation(size=3))
    >>> tril = head(torch.randn(8, 4))
    >>> tril.shape
    torch.Size([8, 3, 3])
    >>> bool((tril.diagonal(dim1=-2, dim2=-1) > 0).all())
    True
    >>> bool((tril.triu(diagonal=1) == 0).all())
    True
    """

    def __init__(
        self,
        size: int,
        transform: Callable[[torch.Tensor], torch.Tensor] = F.softplus,
        floor: float = 1e-6,
    ) -> None:
        super().__init__()
        self.size = int(size)
        self.transform = transform
        self.floor = floor
        rows, cols = torch.tril_indices(self.size, self.size)
        # Buffers: they must follow the module across device and dtype casts.
        self.register_buffer("_rows", rows, persistent=False)
        self.register_buffer("_cols", cols, persistent=False)
        self.register_buffer("_is_diag", rows == cols, persistent=False)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        expected = self.size * (self.size + 1) // 2
        if raw.shape[-1] != expected:
            raise ValueError(
                f"{type(self).__name__}: got {raw.shape[-1]} values but a "
                f"{self.size}x{self.size} Cholesky factor needs {expected}."
            )
        # Transform the diagonal entries *before* scattering: writing into the
        # assembled matrix's diagonal view afterwards would be an in-place op on
        # a tensor autograd already tracks.
        values = torch.where(self._is_diag, self.transform(raw) + self.floor, raw)
        tril = raw.new_zeros(*raw.shape[:-1], self.size, self.size)
        tril[..., self._rows, self._cols] = values
        return tril

    def extra_repr(self) -> str:
        name = getattr(self.transform, "__name__", repr(self.transform))
        return f"size={self.size}, transform={name}, floor={self.floor}"


class GlobalScale(nn.Module):
    """One scalar scale, shared by every element and every sample.

    The input is used only for its batch size ``x.shape[0]``. The output is a single
    value broadcast to ``(batch, size)``. It must be followed by ``nn.Softplus``:
    the standard deviation is ``softplus(output)``.

    With ``learnable=False`` the scale is a fixed hyperparameter. This matters when
    a Gaussian likelihood is summed with other loss terms, e.g. the KL divergence of
    a VAE. The gradient of the likelihood with respect to the mean is proportional to
    ``1 / scale**2``, so a learned scale changes the relative weight of the terms
    during training, whereas a fixed scale keeps it constant.

    Parameters
    ----------
    size : int
        Event width of the variable (``variable.size``).
    init : float, default 1.0
        The standard deviation, i.e. the value after ``softplus``. It is the initial
        value if ``learnable``, and the fixed value otherwise.
    learnable : bool, default True
        Whether the value is trained. If ``False`` it is a non-persistent
        buffer: it follows ``.to(device)`` but is not saved in the ``state_dict``.

    Examples
    --------
    >>> import torch
    >>> from torch_concepts.nn import GlobalScale
    >>> scale = GlobalScale(size=784, init=0.1)
    >>> sum(p.numel() for p in scale.parameters())
    1
    >>> raw = scale(torch.randn(5, 32))
    >>> raw.shape
    torch.Size([5, 784])
    >>> torch.allclose(torch.nn.functional.softplus(raw), torch.full_like(raw, 0.1), atol=1e-6)
    True

    Fixed instead of learned:

    >>> fixed = GlobalScale(size=784, init=0.1, learnable=False)
    >>> sum(p.numel() for p in fixed.parameters())
    0
    """

    def __init__(self, size: int, init: float = 1.0, learnable: bool = True) -> None:
        super().__init__()
        self.size = int(size)
        self.learnable = bool(learnable)
        raw = torch.tensor(math.log(math.expm1(float(init))))
        if self.learnable:
            self.raw = nn.Parameter(raw)
        else:
            self.register_buffer("raw", raw, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.raw.expand(x.shape[0], self.size)

    def extra_repr(self) -> str:
        return f"size={self.size}, learnable={self.learnable}"
