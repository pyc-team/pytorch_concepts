"""Prior modules for root CPDs, i.e. the distributions of variables without parents.

Three types are provided:

* :class:`LearnablePrior`: a trainable ``nn.Parameter``;
* :class:`FixedPrior`: values known a priori, held as a non-learnable buffer;
* :class:`TiedPrior`: values read from another module at every call.

The prior modules return their values without any activation. The output of a
:class:`LearnablePrior` is unconstrained. If it parametrizes a probability, compose it
with an activation (e.g. ``torch.nn.Sigmoid``) in a :class:`~torch_concepts.nn.Sequential`.
The argument ``broadcast`` has no effect on a prior inside a ``Sequential``: its
values are always expanded over the batch dimensions.
"""

from __future__ import annotations

from typing import Callable, Tuple, Union

import torch
import torch.nn as nn


class LearnablePrior(nn.Module):
    """Learnable parameter module for root (parent-less) CPDs.

    Wraps a single ``nn.Parameter`` of the requested ``size`` and returns it on
    ``forward()``. The parameter is randomly initialised from a standard normal
    distribution.

    Parameters
    ----------
    size : int or tuple of int
        Shape of the parameter. An int gives a 1-D vector of that length; a
        tuple gives a parameter of that shape. Must match the per-parameter
        size the target distribution expects (e.g. ``1`` for a Bernoulli
        ``logits``, ``k`` for a ``k``-way OneHotCategorical ``logits``).
    broadcast : bool, default True
        Whether inference engines expand the values over the batch dimensions.
        Set to ``False`` for values that are not defined per sample and must stay
        unbatched, e.g. a matrix shared by all samples.
    """

    def __init__(self, size: Union[int, Tuple[int, ...]], broadcast: bool = True) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.randn(size))
        self.broadcast = broadcast

    def forward(self) -> torch.Tensor:
        return self.param


class FixedPrior(nn.Module):
    """Non-learnable prior module holding parameter values known a priori.

    The supplied values are registered as a buffer. They are not updated by the
    optimizer, follow ``.to(device)``, and are saved in the module ``state_dict``.
    Use this class when the parameter of a root distribution is known in advance
    (e.g. a fixed prior probability).

    Parameters
    ----------
    values : torch.Tensor
        The fixed parameter values (cloned into a buffer). Their shape must
        match the per-parameter shape the target distribution expects.
    broadcast : bool, default True
        Whether inference engines expand the values over the batch dimensions.
        Set to ``False`` for values that are not defined per sample and must stay
        unbatched, e.g. a matrix shared by all samples.
    """

    def __init__(self, values: torch.Tensor, broadcast: bool = True) -> None:
        super().__init__()
        tensor = values.detach().clone()
        self.register_buffer("values", tensor)
        self.broadcast = broadcast

    def forward(self) -> torch.Tensor:
        return self.values


class TiedPrior(nn.Module):
    """Prior that reads its values from an external source, without copying them.

    Holds a callable and returns its result on ``forward()``. Use this class to tie
    a root CPD to values that belong to another module (e.g. an embedding matrix).
    The values are not registered as a parameter or buffer of this module, and always
    have the current device and dtype of the source.

    Parameters
    ----------
    get_values : Callable[[], torch.Tensor]
        Returns the prior's values, typically a view of existing weights.
    broadcast : bool, default True
        Whether inference engines expand the values over the batch dimensions.
        Set to ``False`` for values that are not defined per sample and must stay
        unbatched, e.g. a matrix shared by all samples.
    """

    def __init__(self, get_values: Callable[[], torch.Tensor], broadcast: bool = True) -> None:
        super().__init__()
        self._get_values = get_values
        self.broadcast = broadcast

    def forward(self) -> torch.Tensor:
        return self._get_values()
