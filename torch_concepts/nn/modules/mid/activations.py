"""The standard activation for a distribution parameter.

A :class:`~torch_concepts.nn.modules.mid.factors.cpd.ParametricCPD` applies no
activation: every parametrization module must already emit a value in its
parameter's natural domain. That leaves the caller having to know which squashing
function each parameter needs — sigmoid for a ``Bernoulli``'s ``probs``, a
*per-member* softmax for a categorical's, softplus for a ``Normal``'s ``scale``,
a Cholesky assembly for a ``MultivariateNormal``'s ``scale_tril``, and nothing at
all for ``logits`` or ``loc``.

:class:`DefaultActivation` looks that answer up in the registry
(:func:`~torch_concepts.nn.modules.mid.distributions.spec_for_param`) instead, so
a head is written as a raw layer composed with the variable it parametrizes::

    ParametricCPD(
        concepts, 
        distribution=Bernoulli, 
        parametrization={'probs': Sequential(
            MLP(64, 128, concepts.size), DefaultActivation(concepts, 'probs'))
        }
    )

The activation follows from the variable's type and the parameter's name:
``probs`` of a binary variable takes a sigmoid.

Adding a family therefore stays a single registry entry: declare its
``param_activations`` and every head built this way follows.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .distributions import spec_for_param
from .variable import Variable


class DefaultActivation(nn.Module):
    """Map a raw network output into a distribution parameter's domain.

    The activation is resolved once, at construction, from the registry's
    :attr:`~torch_concepts.nn.modules.mid.distributions.DistributionSpec.param_activations`
    and held as a child module — so it is part of ``state_dict()`` and follows
    ``.to(device)`` like any other layer.

    Parameters
    ----------
    variable : Variable
        The variable whose parameter is being produced.
    param : str
        The distribution parameter this activation produces (``'probs'``,
        ``'scale'``, ``'loc'``, ``'logits'``, ``'scale_tril'``, ``'value'``).
        Must be a parameter of a family that can describe the variable.

    Raises
    ------
    ValueError
        If a variable of this type has no parameter ``param``.

    Examples
    --------
    A head for the ``probs`` of a binary variable, in a plain ``nn.Sequential``:

    >>> import torch
    >>> from torch_concepts.nn import ConceptVariable, DefaultActivation
    >>> c = ConceptVariable('c', type='binary', size=3)
    >>> head = torch.nn.Sequential(torch.nn.Linear(4, c.size),
    ...                            DefaultActivation(c, 'probs'))
    >>> probs = head(torch.randn(8, 4))
    >>> bool(((probs >= 0) & (probs <= 1)).all())
    True

    A categorical plate of 2 members with 3 states each: the 6 columns normalise
    per member, not across the whole row.

    >>> plate = ConceptVariable('p', members=['a', 'b'],
    ...                         type='categorical', size=3)
    >>> probs = DefaultActivation(plate, 'probs')(torch.randn(8, plate.size))
    >>> probs.shape
    torch.Size([8, 6])
    >>> torch.allclose(probs.reshape(8, 2, 3).sum(-1), torch.ones(8, 2))
    True

    ``logits`` are unconstrained, so the same call is a no-op:

    >>> raw = torch.randn(8, 3)
    >>> torch.equal(DefaultActivation(c, 'logits')(raw), raw)
    True

    See Also
    --------
    torch_concepts.nn.TrilActivation : the ``scale_tril`` activation this composes.
    """

    def __init__(self, variable: Variable, param: str) -> None:
        super().__init__()
        spec = spec_for_param(variable.type, param, "DefaultActivation")
        self.param = param
        self.type = variable.type
        factory = spec.param_activations.get(param)
        # A parameter without a declared activation is
        # unconstrained: the raw output is already valid.
        self.activation: nn.Module = (
            factory(variable.size, variable.member_size)
            if factory is not None
            else nn.Identity()
        )

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.activation(raw)

    def extra_repr(self) -> str:
        return f"param={self.param!r}, type={self.type!r}"
