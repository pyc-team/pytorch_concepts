"""Output containers for PGM inference engines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Union

import torch

from ...tensor import AnnotatedTensor


#: One variable's distribution parameters, e.g. ``{'loc': ..., 'scale': ...}``.
#: :meth:`BaseInference._assemble_params` turns these into the annotated tensors
#: of an :class:`InferenceOutput`.
ParamDict = Dict[str, torch.Tensor]


#: The distribution-parameter names an engine may report. Each is also an
#: ``InferenceOutput`` property (``out.probs``, ``out.logits``, ...) reading
#: ``params[<name>]``.
QUANTITIES = ("probs", "logits", "loc", "scale", "scale_tril", "value")

#: Quantities a *continuous* concept may be reported under, in fallback order:
#: ``loc`` for a ``Normal``, ``value`` for a ``Delta``.
CONTINUOUS_QUANTITIES = ("loc", "value")


class _Unset:
    """Default for the quantity constructor arguments.

    An omitted quantity leaves ``params`` unchanged, while ``logits=None`` removes
    it from ``params``.
    """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unset>"


UNSET = _Unset()


def _quantity_property(name: str) -> property:
    """Build the ``out.<name>`` <-> ``out.params[<name>]`` accessor pair."""

    def getter(self) -> Optional[AnnotatedTensor]:
        return self.params.get(name)

    def setter(self, value) -> None:
        if isinstance(value, _Unset):
            return
        if value is None:
            self.params.pop(name, None)
        else:
            self.params[name] = value

    getter.__name__ = name
    return property(getter, setter, doc=f"``params[{name!r}]``, or ``None`` when absent.")


class ParamsDict(Dict[str, AnnotatedTensor]):
    """A ``{quantity: AnnotatedTensor}`` dict that can also be indexed by variable.

    A quantity is the name of a distribution parameter, e.g. ``logits``. Indexing
    with the name of a variable, a plate or a plate member returns its parameters
    as ``{quantity: AnnotatedTensor}``::

        out.params['logits']            # one tensor spanning all variables
        out.params['c1']                # {'logits': <c1's columns>}
        out.params['c1']['logits']      # == out.logits['c1']

    Only indexing accepts variable names: iteration, ``get`` and ``in`` work on
    the quantities. If a variable has the name of a reported quantity (e.g. a
    concept called ``scale``), indexing returns the quantity.
    """

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        views: Dict[str, AnnotatedTensor] = {}
        for quantity, tensor in dict.items(self):
            annotations = tensor.annotations
            if (
                key in annotations.label_to_index
                or key in annotations.label_groups
            ):
                views[quantity] = tensor[key]
        if not views:
            raise KeyError(
                f"{key!r} is neither a reported quantity {tuple(self)} nor a "
                f"queried variable {InferenceOutput._addressable(self)}."
            )
        return views


def supervised_subset(tensor, target):
    """``tensor`` restricted to the variables ``target`` provides truth for.

    A quantity spans every queried variable that reports it. Some have no ground
    truth, such as the observation reconstructed by a generative model. Returns
    ``None`` if no variable is left, and ``tensor`` itself if all are kept.
    """
    if tensor is None or target is None:
        return tensor
    keep = tensor.annotations.labels_in(target.annotations)
    if len(keep) == len(tensor.annotations.labels):
        return tensor
    return tensor[keep] if keep else None


#: Quantities a *discrete* concept may be reported under, in fallback order.
DISCRETE_QUANTITIES = ("logits", "probs")


def resolve_quantity(params, configured, candidates, target):
    """The quantity tensor that loss and metrics score a concept type on.

    ``params[configured]`` if ``configured`` is given, else the first of
    ``candidates`` holding at least one concept ``target`` supervises; ``None``
    if none does.

    .. warning::
        Only one quantity is returned: supervised concepts reported under
        another candidate (e.g. binary under ``probs``, categorical under
        ``logits``) are silently not scored.
    """
    for quantity in (configured,) if configured else candidates:
        if supervised_subset(params.get(quantity), target) is not None:
            return params[quantity]
    return None


# ---------------------------------------------------------------------------
# InferenceOutput
# ---------------------------------------------------------------------------

@dataclass
class InferenceOutput:
    """Return value of every inference engine.

    An engine fills only the attributes it can compute. For instance, a
    deterministic forward pass gives no ``samples``, and a rejection sampler gives
    only ``probabilities``.

    The parameters are grouped by *quantity*, the name of a distribution
    parameter. ``params['logits']``, or equivalently ``out.logits``, is a single
    :class:`~torch_concepts.tensor.AnnotatedTensor` holding the logits of every
    queried variable that has them, concatenated along the **last** axis and
    labelled by variable (or plate-member) name. ``out.logits['c1']`` selects the
    columns of one variable. A variable with a Normal distribution appears in
    ``params['loc']`` and ``params['scale']`` instead.

    ``params`` can also be indexed by variable: ``params['c1']`` returns
    ``{'logits': <c1's columns>}`` (see :class:`ParamsDict`).

    Every tensor has shape ``(*leading, width)``, with any number of leading
    (batch-like) dimensions. A variable with a multi-dimensional shape is
    flattened: one declared with ``shape=(3, 4)`` takes 12 columns. The only
    exception is the matrix ``scale_tril`` of a multivariate Normal, of shape
    ``(*leading, size, width)``, where ``size`` is the size of one variable. The
    matrices of several variables are concatenated along the last axis, so these
    variables must have the same size.

    Attributes
    ----------
    params : dict[str, AnnotatedTensor]
        Distribution parameters of the queried variables, by quantity. Engines
        that compute a posterior marginal (e.g.
        :class:`~torch_concepts.nn.BeliefPropagation`) report it here as
        ``probs``. Variables observed as evidence have no parameters, except with
        :class:`~torch_concepts.nn.VariationalInference`, which reports every
        variable of the model. If only some members of a plate are observed, the
        parameters of all its members are reported.
    guide_params : dict[str, AnnotatedTensor]
        Parameters of the variational guide's latents, same layout as ``params``.
    samples : AnnotatedTensor or None
        Value of every variable that the engine computed, queried or not, labelled
        like ``params``. The values are samples, or modes with
        :class:`~torch_concepts.nn.MAPForwardInference`. ``None`` for the other
        engines.
    probabilities : torch.Tensor or None
        ``P(query | evidence)`` of shape ``(*leading,)``, when the query gives a
        value for each variable.

    Examples
    --------
    ::

        out = engine.query(query=['c1', 'c2'], evidence={'x': x})
        out.logits.shape                  # (*leading, width of c1 + c2)
        out.logits['c1']                  # c1's columns
        out.logits.binary()               # binary concepts' columns (or None)
    """

    params: Dict[str, AnnotatedTensor] = field(default_factory=dict)
    guide_params: Dict[str, AnnotatedTensor] = field(default_factory=dict)
    samples: Optional[AnnotatedTensor] = None
    probabilities: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        # Engines hand over plain dicts; wrap them so ``params`` (and the
        # guide's) gain the variable-first indexing without copying anything.
        if not isinstance(self.params, ParamsDict):
            self.params = ParamsDict(self.params)
        if not isinstance(self.guide_params, ParamsDict):
            self.guide_params = ParamsDict(self.guide_params)

    # Declared as fields so they can be passed to the constructor
    # (``InferenceOutput(logits=...)``). Each is turned into a property below, so
    # assigning one writes to ``params``.
    probs: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)
    logits: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)
    loc: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)
    scale: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)
    scale_tril: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)
    value: Optional[Union[torch.Tensor, AnnotatedTensor]] = field(default=UNSET, repr=False)

    @property
    def quantities(self) -> tuple:
        """The quantity names in ``params``."""
        return tuple(self.params)

    @staticmethod
    def _addressable(params: Dict[str, AnnotatedTensor]) -> tuple:
        """Every name that slices something out of a quantity-keyed dict.

        These are the labels and the group names (e.g. a plate and each of its
        members), over all the quantities.
        """
        names: Dict[str, None] = {}
        for tensor in params.values():
            annotations = tensor.annotations
            names.update(
                dict.fromkeys(annotations.label_groups)
            )
            names.update(dict.fromkeys(annotations.labels))
        return tuple(names)

    @property
    def variables(self) -> tuple:
        """Names of the variables, plates and plate members in ``params``."""
        return self._addressable(self.params)

    @property
    def guide_variables(self) -> tuple:
        """Names of the variables, plates and plate members in ``guide_params``."""
        return self._addressable(self.guide_params)

    def union_with(self, *others: "InferenceOutput") -> "InferenceOutput":
        """One output holding this one's and ``others``' variables.

        Use it to merge the results of several ``query`` calls into the single
        output a loss takes. Each quantity is concatenated along the annotated
        axis.

        Raises:
            ValueError: If a variable is reported by more than one output (use
                :meth:`rename_variable` on one of them first), or if more than one
                output has ``probabilities``.
        """
        outputs = (self, *others)
        seen = set()
        for out in outputs:
            names = set(out.variables) | set(out.guide_variables)
            if out.samples is not None:
                names |= set(out._addressable({"samples": out.samples}))
            if names & seen:
                raise ValueError(
                    f"union_with: {sorted(names & seen)} reported by more than one "
                    "output. Rename one side with `rename_variable` first."
                )
            seen |= names
        probabilities = [o.probabilities for o in outputs if o.probabilities is not None]
        if len(probabilities) > 1:
            raise ValueError("union_with: more than one output carries `probabilities`.")
        samples = _merge({"samples": o.samples} for o in outputs if o.samples is not None)
        return InferenceOutput(
            params=_merge(o.params for o in outputs),
            guide_params=_merge(o.guide_params for o in outputs),
            samples=samples.get("samples"),
            probabilities=probabilities[0] if probabilities else None,
        )

    def rename_variable(self, old: str, new: str) -> "InferenceOutput":
        """A copy with variable ``old`` (a label or a plate) called ``new``.

        The tensors share their data with the original. Use it before
        :meth:`union_with` when two outputs report the same variable.
        """
        def rename(tensor):
            if tensor is None:
                return None
            return AnnotatedTensor(tensor.tensor, tensor.annotations.rename({old: new}), tensor.axis)

        return InferenceOutput(
            params={q: rename(t) for q, t in self.params.items()},
            guide_params={q: rename(t) for q, t in self.guide_params.items()},
            samples=rename(self.samples),
            probabilities=self.probabilities,
        )


def _merge(dicts) -> Dict[str, AnnotatedTensor]:
    """Quantity-keyed dicts merged key by key, each quantity in one ``union_with``."""
    grouped = {}
    for d in dicts:
        for quantity, tensor in d.items():
            grouped.setdefault(quantity, []).append(tensor)
    return {q: ts[0].union_with(*ts[1:]) for q, ts in grouped.items()}


# Replace each quantity field with a property backed by ``params``. This is done
# after ``@dataclass`` has run, so that the generated ``__init__`` keeps the
# ``UNSET`` defaults and assigns through the property setter.
for _q in QUANTITIES:
    setattr(InferenceOutput, _q, _quantity_property(_q))
del _q

