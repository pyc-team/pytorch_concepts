"""
Abstract class for factors.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Callable, Dict, Mapping, Optional, List, Set, Tuple, Union

import torch
import torch.nn as nn
from ..variable import ConceptVariable, EmbeddingVariable, Variable
from ...low.lazy import LazyConstructor


# Known PyC parameter-name combinations
_PYC_PARAM_SETS = [
    {'concepts'},
    {'embeddings'},
    {'concepts', 'embeddings'},
]

# Key the shared trunk is registered under in the signature/aggregator maps, so
# it reuses the same PyC-vs-standard resolution as the parameter modules. 
_TRUNK_KEY = "__trunk__"


def _cat_parents(inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate parent values along the last dim, preserving their shape.

    No flattening or reshaping is performed: every parent value keeps its full
    event shape and the tensors are concatenated along ``dim=-1``. 
    A single parent is returned as-is.

    NOTE: this deliberately raises when the values have mismatched non-concatenation
    dimensions (e.g. a matrix-valued parent alongside a vector-valued one).

    NOTE: in the case of a single input, returning as-is avoids a copy.
    A parametrization layer module must then not modify its input in place.
    """
    vals = [
        v.float() if not v.is_floating_point() else v
        for v in inputs.values()
    ]
    return vals[0] if len(vals) == 1 else torch.cat(vals, dim=-1)


def _module_input_names(mod: nn.Module) -> Set[str]:
    """Return the explicit keyword/positional parameter names of ``mod.forward``."""

    from ...low.sequential import Sequential

    while isinstance(mod, Sequential) and len(mod) > 0:
        mod = mod[0]
    sig = inspect.signature(mod.forward)
    return {
        name
        for name, p in sig.parameters.items()
        if name != "self"
        and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


class ParametricFactor(nn.Module, ABC):
    """Abstract class for factors parameterised by torch.nn.Module.

    Concrete factor types (directed: :class:`ParametricCPD`; undirected:
    ``ParametricPotential``) must subclass this and implement :meth:`forward`.

    **Subclass contract.** Before calling ``super().__init__``, a subclass must
    set ``self.inputs``: the ordered list of variables the aggregation machinery
    feeds to the parametrization modules. For a :class:`ParametricCPD` these are
    the CPD's parents; for a ``ParametricPotential`` they are its ``scope``. 
    This is the only attribute the base class reads off the subclass.

    Subclasses call ``super().__init__(parametrization, aggregate)`` to store:

    - ``self.parametrization`` — an ``nn.ModuleDict`` mapping parameter names
      to ``nn.Module`` instances.
    - ``self._module_signatures`` — cached ``forward`` param-name sets, one per
      module in ``parametrization`` (computed once at construction time).
    - ``self._aggregators`` — per-parameter aggregation callables, resolved at
      construction time. Standard modules get :meth:`_standard_aggregate`;
      PyC modules get :meth:`_pyc_aggregate`; user-supplied callables override.

    Parameters
    ----------
    parametrization : dict[str, nn.Module]
        Maps each parameter name to the ``nn.Module`` producing it. Normalised
        into an ``nn.ModuleDict``; an already-built :class:`LazyConstructor` is
        unwrapped to its concrete module. Concrete subclasses resolve any
        *unbuilt* lazy entries before calling ``super().__init__``, since the
        sizes those need come from the factor's own variables.
    aggregate : callable or dict[str, callable], optional
        How the input values are combined into each parameter module's input.

        - ``None`` (the default) — auto-select :meth:`_standard_aggregate` or
          :meth:`_pyc_aggregate` per module, from its ``forward`` signature.
        - a single callable — used for every parameter module.
        - a dict — the keyed callable is used for the matching parameter
          module; any missing key falls back to the auto-selected default.

        A user-supplied aggregate is called with a signature matching the
        parameter module's kind: for a **PyC** module it receives the parent
        values already split by type — ``agg(concepts, embeddings)``, each a
        ``Dict[Variable, Tensor]`` — and must return the ``{'concepts': ...,
        'embeddings': ...}`` dict the module expects; for a **standard** module
        it receives the single ``agg(inputs)`` dict and returns one concatenated
        tensor. See :meth:`_resolve_aggregator`.
    trunk : nn.Module, optional
        A feature extractor **shared by every parameter module**. When given,
        the inputs are aggregated once and passed through ``trunk``, and each
        entry of ``parametrization`` maps the trunk's output to its parameter.

        The trunk's own aggregation is resolved from its ``forward`` signature
        by the same PyC-vs-standard rule as a parameter module. A single
        callable ``aggregate`` applies to it as usual; a **dict** ``aggregate``
        must key it under ``'__trunk__'``, since the parameter modules no longer
        aggregate anything themselves.

    Raises
    ------
    TypeError
        If a subclass reaches ``super().__init__`` without having set
        ``self.inputs``, if ``aggregate`` is neither ``None``, a callable,
        nor a dict whose values are all callables, or if ``trunk`` is not an
        ``nn.Module``.
    """

    # Ordered aggregation inputs, set by every concrete subclass before
    # ``super().__init__`` (see the class docstring).
    inputs: List[Variable]

    def __init__(
        self,
        parametrization: Dict[str, nn.Module],
        aggregate: Optional[
            Union[
                Callable,
                Dict[str, Callable],
            ]
        ] = None,
        trunk: Optional[nn.Module] = None,
    ):
        super().__init__()

        if not hasattr(self, "inputs"):
            raise TypeError(
                f"{type(self).__name__}: subclasses must set `self.inputs` (the "
                "ordered aggregation inputs) before calling super().__init__()."
            )

        if trunk is not None and not isinstance(trunk, nn.Module):
            raise TypeError(
                f"{type(self).__name__}: `trunk` must be an nn.Module, "
                f"got {type(trunk).__name__}."
            )

        parametrization = self._initialize_parametrization(parametrization)

        # Cache each module's forward parameter names once at construction time.
        self._module_signatures: Dict[str, Set[str]] = {
            pname: _module_input_names(mod)
            for pname, mod in parametrization.items()
        }
        # The trunk joins the same map under ``_TRUNK_KEY`` so it reuses the
        # PyC-vs-standard aggregation resolution unchanged.
        if trunk is not None:
            self._module_signatures[_TRUNK_KEY] = _module_input_names(trunk)

        # Normalise the user input to one entry per parameter (``None`` = use
        # the auto-selected default), then adapt each to the uniform
        # ``inputs -> result`` call site used by the CPD's forward.
        # With a trunk, aggregation happens once (for the trunk) instead of once
        # per parameter, so only the trunk's key needs an aggregator.
        keys = [_TRUNK_KEY] if trunk is not None else list(parametrization)
        if aggregate is None:
            per_param: Dict[str, Optional[Callable]] = {k: None for k in keys}
        elif callable(aggregate):
            per_param = {k: aggregate for k in keys}
        elif isinstance(aggregate, dict):
            bad = [k for k, v in aggregate.items() if not callable(v)]
            if bad:
                raise TypeError(
                    f"ParametricFactor: aggregate dict contains non-callable "
                    f"values for keys {bad}."
                )
            per_param = {k: aggregate.get(k) for k in keys}
        else:
            raise TypeError(
                "ParametricFactor: `aggregate` must be None, a callable, or a "
                f"dict mapping parameter names to callables, got {type(aggregate).__name__}."
            )
        self._aggregators: Dict[str, Callable] = {
            pname: self._resolve_aggregator(pname, agg) for pname, agg in per_param.items()
        }

        self.parametrization = parametrization
        self.trunk = trunk
        # The resolved aggregators close over ``self.inputs``, so they cannot be
        # reused by a factor with different inputs. Keeping the user's argument
        # is what lets one be rebuilt over unpacked parents (see
        # :func:`~..inference.utils.unpack_plates`).
        self._aggregate_arg = aggregate

    def _initialize_parametrization(
        self,
        parametrization: Dict[str, nn.Module],
    ) -> nn.ModuleDict:
        """Create a ``nn.ModuleDict`` from the parametrization.

        Accepts a plain dict (or an existing ``nn.ModuleDict``) mapping each
        parameter name to an ``nn.Module``. Concrete subclasses resolve any
        :class:`LazyConstructor` entries before calling ``super().__init__`` —
        the input/output sizes a lazy layer needs come from the factor's
        variables, which only the subclass knows (see
        :meth:`ParametricCPD._instantiate_lazy`). As a safeguard, an
        already-built ``LazyConstructor`` is unwrapped to its concrete module.
        """

        modules: Dict[str, nn.Module] = {}
        for pname, module in parametrization.items():
            if isinstance(module, LazyConstructor) and module.module is not None:
                module = module.module
            modules[pname] = module
        return nn.ModuleDict(modules)

    # ------------------------- Aggregation -------------------------

    def _is_pyc(self, pname: str) -> bool:
        """Whether the parameter module follows the PyC ``concepts``/``embeddings``
        calling convention."""
        return self._module_signatures[pname] in _PYC_PARAM_SETS

    def _select_default(self, pname: str) -> Callable:
        """Select the default aggregation for a parameter module."""
        return self._pyc_aggregate if self._is_pyc(pname) else self._standard_aggregate

    def _resolve_aggregator(
        self,
        pname: str,
        user_aggregate: Optional[Callable],
    ) -> Callable:
        """Adapt an aggregate to the uniform ``inputs -> result`` call site."""
        if user_aggregate is None:
            return self._select_default(pname)
        if self._is_pyc(pname):
            def aggregator(inputs, _agg=user_aggregate):
                concepts, embeddings = self._split_by_type(inputs)
                return _agg(concepts, embeddings)
            return aggregator
        return user_aggregate

    def _standard_aggregate(
        self,
        inputs: Dict[Variable, torch.Tensor],
    ) -> torch.Tensor:
        """Default aggregation for standard torch modules.

        Concatenates the parent values along the last dim without reshaping.
        """
        return _cat_parents(inputs)

    def resolve_value(
        self, v: Variable, values: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Tensor for input ``v`` from a name-keyed ``values`` mapping.

        Looked up by ``v``'s exact name first (so a caller may key by the
        member handle directly), then by its owning plate's name, in which case
        that member is selected off the member axis (a view, no copy). Either
        way the result is in event layout, which is what a parametrization
        module expects. A superset of keys is fine — unrelated entries are
        ignored.
        """
        value = values.get(v.name)
        if value is not None:
            # Normalise whatever the caller keyed in — a cached member-layout
            # tensor, or a plain event-shaped one a user passed directly. The
            # cache reading wins when both fit: a user calling a factor
            # directly with a single-member value whose leading shape ends in 1,
            # ``(5, 1, 3)``, gets leading ``(5,)``. The engines never do.
            return v.as_event(value)
        owner = v.plate
        value = values.get(owner.name)
        if value is not None:
            # One member out of its owner's value: a view along the member axis.
            return owner.member_of(value, v.name)
        raise KeyError(
            f"{type(self).__name__}({self.name!r}): no value for input "
            f"{v.name!r} (owner {owner.name!r}) in keys {sorted(values)}."
        )

    def _split_by_type(
        self,
        inputs: Dict[Variable, torch.Tensor],
    ) -> Tuple[Dict[Variable, torch.Tensor], Dict[Variable, torch.Tensor]]:
        """Partition input values into ``(concepts, embeddings)`` dicts by
        variable type, preserving the declared input order."""
        concepts: Dict[Variable, torch.Tensor] = {}
        embeddings: Dict[Variable, torch.Tensor] = {}
        for p in self.inputs:
            if p not in inputs:
                continue
            if isinstance(p, ConceptVariable):
                concepts[p] = inputs[p]
            elif isinstance(p, EmbeddingVariable):
                embeddings[p] = inputs[p]
            else:
                raise ValueError(
                    f"{type(self).__name__}({self.name!r}): input "
                    f"{p.name!r} has invalid type {type(p).__name__}, "
                    "expected ConceptVariable or EmbeddingVariable."
                )
        return concepts, embeddings

    def _pyc_aggregate(
        self,
        inputs: Dict[Variable, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Default aggregation for PyC-style modules.

        Splits parent values by type (:meth:`_split_by_type`) and concatenates
        each group along the last dim (see :func:`_cat_parents`), returning a
        dict with keys ``'concepts'`` and/or ``'embeddings'`` matching the
        module's ``forward`` signature.
        """
        concepts, embeddings = self._split_by_type(inputs)
        out: Dict[str, torch.Tensor] = {}
        if concepts:
            out["concepts"] = _cat_parents(concepts)
        if embeddings:
            out["embeddings"] = _cat_parents(embeddings)
        return out

    # ------------------------- Abstract methods -------------------------

    @abstractmethod
    def forward(
        self,
        inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the factor output given its input variable values.

        Subclasses define the precise signature and semantics:

        - :class:`ParametricCPD` accepts ``parent_values`` and returns a
          named distribution-parameter dict (e.g. ``{"probs": ...}``).
        - :class:`ParametricPotential` accepts clique variable values
          and returns a named energy-parameter dict.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable key under which a :class:`ProbabilisticModel` registers this factor.

        A :class:`ParametricCPD` uses its child variable's name (so a
        :class:`BayesianNetwork`'s ``factors`` keeps its historical
        ``{child_name: cpd}`` keying); a :class:`ParametricPotential` uses an
        explicit or scope-derived name.
        """

    @property
    @abstractmethod
    def scope(self) -> List[Variable]:
        """The variables this factor touches (its factor-graph edges).

        For a directed CPD this is ``[child, *parents]``; for an undirected
        potential it is the clique of variables the energy ranges over —
        including any that happen to be observed, since a potential has no
        separate notion of a conditioning input.
        """

    @abstractmethod
    def log_potential(
        self,
        assignment: Dict["Variable", torch.Tensor],
    ) -> torch.Tensor:
        """Log score ``log φ_f`` of a joint assignment over :attr:`scope`.

        - :class:`ParametricCPD` returns ``log p(child | parents)`` evaluated at
          the assignment.
        - :class:`ParametricPotential` returns ``-E(scope)``.

        Parameters
        ----------
        assignment : dict[Variable, Tensor]
            Value ``(*leading, *var.shape)`` for **every** variable in
            :attr:`scope` — free ones at the value being scored, observed ones
            at their evidence. Any number of leading (batch-like) dimensions is
            allowed, as long as every entry agrees on them. The assignment must
            be complete; the factor does not fall back to any other source.

        Returns
        -------
        torch.Tensor
            Log-potential of shape ``(*leading,)``.
        """