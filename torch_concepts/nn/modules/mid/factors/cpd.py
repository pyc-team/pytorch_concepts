"""
ParametricCPD — Conditional distribution parameterised by a neural network.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn

from .....annotations import Annotations
from .....utils import _first_difference, _preview
from ..distributions import SPECS, DistributionSpec, spec_for
from .factor import ParametricFactor, _TRUNK_KEY
from ..variable import ConceptVariable, EmbeddingVariable, Variable, _broadcast


class ParametricCPD(ParametricFactor):
    """Conditional distribution parameterised by a neural network
    :math:`p(c_i \\mid \\mathrm{PA}(c_i))`.

    Every parametrization module must already emit a value in the parameter's
    natural domain — no activation is applied on its output. Root CPDs (no
    parents) use the same interface: pass a
    :class:`~torch_concepts.nn.LearnablePrior`, which holds a learnable
    parameter and returns it from a no-argument ``forward()``.

    Parameters
    ----------
    variable : Variable or list of Variable
        The child variable this CPD parametrizes. A **list** builds one
        independent CPD per variable, all sharing the same ``parents``, and
        returns them as a list.
    distribution : type or list of type
        The family of :math:`p(c_i \\mid \\mathrm{PA}(c_i))` (e.g.
        ``dist.Bernoulli``, ``dist.Normal``, ``Delta``). It must be able
        to describe the variable's ``type``, and determines which
        parameters ``parametrization`` must produce and how engines propagate
        and sample the variable. Use ``OneHotCategorical`` for a categorical
        variable: a plain ``Categorical`` is not supported, and some engines
        return wrong results with it. A list gives one family per
        variable, only when ``variable`` is a list.
    parametrization : nn.Module or dict[str, nn.Module] or list of dict
        Required — no default is inferred. Accepts:

        - a **dict** ``{param_name: nn.Module}``, explicit and valid for any
          distribution;
        - a single **nn.Module**, shorthand for a family with exactly one
          parameter (Bernoulli → ``probs``, Delta → ``value``). Rejected for a
          family needing several distinct parameters (Normal needs both ``loc``
          and ``scale``) — pass a dict there;
        - a per-CPD **list of dicts**, only when ``variable`` is a list.

        A single dict or module passed alongside a list of variables is
        deep-copied per CPD, so the CPDs do not share weights. Any unbuilt
        :class:`LazyConstructor` entry is instantiated here, sized from the
        parents and from what the family needs for each parameter.
    parents : list of Variable, optional
        Empty or omitted makes this a **root** CPD, whose modules are called
        with no arguments. 
        Entries may be whole variables or plate-member handles (``plate.member('c1')``), 
        in which case only that member's column is sliced out of the plate's value.
    aggregate : callable or dict[str, callable], optional
        How parent values are combined into each module's input; see
        :class:`ParametricFactor`. Defaults to concatenating the parents along
        the last dimension (or splitting them by variable type for a PyC-style
        module).
    trunk : nn.Module, optional
        A feature extractor shared by every parameter module. With a trunk the
        parents are aggregated and encoded **once**, and each entry of
        ``parametrization`` maps those features to its parameter, e.g. the
        ``loc`` and the ``scale`` of a ``Normal`` behind one pretrained
        backbone. Rejected on a root CPD, which has no inputs.
        An unbuilt :class:`LazyConstructor` head is then sized from the trunk's
        ``out_features``. See :class:`ParametricFactor`.
    dist_kwargs : dict or list of dict, optional
        Extra keyword arguments for the distribution constructor. A relaxed
        family needs its temperature here, as a tensor, to score a value:
        ``{'temperature': torch.tensor(0.5)}``. Its samples are drawn at the
        temperature of the inference engine instead. The score is the relaxed
        density, not the probability of a hard value, so
        :class:`BeliefPropagation`, :class:`PgmpyVariableElimination` and the
        evidence of :class:`ImportanceSampling` need the exact family.

    Raises
    ------
    ValueError
        If ``distribution`` is not a registered family, or cannot
        describe the variable (a ``Normal`` for a binary one, or a
        ``MultivariateNormal`` for a plate, whose members need one scalar per
        element). If ``parametrization`` is omitted for a single variable, is an
        empty dict, uses parameter names the family does not accept, uses the
        single-module shorthand for a multi-parameter family, or supplies a
        ``trunk`` on a root CPD.
    TypeError
        If ``variable`` is neither a ``Variable`` nor a list of them, if
        ``distribution`` is not a class, if a parent is not a ``Variable``, or
        if a parametrization value is not an ``nn.Module``.

    Examples
    --------
    A root Bernoulli prior, with the logits held by a learnable parameter:

    >>> import torch.nn as nn
    >>> from torch.distributions import Bernoulli
    >>> from torch_concepts.nn import (
    ...     ConceptVariable, EmbeddingVariable, LearnablePrior, ParametricCPD)
    >>> z = ConceptVariable("z", type="binary", size=2)
    >>> prior = ParametricCPD(
    ...     variable=z,
    ...     distribution=Bernoulli,
    ...     parametrization={"logits": LearnablePrior(z.size)},
    ... )
    >>> prior.is_root
    True

    A non-root Bernoulli CPD using the single-module shorthand, which expands
    to ``{'probs': ...}`` automatically:

    >>> x = EmbeddingVariable("x", size=4)
    >>> c = ConceptVariable("c", type="binary")
    >>> cpd = ParametricCPD(
    ...     variable=c,
    ...     distribution=Bernoulli,
    ...     parametrization=nn.Linear(4, 1),
    ...     parents=[x],
    ... )
    >>> sorted(cpd.parametrization)
    ['probs']
    """

    def __new__(
        cls,
        variable: Union[Variable, List[Variable]],
        distribution: Union[type, List[type]],
        parametrization: Optional[
            Union[nn.Module, Dict[str, nn.Module], List[Dict[str, nn.Module]]]
        ] = None,
        parents: Optional[List[Variable]] = None,
        aggregate: Optional[Callable[[Dict[str, torch.Tensor]], torch.Tensor]] = None,
        trunk: Optional[nn.Module] = None,
        dist_kwargs: Optional[Union[dict, List[Optional[dict]]]] = None,
    ):
        # Single-Variable path: defer to normal __init__. (A variable with named
        # members — a plate — is still a single Variable and takes this path: one
        # CPD produces all its members stacked on the last dimension.)
        if isinstance(variable, Variable):
            return super().__new__(cls)

        # List path: broadcast into one independent CPD per variable.
        if not isinstance(variable, list) or not all(
            isinstance(v, Variable) for v in variable
        ):
            raise TypeError(
                "ParametricCPD: `variable` must be a Variable or a list of "
                f"Variables, got {type(variable).__name__}."
            )

        n = len(variable)
        if isinstance(parametrization, list):
            if len(parametrization) != n:
                raise ValueError(
                    f"ParametricCPD: `parametrization` list length "
                    f"{len(parametrization)} does not match `variable` length {n}."
                )
            if not all(isinstance(p, dict) for p in parametrization):
                raise TypeError(
                    "ParametricCPD: when `parametrization` is a list, every element "
                    "must be a dict mapping parameter names to nn.Module instances."
                )
            modules = list(parametrization)
        elif isinstance(parametrization, dict):
            modules = [copy.deepcopy(parametrization) for _ in range(n)]
        elif isinstance(parametrization, nn.Module):
            modules = [copy.deepcopy(parametrization) for _ in range(n)]
        else:
            raise TypeError(
                "ParametricCPD: `parametrization` must be an nn.Module, a dict "
                "mapping parameter names to nn.Module instances, or a list of such dicts; "
                f"got {type(parametrization).__name__}."
            )
        families = _broadcast(distribution, n, "distribution")
        kwargs_list = _broadcast(dist_kwargs, n, "dist_kwargs")

        return [
            cls(
                v,
                families[i],
                modules[i],
                parents=parents,
                aggregate=aggregate,
                # Deep-copied per CPD for the same reason the parametrization is:
                # broadcast CPDs are independent and must not share weights. Build
                # the CPDs individually to share one trunk across them.
                trunk=copy.deepcopy(trunk) if trunk is not None else None,
                dist_kwargs=copy.deepcopy(kwargs_list[i]),
            )
            for i, v in enumerate(variable)
        ]

    def __init__(
        self,
        variable: Variable,
        distribution: type,
        parametrization: Optional[Union[nn.Module, Dict[str, nn.Module]]] = None,
        parents: Optional[List[Variable]] = None,
        aggregate: Optional[Callable[[Dict[str, torch.Tensor]], torch.Tensor]] = None,
        trunk: Optional[nn.Module] = None,
        dist_kwargs: Optional[dict] = None,
    ):
        # When __new__ returned a list, __init__ is also invoked once per
        # element with a singular Variable, so the list-path is a no-op here.
        if not isinstance(variable, Variable):
            return  # pragma: no cover

        parents = list(parents) if parents else []
        for p in parents:
            if not isinstance(p, Variable):
                raise TypeError(
                    f"ParametricCPD({variable.name!r}): every parent "
                    f"must be a Variable, got {type(p).__name__}."
                )

        # --- Distribution family ---
        # A CPD's family must be one the registry knows. This is the single
        # gate every CPD passes through.
        if not isinstance(distribution, type):
            raise TypeError(
                f"ParametricCPD({variable.name!r}): `distribution` must be a "
                "distribution class (e.g. dist.Bernoulli), got "
                f"{type(distribution).__name__}."
            )
        D = distribution
        spec = spec_for(D, f"ParametricCPD({variable.name!r})")
        if variable.type not in spec.types:
            fitting = sorted(f.__name__ for f, s in SPECS.items() if variable.type in s.types)
            raise ValueError(
                f"ParametricCPD({variable.name!r}): {D.__name__} cannot describe a "
                f"{variable.type} variable. Families that can: {', '.join(fitting)}."
            )
        # A plate sizes one parametrization for all k members at once, from the
        # variable's total event size — which splits per member only when each
        # parameter is one scalar per event element. MultivariateNormal's
        # triangular scale_tril is not, so its members get no shared head.
        if variable.n_members > 1 and not spec.is_per_element:
            raise ValueError(
                f"ParametricCPD({variable.name!r}): plate `members` need a distribution "
                f"with per-element parameters; {D.__name__} has a "
                "non-per-element parameter (e.g. MultivariateNormal's scale_tril). "
                "Model these members as separate variables instead."
            )

        # --- Expand parametrization shorthands ---
        if parametrization is None:
            raise ValueError(
                f"ParametricCPD({variable.name!r}): `parametrization` is required. "
                "There is no default for any node (root or non-root); pass an "
                "nn.Module or a {param_name: nn.Module} dict whose output is already "
                "in the parameter's domain. For a root prior, pass a LearnablePrior, "
                "e.g. parametrization={'logits': LearnablePrior(size)}."
            )
        elif isinstance(parametrization, nn.Module):
            default_pnames = spec.default_params
            if len(default_pnames) > 1:
                raise ValueError(
                    f"ParametricCPD({variable.name!r}): {D.__name__} requires multiple "
                    f"parameters {list(default_pnames)}; pass a dict mapping each "
                    "parameter name to its nn.Module."
                )
            parametrization = {default_pnames[0]: parametrization}
        elif not isinstance(parametrization, dict):
            raise TypeError(
                f"ParametricCPD({variable.name!r}): `parametrization` must be None, an "
                "nn.Module, or a dict mapping parameter names to nn.Module instances; "
                f"got {type(parametrization).__name__}."
            )

        # --- Validate parameter keys against known distribution families ---
        got_keys = set(parametrization.keys())
        if not got_keys:
            raise ValueError(
                f"ParametricCPD({variable.name!r}): `parametrization` dict must not be empty."
            )
        valid_sets = spec.valid_param_sets
        if not any(got_keys == vs for vs in valid_sets):
            options = [sorted(vs) for vs in valid_sets]
            raise ValueError(
                f"ParametricCPD({variable.name!r}): invalid parametrization keys "
                f"{sorted(got_keys)} for {D.__name__}. "
                f"Expected one of: {options}."
            )
        for pname, mod in parametrization.items():
            if not isinstance(mod, nn.Module):
                raise TypeError(
                    f"ParametricCPD({variable.name!r}): parametrization[{pname!r}] must be an "
                    f"nn.Module, got {type(mod).__name__}."
                )

        if trunk is not None and not parents:
            raise ValueError(
                f"ParametricCPD({variable.name!r}): a `trunk` needs parents to "
                "aggregate — a root CPD has no inputs to extract features from. "
                "Put the shared layers inside each parameter's module instead."
            )

        # Instantiate any LazyConstructor entries now that the parent (input)
        # and target (output) variable sizes are known.
        parametrization = self._instantiate_lazy(
            parametrization, variable, spec, parents, trunk
        )

        # Store the target variable and parents before super().__init__. These
        # are plain (non-nn.Module) objects, so assigning them prior to
        # nn.Module.__init__ is safe, and forward() reads self.variable.
        self.variable: Variable = variable
        self.parents: List[Variable] = parents
        self.distribution: type = distribution
        self.dist_kwargs: dict = dict(dist_kwargs) if dist_kwargs else {}

        super().__init__(
            parametrization=parametrization,
            aggregate=aggregate,
            trunk=trunk,
        )
        self._check_concept_order(aggregate)

    def _check_concept_order(self, aggregate) -> None:
        """Raise if a module built with ``in_concepts`` as :class:`Annotations` would read the
        parents' concepts in another layout than the one it is fed.

        The parents are concatenated by position, so this is checked once, here: the
        default aggregation feeds the concept parents in order, each member by member
        (to a module taking ``concepts``; to any other module, all parents, which is the
        same layout when every parent is a concept).

        NOTE: A module behind a custom ``aggregate`` is not checked, as its layout is the aggregate's.
        """
        if self.is_root:  # its modules are called with no inputs
            return
        labels = None  # the parents' layout: built only if some module declares names
        modules = {_TRUNK_KEY: self.trunk} if self.trunk is not None else self.parametrization
        for key, module in modules.items():
            custom = aggregate.get(key) if isinstance(aggregate, dict) else aggregate
            if custom is not None:
                continue
            while isinstance(module, nn.Sequential) and len(module):
                module = module[0]
            names = getattr(module, "in_concepts", None)
            if not isinstance(names, Annotations):
                continue
            if labels is None:  # one pass, a whole plate at a time
                labels, widths, only_concepts = [], [], True
                for p in self.parents:
                    if not isinstance(p, ConceptVariable):
                        only_concepts = False
                        continue
                    members = p.members if p.plate is p else [p.name]
                    labels += members
                    widths += [p.member_size] * len(members)
                labels = tuple(labels)
            if not (self._is_pyc(key) or only_concepts):
                continue
            if names.label_key != labels or list(names.cardinalities) != widths:
                built = list(zip(names.labels, names.cardinalities))
                fed = list(zip(labels, widths))
                i = _first_difference(built, fed)
                raise ValueError(
                    f"ParametricCPD({self.variable.name!r}): the module for {key!r} was built for "
                    f"(concept, cardinality) {_preview(built)}, but the parents feed {_preview(fed)}, in "
                    f"this order; they first differ at position {i}. Build the module with the parents' "
                    "annotations, in parent order, or give the parents the member names the module uses "
                    "(members=[...]).")

    @staticmethod
    def _instantiate_lazy(
        parametrization: Dict[str, nn.Module],
        variable: Variable,
        spec: DistributionSpec,
        parents: List[Variable],
        trunk: Optional[nn.Module] = None,
    ) -> Dict[str, nn.Module]:
        """Build any unbuilt :class:`LazyConstructor` entries into concrete modules.

        Returns ``parametrization`` unchanged when there is nothing to build —
        the common, eagerly-constructed case skips all the work below.

        A :class:`LazyConstructor` defers module creation until the input/output
        sizes are known; those sizes come from this CPD's variables:

        * ``in_concepts``   — summed size of the :class:`ConceptVariable` parents;
        * ``in_embeddings`` — summed size of the :class:`EmbeddingVariable` parents;
        * ``out_concepts``  — the *per-parameter* output size for the parameter
          this module produces (``spec.param_sizes[param]``), so e.g. a
          ``MultivariateNormal``'s ``scale_tril`` module is sized to its
          ``size * (size + 1) // 2`` Cholesky entries, not just ``size``.

        """
        from ...low.lazy import LazyConstructor

        def lazy_head(module):
            """The unbuilt ``LazyConstructor`` to size, or ``None`` if there is
            nothing to build: the entry itself, or a ``Sequential``'s first module."""
            if isinstance(module, nn.Sequential) and len(module):
                module = module[0]
            return module if isinstance(module, LazyConstructor) and module.module is None else None

        # Fast path: every module is already a concrete layer — nothing to build.
        if not any(lazy_head(m) for m in parametrization.values()):
            return parametrization

        if trunk is not None:
            trunk_out = getattr(trunk, "out_features", None)
            if trunk_out is None:
                raise ValueError(
                    f"ParametricCPD({variable.name!r}): a LazyConstructor behind a "
                    f"`trunk` is sized from the trunk's output, but "
                    f"{type(trunk).__name__} does not declare `out_features`. Set "
                    "that attribute on the trunk, or pass a concrete module."
                )
            # The heads see one untyped feature vector, not typed parents, so the
            # same width is offered under both names and the head's constructor
            # picks whichever it declares (``LazyConstructor.build`` also maps
            # ``in_embeddings`` onto a standard module's ``in_features``).
            in_concepts = in_embeddings = int(trunk_out)
        else:
            in_concepts = sum(p.size for p in parents if isinstance(p, ConceptVariable))
            in_embeddings = sum(p.size for p in parents if isinstance(p, EmbeddingVariable))

        resolved: Dict[str, nn.Module] = {}
        for pname, module in parametrization.items():
            lazy = lazy_head(module)
            if lazy is not None:
                # build() instantiates the layer and returns the concrete module.
                built = lazy.build(
                    out_concepts=spec.param_sizes[pname](variable.size),
                    in_concepts=in_concepts or None,
                    in_embeddings=in_embeddings or None,
                )
                if isinstance(module, nn.Sequential):
                    # Scale head: keep the Sequential (and its activation),
                    # swapping in the now-built first module.
                    module[0] = built
                else:
                    # Bare entry: replace it with the built layer.
                    module = built
            resolved[pname] = module
        return resolved

    @property
    def inputs(self) -> List[Variable]:
        """The aggregation inputs required by :class:`ParametricFactor` — for a
        directed CPD these are exactly its parents.

        A property rather than a copy, so it keeps tracking ``parents`` when
        :meth:`BayesianNetwork._validate_graph` rewrites that list to dedup it.
        """
        return self.parents

    @property
    def is_root(self) -> bool:
        return len(self.parents) == 0

    def forward(
        self,
        parent_values: Optional[Mapping[str, torch.Tensor]] = None,
        **layer_kwargs,
    ):
        """Compute the conditional distribution parameters by processing 
        the parent values through the nn.Module(s).

        ``parent_values`` maps the name of each parent, or of the plate that
        holds it, to its value. A root CPD takes none, and its modules are
        called with no arguments.

        NOTE: no activation is applied. Each module's output is used as the distribution
        parameter verbatim, so the module must already emit a value in the
        parameter's natural domain.

        Returns a ``Dict[str, Tensor]`` with one entry per parameter, in the
        canonical member layout ``(*leading, n_members, *member_shape)``,
        whatever the output shape of the module.
        """
        if self.is_root:
            # Root CPD: no parents expected.
            return {
                pname: self.variable.from_event(mod(), pname)
                for pname, mod in self.parametrization.items()
            }

        # Compose the Variable → Tensor dict for the parents (ordered by parent list).
        parent_variable_values = {
            p: self.resolve_value(p, parent_values) for p in self.parents
        }

        # Trunk path: aggregate and extract features once, 
        # then let each parameter's head map those features to its parameter.
        if self.trunk is not None:
            cat = self._aggregators[_TRUNK_KEY](parent_variable_values)
            if isinstance(cat, dict):
                features = self.trunk(**{**layer_kwargs, **cat})
            else:
                features = self.trunk(cat, **layer_kwargs)
            return {
                pname: self.variable.from_event(mod(features), pname)
                for pname, mod in self.parametrization.items()
            }

        # No trunk path: let each parameter's head aggregate and map the parents to its parameter.
        result = {}
        for pname, mod in self.parametrization.items():
            cat = self._aggregators[pname](parent_variable_values)
            if isinstance(cat, dict):
                out = mod(**{**layer_kwargs, **cat})
            else:
                out = mod(cat, **layer_kwargs)
            result[pname] = self.variable.from_event(out, pname)
        return result

    def root_params(
        self, leading: Union[int, torch.Size, Tuple[int, ...]]
    ) -> Dict[str, torch.Tensor]:
        """Root (parent-less) params broadcast over the leading dimensions.

        A root CPD's parametrization produces a single batch-less prior; this
        runs it and expands each parameter to ``(*leading, *param_shape)``.
        The expansion is a broadcast view, not a copy. The parameter of a prior
        with ``broadcast=False`` is returned without leading dimensions.
        """
        if isinstance(leading, int):
            leading = (leading,)
        leading = tuple(leading)
        return {
            key: value.expand(*leading, *value.shape)
            if getattr(self.parametrization[key], "broadcast", True)
            else value
            for key, value in self(parent_values={}).items()
        }

    # ---- unified factor-graph interface (see ParametricFactor) --------------
    @property
    def name(self) -> str:
        """The name of the child variable, under which a model registers this CPD."""
        return self.variable.name

    @property
    def scope(self) -> List[Variable]:
        """``[child, *parents]`` — the variables this CPD wires together."""
        return [self.variable, *self.parents]

    def log_potential(
        self,
        assignment: Mapping["Variable", torch.Tensor],
    ) -> torch.Tensor:
        """``log p(child | parents)`` evaluated at ``assignment``.

        Directed factors act as ordinary factor-graph factors: the child value
        is scored against the distribution built from its parents' values, all
        taken from ``assignment`` (keyed by ``Variable``).
        """
        # local imports: avoid an import cycle with the inference package
        from ..inference.utils import build_distribution

        # Create the Dict mapping variable names to their values.
        values: Dict[str, torch.Tensor] = {var.name: val for var, val in assignment.items()}
        # Get the child value from the assignment dict.
        child_value: Optional[torch.Tensor] = values.get(self.variable.name)
        if child_value is None:
            raise KeyError(
                f"ParametricCPD({self.variable.name!r}).log_potential: no value for "
                f"the child variable {self.variable.name!r} in the assignment."
            )

        # Get params given parent values, then build the distribution.
        params = self(parent_values=values)
        d = build_distribution(self, params)

        # Reshape the child value into the canonical member layout.
        child = self.variable.to_member(child_value)

        # Get the log-probability of the child value under the conditional distribution.
        return d.log_prob(child.to(next(iter(params.values())).dtype))

    # ---- member addressing (delegates to Variable) --------------------------
    def clamp_members(
        self, value: torch.Tensor, observed: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Clamp individually-observed members (delegates to
        :meth:`Variable.clamp_members`)."""
        return self.variable.clamp_members(value, observed)

