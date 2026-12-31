"""Graph-aware base classes for concept models.

This module contains the base classes that store the
:class:`~torch_concepts.ConceptGraph` of a model, its topological ordering, and the
split between root concepts (encoded from the input) and internal concepts
(predicted from their parents).

The hierarchy is::

    BaseModel
    └── GraphModel (abstract)                # stores the graph and its topology
        ├── DirectedGraphModel (abstract)    # graph is a DAG -> Bayesian network
        └── UndirectedGraphModel (abstract)  # placeholder, not implemented

These classes do not build the Bayesian network. For a model over an arbitrary
DAG, :mod:`torch_concepts.nn.modules.high.base.homogen` builds it from the graph.
"""
import copy
from abc import ABC
from typing import List, Optional

import torch.nn as nn

from .....concept_graph import ConceptGraph
from .....distributions import Delta
from ...low.priors import LearnablePrior
from ...low.sequential import Sequential
from ...mid.activations import DefaultActivation
from ...mid.distributions import spec_for
from ...mid.factors.cpd import ParametricCPD
from ...mid.variable import EmbeddingVariable
from .model import BaseModel


class GraphModel(BaseModel, ABC):
    """Abstract base for concept models backed by an explicit concept graph.

    Stores the graph and derives a topological ordering of the nodes, the set of
    *root* nodes (no parents, encoded from the input) and the set of *internal*
    nodes (predicted from their parents). Subclasses turn this structure into a
    concrete probabilistic model.

    A subclass that derives its graph from other arguments overrides
    :meth:`_resolve_graph`. For example, the bipartite models build it from
    ``task_names`` and ignore ``graph``.

    Args:
        graph (ConceptGraph, optional): Graph over the concepts. Its node names must be
            the annotation labels, in the same order. Required unless the subclass
            derives its own graph.
        *args: Forwarded to :class:`BaseModel`.
        **kwargs: Forwarded to :class:`BaseModel`.

    Attributes:
        graph (ConceptGraph): The concept dependency graph (a DAG for the directed
            branch).
        graph_order (List[str]): Node names in topological order.
        root_nodes (List[str]): Nodes with no parents (encoded directly from the input).
        internal_nodes (List[str]): Nodes with at least one parent (predicted from other
            concepts).
    """

    def __init__(self, *args, graph: Optional[ConceptGraph] = None, **kwargs):
        super().__init__(*args, **kwargs)
        # The graph a subclass was *given* (may be None for models that derive it).
        self._given_graph = graph
        self.graph: Optional[ConceptGraph] = None
        self.graph_order: List[str] = []
        self.root_nodes: List[str] = []
        self.internal_nodes: List[str] = []
        # Resolve and store the graph immediately: concept_names and task_names
        # are already set by the cooperative super().__init__() chain above.
        self._set_graph(self._resolve_graph())

    # ------------------------------------------------------------------
    # Graph resolution + topology
    # ------------------------------------------------------------------
    def _resolve_graph(self) -> ConceptGraph:
        """Return the concept graph for this model.

        Default: the explicit graph passed at construction. Subclasses that
        derive their graph (e.g. bipartite models) override this.
        """
        if self._given_graph is None:
            raise ValueError(
                f"{type(self).__name__} requires a `graph` (a ConceptGraph). "
                "Pass one explicitly or use a subclass that derives it."
            )
        return self._given_graph

    def _set_graph(self, graph: ConceptGraph) -> None:
        """Store ``graph`` and compute the topological structure from it."""
        self._validate_graph(graph)
        self.graph = graph
        self.graph_order = list(graph.topological_sort())
        self.root_nodes = [n for n in graph.get_root_nodes()]
        self.internal_nodes = [n for n in self.graph_order if n not in self.root_nodes]

    def _validate_graph(self, graph: ConceptGraph) -> None:
        """Validate the graph against this model's assumptions.

        The base class checks that the node names are the annotation labels, in
        the same order.
        The directed branch additionally enforces acyclicity.
        """
        assert list(graph.node_names) == list(self.concept_names), (
            "ConceptGraph node names must match the concept annotation labels.\n"
            f"  graph: {list(graph.node_names)}\n"
            f"  annotations: {list(self.concept_names)}"
        )


class DirectedGraphModel(GraphModel, ABC):
    """Abstract base for *directed* graph models (Bayesian networks).

    The concept graph must be a DAG. Edges encode parent → child conditional
    dependencies, and the probabilistic model is a
    :class:`~torch_concepts.nn.BayesianNetwork`.

    Concrete models build ``self.pgm`` in their own ``__init__`` (via a
    ``_build_model`` method) and then call :meth:`setup_inference`.
    """

    def _validate_graph(self, graph: ConceptGraph) -> None:
        super()._validate_graph(graph)
        assert graph.is_directed_acyclic(), (
            "DirectedGraphModel requires a directed acyclic graph (DAG)."
        )
    
    #: Distribution parameter that the CPDs of discrete concepts output:
    #: ``"logits"`` (default) or ``"probs"``.
    param_for_discrete_var: str = "logits"

    def _input_latent_block(self):
        """Raw input → latent block shared by every directed model.

        Returns ``(input_var, latent_var, input_cpd, latent_cpd)``: the raw
        ``input`` enters the PGM as evidence and the backbone runs *inside* the
        PGM as the ``latent | input`` CPD.
        """
        input_var = EmbeddingVariable("input", shape=self.input_size)
        latent_var = EmbeddingVariable("latent", size=self.latent_size)
        input_cpd = ParametricCPD(
            input_var,
            Delta,
            parents=[],
            parametrization=LearnablePrior(input_var.shape),
        )
        latent_cpd = ParametricCPD(
            latent_var,
            Delta,
            parents=[input_var],
            parametrization=self.backbone,
        )
        return input_var, latent_var, input_cpd, latent_cpd

    def _flexible_parametrization(
        self, variable, distribution, first, second=None, activate=True
    ):
        """The parametrization dict of :meth:`concept_cpd`, for ``distribution``.

        See :meth:`concept_cpd` for ``first``, ``second`` and ``activate``.
        """
        param_sizes = spec_for(distribution).param_sizes  # {param_name: size function}
        names = set(param_sizes)

        if names == {"value"}:
            return {"value": self._activate(variable, "value", first, activate)}
        if names == {"probs", "logits"}:
            param = self.param_for_discrete_var
            return {param: self._activate(variable, param, first, activate)}
        if "loc" in names:
            # Normal, MultivariateNormal, etc., with a location and a scale parameter
            scale_param = (names - {"loc"}).pop() # either ``scale`` or ``scale_tril``
            if second == "copy":
                # Same width as `loc` for every family a model declares, so a copy
                # fits. A MultivariateNormal's wider `scale_tril` needs its own head.
                second = copy.deepcopy(first)
            if second is None:
                raise ValueError(
                    f"_flexible_parametrization: {variable.name!r} "
                    f"({distribution.__name__}) needs a {scale_param!r} head of "
                    f"{param_sizes[scale_param](variable.size)} outputs. Pass `second` "
                    "— a raw layer, a LazyConstructor for it, or 'copy' to copy "
                    "`first`. "
                    "Anything it shares with `first` belongs in the CPD's `trunk`, "
                    "which runs once for both."
                )
            return {
                "loc": self._activate(variable, "loc", first, activate),
                scale_param: self._activate(variable, scale_param, second, activate),
            }
        raise ValueError(
            f"_flexible_parametrization: unsupported distribution "
            f"{distribution.__name__} for variable {variable.name!r}."
        )

    def concept_cpd(
        self, variable, parents, first, second=None, activate=True, **kwargs
    ) -> ParametricCPD:
        """Build the CPD of a concept or task variable, in the family its type gets.

        The family comes from :attr:`variable_distributions` and its keyword
        arguments from :attr:`variable_dist_kwargs`, so a user can change it
        (e.g. ``variable_distributions={'binary': RelaxedBernoulli}``) without
        touching the model. The heads become the parameters that family needs:

        - a discrete family: ``first`` gives ``param_for_discrete_var``
          (``logits``, or ``probs``);
        - ``Delta``: ``first`` gives ``value``;
        - ``Normal`` / ``MultivariateNormal``: ``first`` gives ``loc`` and
          ``second`` gives ``scale`` / ``scale_tril``.

        For a CPD whose family is fixed, such as a VAE's guide or decoder, use
        :class:`~torch_concepts.nn.ParametricCPD` directly.

        Args:
            variable (Variable): The variable the CPD describes.
            parents (list of Variable): Its parents.
            first (nn.Module): Raw head of the family's main parameter. An
                unbuilt :class:`~torch_concepts.nn.LazyConstructor` is sized from
                the parents and the family.
            second (nn.Module or str, optional): Raw scale head, needed by the
                continuous families and ignored by the others: a layer, a
                ``LazyConstructor``, or ``'copy'`` for a copy of ``first``. A copy
                of a built layer is as wide as ``loc``, too narrow for a
                ``scale_tril``.
            activate (bool): Follow each head with its parameter's activation
                (a sigmoid or softmax for ``probs``, a softplus for ``scale``;
                none for ``logits``, ``loc`` or ``value``). Set ``False`` for a
                head that already outputs a valid value.
            **kwargs: Further :class:`~torch_concepts.nn.ParametricCPD`
                arguments, such as ``trunk`` or ``aggregate``.

        Returns:
            ParametricCPD: The CPD of ``variable``.

        Raises:
            ValueError: If the family has a scale and ``second`` is not given.
        """
        family = self.variable_distributions[variable.type]
        return ParametricCPD(
            variable,
            family,
            self._flexible_parametrization(variable, family, first, second, activate),
            parents=parents,
            dist_kwargs=self.variable_dist_kwargs.get(family),
            **kwargs,
        )

    def _activate(self, variable, param, head, activate=True) -> nn.Module:
        """Compose ``head`` with :class:`~torch_concepts.nn.DefaultActivation` for ``param``.

        ``head`` is returned unchanged when ``activate`` is False, or when
        ``param`` is unconstrained (``logits``, ``loc``, a Delta's ``value``).

        ``head`` may be an unbuilt :class:`~torch_concepts.nn.LazyConstructor`,
        sized by the CPD once the parents are known (see
        :meth:`ParametricCPD._instantiate_lazy`).
        """
        if not activate:
            return head
        activation = DefaultActivation(variable, param)
        if isinstance(activation.activation, nn.Identity):
            return head
        return Sequential(head, activation)

class UndirectedGraphModel(GraphModel, ABC):
    """Placeholder for *undirected* graph models (Markov random fields).

    Reserved for future use. No concrete model extends this class.
    """

    def _build_probabilistic_model(self):  # pragma: no cover - not implemented
        raise NotImplementedError(
            "Undirected graph models (Markov random fields) are "
            "reserved for future use and are not implemented yet."
        )
