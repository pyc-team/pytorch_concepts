"""Bipartite-graph mixin and abstract base for concept→task models.

A *bipartite* concept model splits its variables into two layers, concepts and
tasks, with edges only from concepts to tasks (no concept→concept edges). This
module provides:

* :class:`BipartiteMixin`, which derives the bipartite :class:`ConceptGraph` from a
  list of ``task_names`` (the rest of the annotation labels become the concept
  layer);
* :class:`BipartiteModel`, the abstract parent of the bipartite models (CBM, CEM,
  CMR). It builds the bipartite graph, and each concrete model builds its own
  probabilistic model.
"""
from abc import ABC
from typing import List, Union

import torch

from .....concept_graph import ConceptGraph
from .....utils import ensure_list
from .graph import DirectedGraphModel


class BipartiteMixin:
    """Mixin that derives a bipartite concept→task graph from ``task_names``.

    Consumes a ``task_names`` keyword at construction, stores it, and overrides
    :meth:`_resolve_graph` to build the adjacency where every concept points to
    every task and tasks have no outgoing edges. Mix this in *before* a
    :class:`~torch_concepts.nn.modules.high.base.graph.GraphModel` subclass so
    its ``_resolve_graph`` takes precedence in the MRO.
    """

    def __init__(self, *args, task_names: Union[List[str], str], **kwargs):
        self.task_names: List[str] = ensure_list(task_names)
        super().__init__(*args, **kwargs)

    @property
    def intermediate_concept_names(self) -> List[str]:
        """Concept (non-task) labels, in annotation order."""
        return [c for c in self.concept_names if c not in self.task_names]

    def _resolve_graph(self) -> ConceptGraph:
        """Build the bipartite graph: every concept points to every task."""
        labels = list(self.concept_names)
        missing = [t for t in self.task_names if t not in labels]
        assert not missing, (
            f"All task_names must be annotation labels; {missing} are not in {labels}."
        )
        task_set = set(self.task_names)
        concept_idx = [i for i, name in enumerate(labels) if name not in task_set]
        task_idx = [i for i, name in enumerate(labels) if name in task_set]

        source = torch.repeat_interleave(torch.tensor(concept_idx), len(task_idx))
        target = torch.tensor(task_idx).repeat(len(concept_idx))
        edge_index = torch.stack([source, target])
        edge_weight = torch.ones(edge_index.shape[1])

        return ConceptGraph.from_sparse(
            edge_index,
            edge_weight,
            n_nodes=len(labels),
            node_names=labels,
        )


class BipartiteModel(BipartiteMixin, DirectedGraphModel, ABC):
    """Abstract base for bipartite concept→task models (parent of CBM, CEM and CMR).

    A :class:`DirectedGraphModel` whose concept→task graph is derived from
    ``task_names`` by :class:`BipartiteMixin`. Concrete subclasses build ``self.pgm``
    in their ``__init__`` and then call :meth:`setup_inference`.
    """
