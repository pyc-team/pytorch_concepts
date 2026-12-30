"""Homogeneous graph models, built from an arbitrary concept graph.

``HomogenGraphModel`` is the abstract base that turns a concept *graph* (a DAG)
into a :class:`~torch_concepts.nn.BayesianNetwork`. It is *homogeneous* in the
sense that all nodes of a kind use the same type of layer: an *encoder* for the
root concepts, and a *predictor* for the internal concepts, which are predicted
from their parents. Concrete graph models (e.g. the C2BM and the graph CBM) choose
these layers by implementing :meth:`~HomogenGraphModel.build_encoder` and
:meth:`~HomogenGraphModel.build_predictor`.

Two class-level switches control concept embeddings (Concept Embedding Model
style):

* ``source_embeddings``: root concepts are decoded from a per-concept embedding
  (produced from the latent) rather than directly from the latent.
* ``internal_embeddings``: each internal concept has its *own* embedding,
  produced from the latent and given to the predictor with the parent concepts.

The distribution family of each concept follows from its type (see
:attr:`~torch_concepts.nn.BaseModel.variable_distributions`). The encoders and
predictors output raw scores, the ``logits`` of a discrete concept by default.
"""
from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn

from .....annotations import Annotations
from .....distributions import Delta
from ...low.dense_layers import LinearEmbeddingEncoder
from ...low.sequential import Sequential
from ..base.graph import DirectedGraphModel
from ...mid.variable import EmbeddingVariable
from ...mid.factors.cpd import ParametricCPD
from ...mid.graph.bayesian_network import BayesianNetwork


class HomogenGraphModel(DirectedGraphModel, ABC):
    """Abstract directed model that assembles a homogeneous Bayesian network.

    Subclasses implement :meth:`build_encoder` and :meth:`build_predictor` and,
    optionally, set the embedding switches and :attr:`embedding_size`. Their
    ``__init__`` builds ``self.pgm`` with :meth:`_build_model` and then calls
    :meth:`setup_inference`.

    Every concept is an individual variable, since each node of a general DAG has
    its own parents. ``plate=True`` raises a ``ValueError``.
    """

    #: Root concepts are decoded from a per-concept embedding (not the raw latent).
    source_embeddings: bool = False
    #: Internal concepts get their own embedding consumed by the predictor.
    internal_embeddings: bool = False
    #: Per-concept embedding width (set by subclasses that use embeddings).
    embedding_size: Optional[int] = None

    def __init__(self, *args, plate: bool = False, **kwargs):
        if plate:
            raise ValueError(
                f"{type(self).__name__} supports only plate=False."
            )
        super().__init__(*args, plate=False, **kwargs)

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------
    @abstractmethod
    def build_encoder(
        self, 
        in_embeddings: int, 
        out_concepts: int
    ) -> nn.Module:
        """Build the layer encoding a root concept from its latent/embedding.

        ``in_embeddings`` is the latent size when ``source_embeddings`` is False,
        otherwise the per-concept ``embedding_size`` (with ``out_concepts=1``: one
        score per state embedding).
        """

    @abstractmethod
    def build_predictor(
        self,
        in_concepts: Annotations,
        in_embeddings: Optional[int],
        out_concepts: Optional[int],
    ) -> nn.Module:
        """Build the layer predicting an internal concept from its parents.

        ``in_concepts`` is the annotation of the parent concepts (so layers that
        need cardinalities/types can read them). ``in_embeddings`` is the embedding
        width when the predictor consumes embeddings, else ``None``.
        """

    def build_embedding_encoder(self, n_embeddings: int) -> nn.Module:
        """Build the latent → embeddings layer (``n_embeddings`` of ``embedding_size``)."""
        return LinearEmbeddingEncoder(
            in_features=self.latent_size,
            out_features=self.embedding_size,
            n_embeddings=n_embeddings,
        )

    # ------------------------------------------------------------------
    # Building path
    # ------------------------------------------------------------------
    def _build_model(self) -> BayesianNetwork:
        """Build one concept variable per node, wired along the DAG via the hooks.

        Root concepts are encoded from the latent (or a per-concept embedding when
        ``source_embeddings``); internal concepts are predicted from their parents
        (and from their own embedding when ``internal_embeddings``).
        """
        axis = self.concept_annotations

        input_var, latent_var, input_cpd, latent_cpd = self._input_latent_block()
        variables = [input_var, latent_var]
        factors = [input_cpd, latent_cpd]

        # Aggregate parents for an embedding-conditioned predictor: parent
        # activations concatenated on the feature axis, embedding stacked on dim 1.
        def mix_parents(concepts, embeddings):
            return {
                "concepts": torch.cat(list(concepts.values()), dim=-1),
                "embeddings": torch.cat(list(embeddings.values()), dim=1),
            }

        concept_vars = {}  # name -> ConceptVariable (topological order: parents exist first)
        for name in self.graph_order:
            concept = axis.concept(name)
            parents = list(self.graph.get_predecessors(name))
            is_root = not parents
            concept_var = self._make_concept_variable(name)

            # Optional per-concept embedding (produced from the latent).
            embedding = None
            if self.source_embeddings if is_root else self.internal_embeddings:
                embedding = EmbeddingVariable(
                    f"{name}__embedding", 
                    shape=(concept.cardinality, self.embedding_size),
                )
                factors.append(ParametricCPD(
                    variable=embedding,
                    distribution=Delta,
                    parents=[latent_var],
                    parametrization={"value": self.build_embedding_encoder(concept.cardinality)},
                ))
                variables.append(embedding)

            if is_root and embedding is not None:
                concept_cpd = self.concept_cpd(
                    concept_var,
                    parents=[embedding],
                    # Decode one score per state embedding -> (batch, card).
                    first=Sequential(
                        self.build_encoder(
                            in_embeddings=self.embedding_size,
                            out_concepts=1,
                        ),
                        nn.Flatten(start_dim=1),
                    ),
                    second="copy",
                )
            elif is_root:
                concept_cpd = self.concept_cpd(
                    concept_var,
                    parents=[latent_var],
                    first=self.build_encoder(
                        in_embeddings=self.latent_size,
                        out_concepts=concept.cardinality
                    ),
                    second="copy",
                )
            else:
                parent_vars = [concept_vars[p] for p in parents]
                concept_cpd = self.concept_cpd(
                    concept_var,
                    parents=[*parent_vars, embedding] if embedding is not None else parent_vars,
                    first=self.build_predictor(
                        in_concepts=axis.subset(parents),
                        in_embeddings=self.embedding_size if embedding is not None else None,
                        out_concepts=concept.cardinality,
                    ),
                    second="copy",
                    aggregate=mix_parents if embedding is not None else None,
                )

            concept_vars[name] = concept_var
            variables += [concept_var]
            factors += [concept_cpd]

        return BayesianNetwork(variables=variables, factors=factors)
