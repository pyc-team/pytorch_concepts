"""Deep Concept Reasoner (DCR).

A bipartite concept model that, for each sample, *generates* a fuzzy logic rule
over the concepts and then *executes* it on the concept truth degrees. Each
concept is assigned a role in the rule -- positive literal, negative literal, or
irrelevant -- decoded from that concept's embedding, so every prediction comes
with the rule that produced it.

DCR is the predecessor of the Concept-based Memory Reasoner (CMR). Where CMR
reads roles from a global, input-independent memory and selects one of several
rules per sample, DCR generates a single rule per sample directly from the
concept embeddings (no memory, no selector).

References:
    Barbiero et al. "Interpretable Neural-Symbolic Concept Reasoning", ICML 2023.
    https://arxiv.org/abs/2304.14068
"""
from typing import List, Optional, Union

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, OneHotCategorical

from .....annotations import Annotations
from .....distributions import Delta
from ...low.dense_layers import LinearEmbeddingEncoder
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.predictors.rule import (
    DeepConceptReasoningLayer,
    RolesFromEmbedding,
)
from ...low.semantic import CMRSemantic, Semantic
from ...low.sequential import Sequential
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ...mid.factors.cpd import ParametricCPD
from ...mid.graph.bayesian_network import BayesianNetwork
from ...mid.inference.base import BaseInference
from ...mid.inference.torch.deterministic import DeterministicInference
from ...mid.variable import EmbeddingVariable
from ..base.bipartite import BipartiteModel


class DeepConceptReasoner(BipartiteModel):
    """Deep Concept Reasoner.

    Root concepts are decoded from per-concept embeddings (produced from the
    latent representation). For every task, a per-sample fuzzy logic rule is
    decoded from those same embeddings and executed on the concept truth
    degrees to predict the task. Works as a pure PyTorch module by default, or
    as a Lightning module when ``lightning=True``.

    Args:
        input_size (int or tuple): Shape of the raw input, before the backbone if any.
        annotations (Annotations): Concept annotations. Concepts and tasks must be
            binary scalars.
        task_names (Union[List[str], str]): Names of the task variables (a subset of the
            annotation labels).
        embedding_size (int, optional): Width of each per-concept embedding. Defaults
            to ``8``.
        hidden_layers (int, optional): Number of hidden layers in the role decoder
            (``0`` for a linear decoder). Defaults to ``1``.
        hard_at_eval (bool, optional): If True, roles become one-hot (argmax) at eval,
            yielding crisp rules. Defaults to ``True``.
        semantic (Semantic, optional): Fuzzy semantic used to evaluate rules. Defaults
            to :class:`CMRSemantic`.
        inference, inference_kwargs, train_inference, train_inference_kwargs: Inference
            engine configuration (see :class:`ConceptBottleneckModel`).
        lightning (bool, optional): If True, adds Lightning training capabilities.
            Defaults to ``False``.
        plate (bool or None, optional): ``None`` and ``True`` group the concepts of the
            same type and cardinality into a single variable, called a plate, and the
            tasks likewise. ``False`` uses one individual variable per concept. Defaults
            to ``None``.
        **kwargs: Forwarded to :class:`BaseModel` (e.g. ``backbone``, ``latent_size``,
            and the Lightning training arguments).

    References:
        Barbiero et al. "Interpretable Neural-Symbolic Concept Reasoning", ICML
        2023. https://arxiv.org/abs/2304.14068
    """

    supported_concept_types = frozenset({"binary"})
    param_for_discrete_var = "probs"
    variable_distributions = {"binary": Bernoulli}
    variable_dist_kwargs = dict(DEFAULT_DIST_KWARGS)

    def __init__(
        self,
        input_size: int,
        annotations: Annotations,
        task_names: Union[List[str], str],
        embedding_size: int = 8,
        hidden_layers: int = 1,
        hard_at_eval: bool = True,
        semantic: Optional[Semantic] = None,
        inference: Optional[BaseInference] = DeterministicInference,
        inference_kwargs: Optional[dict] = None,
        train_inference: Optional[BaseInference] = None,
        train_inference_kwargs: Optional[dict] = None,
        lightning: bool = False,
        plate: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(
            input_size=input_size,
            annotations=annotations,
            task_names=task_names,
            lightning=lightning,
            plate=plate,
            **kwargs,
        )
        if any(
            self.concept_annotations.concept(n).cardinality != 1
            for n in self.intermediate_concept_names
        ):
            raise ValueError(
                "DeepConceptReasoner requires binary scalar concepts."
            )
        if hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative.")

        self.embedding_size = embedding_size
        self.hidden_layers = hidden_layers
        self.hard_at_eval = hard_at_eval
        self.semantic = semantic if semantic is not None else CMRSemantic()
        self.pgm = self._build_model()
        self.setup_inference(
            inference,
            inference_kwargs,
            train_inference,
            train_inference_kwargs,
        )

    def _build_model(self) -> BayesianNetwork:
        """Assemble the DCR Bayesian network.

        ``input -> latent -> embeddings -> {concepts, rule_roles} -> tasks``.
        Concepts and their embeddings share the plate grouping (binary scalars
        collapse to a single plate), so ``embeddings`` holds one matrix of shape
        ``(n_concepts, embedding_size)`` per sample. The roles are decoded from
        that matrix per sample; the task head executes the rule on the concept
        truth degrees.
        """
        input_var, latent_var, input_cpd, latent_cpd = self._input_latent_block()

        concepts = self.build_concept_variables(
            self.intermediate_concept_names, plate_name="concepts"
        )
        embeddings = self.build_concept_embedding_variables(
            self.intermediate_concept_names,
            self.embedding_size,
            plate_name="embeddings",
        )
        if len(embeddings) != 1:
            raise ValueError(
                "DeepConceptReasoner requires a single concept-embedding plate "
                "(binary scalar concepts)."
            )
        embedding_var = embeddings[0]
        n_concepts = sum(c.size for c in concepts)

        tasks = self.build_concept_variables(self.task_names, plate_name="tasks")
        if len(tasks) != 1:
            raise ValueError(
                "DeepConceptReasoner requires homogeneous binary task variables."
            )
        task_var = tasks[0]
        n_tasks = task_var.size

        # latent -> embeddings: one batched encoder producing the
        # (n_concepts, embedding_size) matrix.
        emb_encoders = ParametricCPD(
            variable=embeddings,
            distribution=Delta,
            parents=[latent_var],
            parametrization=[
                {"value": LinearEmbeddingEncoder(
                    in_features=self.latent_size,
                    out_features=self.embedding_size,
                    n_embeddings=e.shape[0],
                )}
                for e in embeddings
            ],
        )

        # embeddings -> concepts: one score per concept embedding.
        c_encoders = [
            self.concept_cpd(
                cvar,
                parents=[evar],
                first=Sequential(
                    LinearEmbeddingToConcept(
                        in_embeddings=self.embedding_size,
                        out_concepts=1,
                    ),
                    nn.Flatten(start_dim=-2),
                ),
                second="copy",
            )
            for cvar, evar in zip(concepts, embeddings)
        ]

        # embeddings -> rule_roles: per-sample 3-way roles for every task/concept.
        roles = EmbeddingVariable(
            "rule_roles",
            type="categorical",
            shape=(n_tasks, n_concepts, 3),
        )
        roles_cpd = ParametricCPD(
            roles,
            distribution=OneHotCategorical,
            parents=[embedding_var],
            parametrization={
                "probs": RolesFromEmbedding(
                    n_tasks=n_tasks,
                    n_concepts=n_concepts,
                    embedding_size=self.embedding_size,
                    hidden_layers=self.hidden_layers,
                    hard_at_eval=self.hard_at_eval,
                )
            },
        )

        # concepts + rule_roles -> tasks: execute the rule on concept truths.
        # DeepConceptReasoningLayer.forward(concepts, roles) is not the PyC
        # concepts/embeddings convention, so the CPD passes the raw parent dict
        # (keyed by Variable) and this aggregate maps it to the forward kwargs.
        def aggregate_rule_inputs(inputs):
            return {
                "concepts": torch.cat([inputs[c] for c in concepts], dim=-1),
                "roles": inputs[roles],
            }

        task_cpd = self.concept_cpd(
            task_var,
            parents=[*concepts, roles],
            first=DeepConceptReasoningLayer(semantic=self.semantic),
            # DeepConceptReasoningLayer already computes probabilities.
            activate=False,
            aggregate=aggregate_rule_inputs,
        )

        return BayesianNetwork(
            variables=[
                input_var,
                latent_var,
                *embeddings,
                *concepts,
                roles,
                task_var,
            ],
            factors=[
                input_cpd,
                latent_cpd,
                *emb_encoders,
                *c_encoders,
                roles_cpd,
                task_cpd,
            ],
        )
