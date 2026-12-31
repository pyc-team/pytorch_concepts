"""Concept Bottleneck Model (CBM).

A bipartite model where the input is mapped to a set of concepts and the tasks
are predicted from those concepts (Koh et al., ICML 2020): a linear encoder maps
the latent representation to the concepts, and a linear predictor maps the
concepts to the tasks.

References:
    Koh et al. "Concept Bottleneck Models", ICML 2020. https://proceedings.mlr.press/v119/koh20a.html
"""
from typing import List, Optional, Union

import torch

from torch.distributions import Bernoulli, OneHotCategorical, Normal

from .....annotations import Annotations
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.lazy import LazyConstructor
from ...low.predictors.linear import LinearConceptToConcept
from ...mid.inference.base import BaseInference
from ...mid.inference.torch.deterministic import DeterministicInference
from ...mid.graph.bayesian_network import BayesianNetwork
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ..base.bipartite import BipartiteModel


class ConceptBottleneckModel(BipartiteModel):
    """Concept Bottleneck Model.

    Linear ``latent → concepts → tasks`` bottleneck with no concept embeddings.
    Works as a pure PyTorch module by default, or as a Lightning module when
    ``lightning=True``.

    Args:
        input_size (int or tuple): Shape of the raw input, before the backbone if any.
        annotations (Annotations): Concept annotations (labels, cardinalities, types).
        task_names (Union[List[str], str]): Names of the task variables (a subset of the
            annotation labels).
        inference (BaseInference, optional): Evaluation inference engine class. Defaults
            to ``DeterministicInference``.
        inference_kwargs (dict, optional): Keyword arguments forwarded to the evaluation
            inference engine.
        train_inference (BaseInference, optional): Training inference engine class
            (defaults to ``inference``).
        train_inference_kwargs (dict, optional): Keyword arguments forwarded to the
            training inference engine. They do not default to ``inference_kwargs``.
        lightning (bool, optional): If True, adds Lightning training capabilities.
            Defaults to ``False``.
        plate (bool or None, optional): ``None`` and ``True`` group the concepts of the
            same type and cardinality into a single variable, called a plate, and the
            tasks likewise. ``False`` uses one individual variable per concept. Defaults
            to ``None``.
        **kwargs: Forwarded to :class:`BaseModel` (e.g. ``backbone``, ``latent_size``,
            and the Lightning training arguments).
    """

    supported_concept_types = frozenset({"binary", "categorical", "continuous"})
    param_for_discrete_var = "logits"

    # Default distribution family of each concept type.
    variable_distributions = {
        'binary': Bernoulli,
        'categorical': OneHotCategorical,
        'continuous': Normal,
    }
    variable_dist_kwargs = dict(DEFAULT_DIST_KWARGS)

    def __init__(
        self,
        input_size: int,
        annotations: Annotations,
        task_names: Union[List[str], str],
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
        self.pgm = self._build_model()

        # once self.pgm is built, we can set up the inference engines (train and eval)
        self.setup_inference(
            inference,
            inference_kwargs,
            train_inference,
            train_inference_kwargs,
        )

    def _build_model(self) -> BayesianNetwork:
        """Assemble the CBM Bayesian network: ``input → latent → concepts → tasks``.

        The backbone runs as the ``latent | input`` CPD; a linear encoder maps
        ``latent`` to the concepts and a linear predictor maps the concepts to the
        tasks. :meth:`concept_cpd` builds one CPD per concept variable, with the
        distribution family of its type.
        """
        input_var, latent_var, input_cpd, latent_cpd = self._input_latent_block()

        concepts = self.build_concept_variables(self.intermediate_concept_names, plate_name="concepts")
        tasks = self.build_concept_variables(self.task_names, plate_name="tasks")

        # latent → concepts: one encoder per concept variable (per group).
        encoders = [
            self.concept_cpd(
                c,
                parents=[latent_var],
                first=LazyConstructor(LinearEmbeddingToConcept), # parameterization for the first parameter
                second=LazyConstructor(LinearEmbeddingToConcept), # parameterization for the second parameter
                # nn.Softplus() or TrilActivation will be
                # attached automatically to the second head for continuous variables.
            )
            for c in concepts
        ]
        # concepts → tasks: every concept group is a parent of every task. The predictors get
        # the parents' annotations, so their weights read by concept name (named_weight).
        parents = self.concept_annotations.subset([m for c in concepts for m in c.members])
        predictors = [
            self.concept_cpd(
                t,
                parents=concepts,
                first=LazyConstructor(LinearConceptToConcept, in_concepts=parents),
                second=LazyConstructor(LinearConceptToConcept, in_concepts=parents),
            )
            for t in tasks
        ]

        return BayesianNetwork(
            variables=[input_var, latent_var, *concepts, *tasks],
            factors=[input_cpd, latent_cpd, *encoders, *predictors],
        )
