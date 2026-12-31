"""Concept-based Memory Reasoner (CMR)."""
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Bernoulli, OneHotCategorical

from .....annotations import Annotations
from ...low.dense_layers import MLP
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.predictors.rule import (
    RuleConceptEmbeddingToConcept,
    RuleMemory,
)
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ...mid.factors.cpd import ParametricCPD
from ...mid.graph.bayesian_network import BayesianNetwork
from ...mid.inference.base import BaseInference
from ...mid.inference.torch.deterministic import DeterministicInference
from ...mid.variable import EmbeddingVariable
from ...loss import PyCLoss, _concepts, _plain
from ...outputs import InferenceOutput
from ..base.bipartite import BipartiteModel


class CMRTaskLoss(PyCLoss):
    """The label-switched task loss used by :class:`ConceptMemoryReasoner`.

    Negative labels are scored using the ordinary rule prediction, while
    positive labels are scored using the reconstruction-aware prediction.
    """

    def __init__(self, task_names):
        super().__init__()
        self.task_names = list(task_names)

    def forward(
        self,
        input: InferenceOutput,
        target,
        model: nn.Module = None,
    ) -> torch.Tensor:
        if input.probs is None:
            raise ValueError("CMRTaskLoss requires probability outputs.")
        if "tasks_with_rec" not in input.probs.annotations.label_to_index:
            raise ValueError(
                "CMRTaskLoss requires input.probs[\"tasks_with_rec\"]."
            )

        task_pred = _plain(input.probs[self.task_names])
        rec_pred = _plain(input.probs["tasks_with_rec"]).to(task_pred.dtype)
        task_target = _plain(_concepts(target)[self.task_names]).to(task_pred.dtype)
        if task_pred.shape != rec_pred.shape or task_pred.shape != task_target.shape:
            raise ValueError(
                "CMR task predictions and targets must have identical shapes."
            )

        normal_bce = F.binary_cross_entropy(
            task_pred, task_target, reduction="none"
        )
        rec_bce = F.binary_cross_entropy(
            rec_pred, task_target, reduction="none"
        )
        switched = (
            (1.0 - task_target) * normal_bce
            + task_target * rec_bce
        )
        return switched.mean()


class ConceptMemoryReasoner(BipartiteModel):
    """A concept-based model with learned rules and instance-wise selection.

    Each task has a set of learned logic rules over the concepts. A rule gives each
    concept a role: positive literal, negative literal, or irrelevant. The task
    prediction averages the outcomes of the rules, weighted by a selector that
    depends on the input. Besides the concepts and the tasks, the model has three
    variables that can be queried:

    - ``rule_selector``: for each task, the logits of a categorical distribution
      over its rules, predicted from the latent representation;
    - ``rule_roles``: for each rule, the probabilities of the three roles of every
      concept, decoded from a learned memory;
    - ``tasks_with_rec``: a second task prediction, where each rule is also weighted
      by how well it reconstructs the concepts. :class:`CMRTaskLoss` uses it during
      training.

    Unlike the other models, CMR reports its concepts and tasks as ``probs``.

    Args:
        input_size: Shape of the raw input, before the backbone if any.
        annotations: Dataset annotations containing binary concepts and tasks.
        task_names: Name or names of the task labels.
        n_rules: Number of rules stored per task.
        memory_latent_size: Size of each learned task-rule memory embedding.
        memory_decoder_hidden_layers: Number of hidden decoder layers in
            ``RuleMemory``.
        selector_hidden_layers: Number of hidden layers in the rule selector.
        reset_selector_every_n_epochs: If set, reinitialize the rule selector
            before every Nth training epoch, excluding epoch zero.
        rec_weight: Non-negative exponent applied to each rule reconstruction
            probability in ``tasks_with_rec``.
        hard_roles_at_eval: If true, use the argmax one-hot role assignment in
            evaluation mode.
        inference: Evaluation inference engine class.
        inference_kwargs: Keyword arguments of the evaluation engine.
        train_inference: Training inference engine class. Defaults to
            ``inference``.
        train_inference_kwargs: Keyword arguments of the training engine.
        lightning: If true, add Lightning training capabilities.
        plate: ``None`` and ``True`` group the concepts into a single variable,
            called a plate, and the tasks likewise. ``False`` uses one variable per
            concept and supports a single task only.
        **kwargs: Forwarded to :class:`BaseModel` (e.g. ``backbone``,
            ``latent_size``, and the Lightning training arguments).

    References:
        Debot et al. "Interpretable Concept-Based Memory Reasoning", NeurIPS 2024.
        https://arxiv.org/abs/2407.15527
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
        n_rules: int = 10,
        memory_latent_size: int = 100,
        memory_decoder_hidden_layers: int = 1,
        selector_hidden_layers: int = 1,
        reset_selector_every_n_epochs: Optional[int] = None,
        rec_weight: float = 0.1,
        hard_roles_at_eval: bool = True,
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
                "ConceptMemoryReasoner requires binary scalar concepts."
            )
        if n_rules <= 0:
            raise ValueError("n_rules must be positive.")
        if memory_decoder_hidden_layers < 0:
            raise ValueError(
                "memory_decoder_hidden_layers must be non-negative."
            )
        if selector_hidden_layers < 0:
            raise ValueError("selector_hidden_layers must be non-negative.")
        if (
            reset_selector_every_n_epochs is not None
            and (
                not isinstance(reset_selector_every_n_epochs, int)
                or isinstance(reset_selector_every_n_epochs, bool)
                or reset_selector_every_n_epochs <= 0
            )
        ):
            raise ValueError(
                "reset_selector_every_n_epochs must be a positive integer or None."
            )
        if rec_weight < 0:
            raise ValueError("rec_weight must be non-negative.")

        self.n_rules = n_rules
        self.memory_latent_size = memory_latent_size
        self.memory_decoder_hidden_layers = memory_decoder_hidden_layers
        self.selector_hidden_layers = selector_hidden_layers
        self.reset_selector_every_n_epochs = reset_selector_every_n_epochs
        self.rec_weight = rec_weight
        self.hard_roles_at_eval = hard_roles_at_eval
        self.pgm = self._build_model()
        self.setup_inference(
            inference,
            inference_kwargs,
            train_inference,
            train_inference_kwargs,
        )

    def prepare_query(self, batch, step="train"):
        """Add ``tasks_with_rec`` to the standard query."""
        return {**super().prepare_query(batch, step), "tasks_with_rec": None}

    def _rule_selector_network(self) -> nn.Module:
        """Return the trainable network that produces rule-selector logits."""
        selector_cpd = self.pgm.factors["rule_selector"]
        return selector_cpd.parametrization["logits"][0]

    def reset_rule_selector(self) -> None:
        """Reinitialize only the neural rule selector's parameters."""
        self._rule_selector_network().reset_parameters()

    def _maybe_reset_rule_selector(self, epoch: int) -> bool:
        """Apply the configured periodic reset and report whether it ran."""
        interval = self.reset_selector_every_n_epochs
        if interval is None or epoch <= 0 or epoch % interval != 0:
            return False
        self.reset_rule_selector()
        return True

    def on_train_epoch_start(self) -> None:
        """Reset the rule selector every ``reset_selector_every_n_epochs`` epochs."""
        parent_hook = getattr(super(), "on_train_epoch_start", None)
        if parent_hook is not None:
            parent_hook()
        self._maybe_reset_rule_selector(self.current_epoch)

    def _build_model(self) -> BayesianNetwork:
        input_var, latent_var, input_cpd, latent_cpd = (
            self._input_latent_block()
        )

        concepts = self.build_concept_variables(
            self.intermediate_concept_names, "concepts"
        )
        # The heads output ``probs`` (see ``param_for_discrete_var``).
        concept_cpds = [
            self.concept_cpd(
                c,
                parents=[latent_var],
                first=LinearEmbeddingToConcept(self.latent_size, c.size),
            )
            for c in concepts
        ]
        n_concepts = sum(c.size for c in concepts)

        tasks = self.build_concept_variables(self.task_names, "tasks")
        if len(tasks) != 1:
            raise ValueError("CMR requires homogeneous binary task variables.")
        n_tasks = tasks[0].size

        selector = EmbeddingVariable(
            "rule_selector",
            type="categorical",
            shape=(n_tasks, self.n_rules),
        )
        selector_network = (
            nn.Linear(self.latent_size, n_tasks * self.n_rules)
            if self.selector_hidden_layers == 0
            else MLP(
                input_size=self.latent_size,
                hidden_size=self.latent_size,
                output_size=n_tasks * self.n_rules,
                n_layers=self.selector_hidden_layers,
                activation="relu",
            )
        )
        selector_cpd = ParametricCPD(
            selector,
            distribution=OneHotCategorical,
            parents=[latent_var],
            parametrization={
                "logits": nn.Sequential(
                    selector_network,
                    nn.Unflatten(-1, (n_tasks, self.n_rules)),
                )
            },
        )

        roles = EmbeddingVariable(
            "rule_roles",
            type="categorical",
            shape=(n_tasks, self.n_rules, n_concepts, 3),
        )
        roles_cpd = ParametricCPD(
            roles,
            distribution=OneHotCategorical,
            parents=[],
            parametrization={
                "probs": RuleMemory(
                    n_tasks,
                    self.n_rules,
                    n_concepts,
                    self.memory_latent_size,
                    self.memory_decoder_hidden_layers,
                    hard_at_eval=self.hard_roles_at_eval,
                )
            },
        )

        def aggregate_rule_inputs(concept_values, embedding_values):
            selector_value = embedding_values[selector].flatten(start_dim=-2)
            roles_value = embedding_values[roles].flatten(start_dim=-4)
            return {
                "concepts": torch.cat(list(concept_values.values()), dim=-1),
                "embeddings": torch.cat(
                    [selector_value, roles_value], dim=-1
                ),
            }

        rule_embedding_size = selector.size + roles.size
        task_cpd = self.concept_cpd(
            tasks[0],
            parents=[*concepts, selector, roles],
            first=RuleConceptEmbeddingToConcept(
                out_concepts=n_tasks,
                in_concepts=n_concepts,
                in_embeddings=rule_embedding_size,
                n_rules=self.n_rules,
                rec_weight=0.0,
            ),
            # RuleConceptEmbeddingToConcept already computes probabilities.
            activate=False,
            aggregate=aggregate_rule_inputs,
        )

        rec_tasks = EmbeddingVariable(
            "tasks_with_rec",
            type=tasks[0].type,
            shape=tasks[0].shape,
        )
        rec_cpd = self.concept_cpd(
            rec_tasks,
            parents=[*concepts, selector, roles],
            # The same layer as the task head, with a reconstruction weight.
            first=RuleConceptEmbeddingToConcept(
                out_concepts=n_tasks,
                in_concepts=n_concepts,
                in_embeddings=rule_embedding_size,
                n_rules=self.n_rules,
                rec_weight=self.rec_weight,
            ),
            activate=False,
            aggregate=aggregate_rule_inputs,
        )

        return BayesianNetwork(
            variables=[
                input_var,
                latent_var,
                *concepts,
                selector,
                roles,
                *tasks,
                rec_tasks,
            ],
            factors=[
                input_cpd,
                latent_cpd,
                *concept_cpds,
                selector_cpd,
                roles_cpd,
                task_cpd,
                rec_cpd,
            ],
        )
