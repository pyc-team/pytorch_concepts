from typing import Union

import torch

from .....annotations import Annotations
from ....functional import logic_rule_eval
from ..base.layer import BaseConceptLayer
from ..dense_layers import MLP
from ..semantic import CMRSemantic, Semantic


class RuleMemory(torch.nn.Module):
    """Learnable memory of logic rules, as used in the Concept-based Memory Reasoner (CMR).

    A rule assigns one of three roles to each concept: positive literal, negative
    literal, or irrelevant. Each rule of each task has its own latent embedding. A
    decoder shared by all rules maps the embedding to the probabilities of the three
    roles for every concept.

    ``forward()`` takes no input. It returns the role probabilities, of shape
    ``(n_tasks, n_rules, n_concepts, 3)``, in the order positive, negative, irrelevant.

    Args:
        n_tasks: Number of tasks.
        n_rules: Number of rules stored per task.
        n_concepts: Number of concepts.
        latent_size: Size of the rule embeddings and of the hidden layers of the decoder.
        hidden_layers: Number of hidden layers of the decoder. With ``0`` it is linear.
        hard_at_eval: If ``True``, in eval mode the most likely role of each concept has
            probability 1 and the others 0. The probabilities are always soft in training.

    References:
        Debot et al. "Interpretable Concept-Based Memory Reasoning", NeurIPS 2024.
        https://arxiv.org/abs/2407.15527
    """

    def __init__(
        self,
        n_tasks: int,
        n_rules: int,
        n_concepts: int,
        latent_size: int = 64,
        hidden_layers: int = 1,
        hard_at_eval: bool = False,
    ):
        super().__init__()
        if hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative.")
        self.hard_at_eval = hard_at_eval
        self.n_tasks = n_tasks
        self.n_rules = n_rules
        self.shape = (n_tasks, n_rules, n_concepts, 3)
        role_size = n_concepts * 3
        self.memory = torch.nn.Embedding(n_tasks * n_rules, latent_size)
        decoder = (
            torch.nn.Linear(latent_size, role_size)
            if hidden_layers == 0
            else MLP(
                input_size=latent_size,
                hidden_size=latent_size,
                output_size=role_size,
                n_layers=hidden_layers,
                activation="leaky_relu",
            )
        )
        self.decoder = torch.nn.Sequential(
            decoder,
            torch.nn.Unflatten(-1, (n_concepts, 3)),
        )

    def forward(self):
        pred = self.decoder(self.memory.weight).unflatten(
            0, (self.n_tasks, self.n_rules)
        )
        pred = torch.softmax(pred, dim=-1)
        if (not self.training) and self.hard_at_eval:
            idx = pred.argmax(dim=-1)
            pred = torch.nn.functional.one_hot(
                idx, num_classes=pred.shape[-1]
            ).to(pred.dtype)
        assert torch.all((pred >= 0) & (pred <= 1)), (
            "Decoded memory should be in [0, 1]"
        )
        return pred


class RolesFromEmbedding(torch.nn.Module):
    """Per-sample rule roles decoded from concept embeddings (DCR).

    The input-driven counterpart of :class:`RuleMemory`. Where ``RuleMemory``
    stores a global, input-independent rulebook, this layer generates one rule
    per sample: a decoder shared across concepts maps each concept's embedding
    to the positive, negative, and irrelevant role probabilities of that
    concept, for every task.

    During training the decoded roles are soft probabilities (softmax over the
    three roles). During eval, ``hard_at_eval=True`` converts each 3-way role
    categorical to its argmax one-hot mode, yielding crisp, readable rules.

    Args:
        n_tasks: Number of tasks (one rule per task per sample).
        n_concepts: Number of binary concepts the rule ranges over.
        embedding_size: Width of each concept embedding.
        hidden_layers: Number of hidden decoder layers (0 for a linear decoder).
        hard_at_eval: If true, use the argmax one-hot role assignment at eval.

    References:
        Barbiero et al. "Interpretable Neural-Symbolic Concept Reasoning",
        ICML 2023. https://arxiv.org/abs/2304.14068
    """

    def __init__(
        self,
        n_tasks: int,
        n_concepts: int,
        embedding_size: int,
        hidden_layers: int = 1,
        hard_at_eval: bool = False,
    ):
        super().__init__()
        if hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative.")
        self.n_tasks = n_tasks
        self.n_concepts = n_concepts
        self.hard_at_eval = hard_at_eval
        role_size = n_tasks * 3
        self.decoder = (
            torch.nn.Linear(embedding_size, role_size)
            if hidden_layers == 0
            else MLP(
                input_size=embedding_size,
                hidden_size=embedding_size,
                output_size=role_size,
                n_layers=hidden_layers,
                activation="leaky_relu",
            )
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Decode per-sample roles from concept embeddings.

        Args:
            embeddings: Concept embeddings of shape
                ``(..., n_concepts, embedding_size)``.

        Returns:
            torch.Tensor: Role probabilities of shape
            ``(..., n_tasks, n_concepts, 3)``, a simplex over the last axis
            ordered ``[pos, neg, irrelevant]``.
        """
        # (..., n_concepts, n_tasks * 3) -> (..., n_concepts, n_tasks, 3)
        pred = self.decoder(embeddings).unflatten(-1, (self.n_tasks, 3))
        pred = torch.softmax(pred, dim=-1)
        if (not self.training) and self.hard_at_eval:
            idx = pred.argmax(dim=-1)
            pred = torch.nn.functional.one_hot(
                idx, num_classes=pred.shape[-1]
            ).to(pred.dtype)
        # (..., n_concepts, n_tasks, 3) -> (..., n_tasks, n_concepts, 3)
        return pred.transpose(-3, -2)


class DeepConceptReasoningLayer(torch.nn.Module):
    """Execute a per-sample fuzzy logic rule to produce task probabilities (DCR).

    Thin adapter over :func:`torch_concepts.nn.functional.logic_rule_eval`. It
    takes the roles produced by :class:`RolesFromEmbedding` (one rule per
    sample) and the concept truth degrees, evaluates the rule with the given
    fuzzy ``semantic``, and returns a task probability by construction.

    Args:
        semantic: Fuzzy semantic used to evaluate the rule. Defaults to
            :class:`CMRSemantic`, the semantic ``logic_rule_eval`` is built and
            tested against.

    References:
        Barbiero et al. "Interpretable Neural-Symbolic Concept Reasoning",
        ICML 2023. https://arxiv.org/abs/2304.14068
    """

    def __init__(self, semantic: Semantic = None):
        super().__init__()
        self.semantic = semantic if semantic is not None else CMRSemantic()

    def forward(
        self,
        concepts: torch.Tensor,
        roles: torch.Tensor,
    ) -> torch.Tensor:
        """Score the per-sample rule against the concept truth degrees.

        Args:
            concepts: Concept probabilities in [0, 1] of shape
                ``(batch, n_concepts)``. Detached here, so no gradient flows
                back to the concept encoder through this layer.
            roles: Role probabilities of shape ``(batch, n_tasks, n_concepts,
                3)`` ordered ``[pos, neg, irrelevant]``.

        Returns:
            torch.Tensor: Task probabilities of shape ``(batch, n_tasks)``.
        """
        # logic_rule_eval expects (batch, memory_size, n_concepts, n_tasks, 3);
        # DCR has exactly one rule per sample, so memory_size == 1.
        concept_weights = roles.unsqueeze(1).transpose(2, 3)
        y = logic_rule_eval(
            concept_weights,
            concepts.detach(),
            semantic=self.semantic,
        )
        # (batch, n_tasks, memory_size=1) -> (batch, n_tasks)
        return y.squeeze(-1)


class RuleConceptEmbeddingToConcept(BaseConceptLayer):
    """Compute the task probabilities of the Concept-based Memory Reasoner (CMR).

    Every rule is evaluated on the concept probabilities. The output is the sum of the
    rule probabilities, weighted by the selector. It is a probability, whereas most
    concept layers return logits.

    The embedding input concatenates two flattened tensors: the selector, of shape
    ``(out_concepts, n_rules)``, which gives the probability of using each rule for each
    task, and the role probabilities returned by :class:`RuleMemory`.

    With ``rec_weight=0`` the layer computes the task prediction of CMR. With a positive
    ``rec_weight`` the probability of each rule is also multiplied by its reconstruction
    probability raised to ``rec_weight``. This penalises rules that mark concepts as
    irrelevant, more strongly for a larger weight.

    Args:
        out_concepts: Number or annotation of output tasks.
        in_concepts: Number or annotation of input concepts.
        in_embeddings: Width of the packed rule embedding; must equal
            ``out_concepts * n_rules * (1 + 3 * in_concepts)``.
        n_rules: Number of rules stored per task.
        rec_weight: Non-negative exponent on each rule's reconstruction
            probability. ``0`` disables reconstruction.

    References:
        Debot et al. "Interpretable Concept-Based Memory Reasoning", NeurIPS 2024.
        https://arxiv.org/abs/2407.15527
    """

    def __init__(
        self,
        out_concepts: Union[int, Annotations],
        in_concepts: Union[int, Annotations] = None,
        in_embeddings: Union[int, Annotations] = None,
        *,
        n_rules: int,
        rec_weight: float = 0.0,
    ):
        super().__init__(
            out_concepts=out_concepts,
            in_concepts=in_concepts,
            in_embeddings=in_embeddings,
        )
        if self.in_concepts_shape is None or self.in_embeddings_shape is None:
            raise ValueError("CMR rule predictors require concepts and embeddings.")
        if n_rules <= 0:
            raise ValueError("n_rules must be positive.")
        if rec_weight < 0:
            raise ValueError("rec_weight must be non-negative.")
        self.n_rules = n_rules
        self.rec_weight = rec_weight
        expected = self.out_concepts_shape * n_rules * (
            1 + 3 * self.in_concepts_shape
        )
        if self.in_embeddings_shape != expected:
            raise ValueError(
                f"in_embeddings must be {expected} for "
                f"{self.out_concepts_shape} tasks, {n_rules} rules, and "
                f"{self.in_concepts_shape} concepts; got {self.in_embeddings_shape}."
            )

    def _unpack_embeddings(self, embeddings: torch.Tensor):
        # TODO: in the future, we can consider extending the number of inputs for layers
        # so that one can pass args separately instaed of packing them into a single tensor. 
        # For now, we unpack here.
        selector_size = self.out_concepts_shape * self.n_rules
        selector, roles = embeddings.split(
            [selector_size, self.in_embeddings_shape - selector_size], dim=-1
        )
        selector = selector.unflatten(
            -1, (self.out_concepts_shape, self.n_rules)
        )
        roles = roles.unflatten(
            -1,
            (
                self.out_concepts_shape,
                self.n_rules,
                self.in_concepts_shape,
                3,
            ),
        )
        return selector, roles

    def forward(
        self,
        concepts: torch.Tensor,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Score every rule against the concepts and mix them by the selector.

        Args:
            concepts: Concept *probabilities* in [0, 1] of shape
                ``(..., in_concepts)``. They are detached: no gradient flows
                back to the concept encoder through this layer.
            embeddings: Packed rule embeddings of shape
                ``(..., in_embeddings)``, where ``in_embeddings`` equals
                ``out_concepts * n_rules * (1 + 3 * in_concepts)``.

        Returns:
            torch.Tensor: Task probabilities of shape ``(..., out_concepts)``,
            rescaled to ``[1e-4, 1 - 1e-4]``.
        """
        selector, roles = self._unpack_embeddings(embeddings)
        c = concepts.detach().unsqueeze(-2).unsqueeze(-2)
        per_rule = (
            c * roles[..., 0]
            + (1.0 - c) * roles[..., 1]
            + roles[..., 2]
        ).prod(dim=-1)
        if self.rec_weight:
            # An irrelevant concept reconstructs with probability 0.5, so a
            # rule that ignores concepts is scored down.
            reconstruction_per_rule = (
                c * roles[..., 0]
                + (1.0 - c) * roles[..., 1]
                + 0.5 * roles[..., 2]
            ).prod(dim=-1)
            per_rule = per_rule * torch.pow(
                reconstruction_per_rule + 1e-6, self.rec_weight
            )
        pred = (per_rule * selector).sum(dim=-1)
        eps = 0.0001
        pred = eps + (1 - 2 * eps) * pred
        return pred
