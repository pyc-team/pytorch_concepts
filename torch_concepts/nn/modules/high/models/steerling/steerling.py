"""
Steerling as a Bayesian network over concepts, latent features and tokens.

:class:`SteerlingModel` is the high-level interface to Steerling, for inference
only. It builds on :class:`SteerlingLowLevelModel` and runs all computation through a
:class:`~torch_concepts.nn.BayesianNetwork`, so that concepts, latent features and
tokens can be queried by name.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, OneHotCategorical

import pandas as pd

from ......distributions import Delta
from ......concept_graph import ConceptGraph
from ......annotations import Annotations
from ....mid.variable import ConceptVariable, EmbeddingVariable
from ....mid.graph.bayesian_network import BayesianNetwork
from ....mid.factors.cpd import ParametricCPD
from ....mid.inference.base import BaseInference
from ....mid.inference.torch.deterministic import DeterministicInference
from ....low.priors import FixedPrior, TiedPrior
from .....modules.outputs import InferenceOutput

from .steerling_low import SteerlingLowLevelModel
from .steerling_utils import (
    load_steerling_concept_names,
    top_concepts,
)

logger = logging.getLogger(__name__)


class SteerlingModel(SteerlingLowLevelModel):
    """Steerling concept-bottleneck language model with queries by name.

    Wraps the modules of :class:`SteerlingLowLevelModel` in a
    :class:`~torch_concepts.nn.BayesianNetwork`. :meth:`forward` takes the names of the
    variables to compute and returns an :class:`~torch_concepts.nn.InferenceOutput`.

    Variables of the network, each with its parents::

        parents                                variable             shape
        (observed token ids)              ──►  input                (B, T, 1)
        input                             ──►  h                    (B, T, D)
        h                                 ──►  concepts             (B, T, n_known)
        (model parameters)                ──►  embeddings           (n_known, D)
        concepts, embeddings              ──►  k_hat                (B, T, D)
        h                                 ──►  unknown_concepts     (B, T, n_unknown)
        (model parameters)                ──►  unknown_embeddings   (n_unknown, D)
        unknown_concepts,
        unknown_embeddings                ──►  u_hat                (B, T, D)
        h, k_hat, u_hat                   ──►  epsilon              (B, T, D)
        k_hat, u_hat, epsilon             ──►  h_bar                (B, T, D)
        h_bar                             ──►  new_token            (B, T, vocab)

    ``h`` is the hidden state of the backbone, and ``h_bar = k_hat + u_hat + epsilon``
    its reconstruction from the concepts (see :class:`SteerlingLowLevelModel`). A
    factorized unknown head has embeddings of shape ``(n_unknown + D, rank)``. Without
    an unknown head, the variables ``unknown_concepts``, ``unknown_embeddings`` and
    ``u_hat`` are absent.

    Single concepts can also be queried by name. The names of the known concepts are in
    ``known_names``, in the form ``"<name>_<id>"``. The unknown concepts are named
    ``"unknown_<i>"``.

    Args:
        annotations, graph: The model builds its own annotations and graph. Passing
            either raises a ``ValueError`` if a concept head is pretrained. Otherwise
            they are ignored.
        inference: Inference engine class. Defaults to
            :class:`~torch_concepts.nn.DeterministicInference`.
        inference_kwargs: Keyword arguments of the inference engine.
        train_inference, lightning: Not supported, since the model is for inference
            only. A training engine or ``lightning=True`` raises a ``ValueError``.
        **kwargs: Arguments of :class:`SteerlingLowLevelModel`, e.g. ``model_id`` or
            ``use_epsilon_correction``.

    Example::

        model = SteerlingModel().to("cuda")
        model.eval()

        # The default query returns the known concepts and the tokens.
        out = model(input_ids=input_ids)
        concept_logits = out.logits["concepts"]      # (1, T, n_known)
        token_logits   = out.logits["new_token"]     # (1, T, vocab)

        # Logits of a single concept
        name = model.known_names[0]
        logits = model(input_ids=input_ids, query=[name]).logits[name]  # (1, T, 1)

        # Reconstruction of the hidden state from the concepts. The latent features
        # have a Delta distribution, whose parameter is `value`.
        out = model(input_ids=input_ids, query=["h_bar"])
        h_bar = out.value["h_bar"]  # (1, T, D)

        # Generation
        model.generate("As an Italian living abroad I miss", n_new_tokens=20)
    """

    def __init__(
        self,
        annotations: Optional[Annotations] = None,
        inference: Optional[BaseInference] = DeterministicInference,
        inference_kwargs: Optional[dict] = None,
        train_inference: Optional[BaseInference] = None,
        graph=None,
        lightning: bool = False,
        *args,
        **kwargs,
    ):
        if lightning:
            raise ValueError(
                "SteerlingModel is a test-time model and does not support "
                "Lightning training; pass lightning=False (the default)."
            )
        if train_inference is not None:
            raise ValueError(
                "SteerlingModel is a test-time model; a training inference "
                "engine is not available. Leave train_inference=None — the "
                "evaluation inference is used for all queries."
            )
        super().__init__(*args, **kwargs)

        # Pretrained concept heads have a fixed set of concepts.
        concept_pretrained = [
            component
            for component in ("known_head", "unknown_head")
            if component in self.pretrained_components
        ]
        if (annotations is not None or graph is not None) and concept_pretrained:
            raise ValueError(
                f"Cannot pass `annotations` or `graph` when concept heads are pretrained "
                f"({concept_pretrained}); they are built internally."
            )

        # ── concept names ─────────────────────────────────────────────────
        self.known_names   = load_steerling_concept_names() # list[str]
        if len(self.known_names) != self.n_known:
            raise ValueError(
                "SteerlingModel requires n_concepts to match the "
                f"known-concept CSV ({len(self.known_names)}), got {self.n_known}."
            )
        if self.concept_cfg['use_unknown']:
            self.unknown_names = [f"unknown_{i}" for i in range(self.unknown_head.out_concepts)]
        else:
            self.unknown_names = []

        # ── Attributes of the high-level models ───────────────────────────
        # Not used by the computation of this model.
        self.concept_annotations = self._build_annotations()
        self.task_names = ["new_token"]
        self.graph = self._build_graph()

        self.use_unknown = self.concept_cfg["use_unknown"]

        # ── PGM variables ─────────────────────────────────────────────────
        # FIXME: the `input` token should be a `Categorical` over the vocabulary, which 
        # is not yet supported in PyC. We cannot use `OneHotCategorical`, as (B,T,vocab) 
        # would be inefficient considering the backbone expects integer ids.
        # Here, we model it as a Delta over the index and always require evidence over 'input'.
        input = EmbeddingVariable("input", size=1)
        h = EmbeddingVariable("h", size=self.latent_size)
        k = ConceptVariable("concepts", members=self.known_names, type="binary")
        # The concept embeddings are parameters of the heads (``TiedPrior``, below).
        k_embs = EmbeddingVariable(
            "embeddings", shape=tuple(self.known_embeddings_shape)
        )
        k_hat = EmbeddingVariable("k_hat", size=self.embedding_size)

        if self.use_unknown:
            u = ConceptVariable(
                "unknown_concepts", members=self.unknown_names, type="binary"
            )
            u_embs = EmbeddingVariable(
                "unknown_embeddings",
                shape=tuple(self.unknown_embeddings_shape(cat_factorized=True)),
            )
            u_hat = EmbeddingVariable("u_hat", size=self.embedding_size)

        epsilon = EmbeddingVariable("epsilon", size=self.embedding_size)
        h_bar = EmbeddingVariable("h_bar", size=self.embedding_size)
        new_token = ConceptVariable(
            "new_token", type="categorical", size=self.vocab_size
        )

        # ── CPDs ──────────────────────────────────────────────────────────
        # FIXME: placeholder prior for `input` until PyC supports a Categorical over the vocabulary.
        # (see above)
        input_cpd = ParametricCPD(
            variable=input,
            distribution=Delta,
            parents=[],
            parametrization=FixedPrior(torch.zeros(1)),
        )
        h_cpd = ParametricCPD(
            variable=h,
            distribution=Delta,
            parents=[input],
            parametrization=self.backbone,
            # NOTE: `input` carries token ids shaped ``(B, T, 1)``; the backbone expects ``(B, T)``.
            # So the the aggregate squeezes the event axis so the backbone runs on the intact ``(B, T)`` sequence 
            # and emits ``(B, T, D)``.
            aggregate=lambda parent_values: next(iter(parent_values.values())).squeeze(-1),
        )
        k_cpd = ParametricCPD(
            variable=k, 
            distribution=Bernoulli,
            parents=[h], 
            parametrization={"logits": self.known_head}
        )
        k_embs_cpd = ParametricCPD(
            variable=k_embs,
            distribution=Delta,
            parents=[],
            parametrization=TiedPrior(self.known_embeddings, broadcast=False)
        )
        k_hat_cpd = ParametricCPD(
            variable=k_hat,
            distribution=Delta,
            parents=[k, k_embs],
            parametrization=self.known_concept_mixer,
        )

        if self.use_unknown:
            u_cpd = ParametricCPD(
                variable=u, 
                distribution=Bernoulli,
                parents=[h], 
                parametrization={"logits": self.unknown_head}
            )
            u_embs_cpd = ParametricCPD(
                variable=u_embs,
                distribution=Delta,
                parents=[],
                parametrization=TiedPrior(lambda: self.unknown_embeddings(cat_factorized=True), broadcast=False),
            )
            u_hat_cpd = ParametricCPD(
                variable=u_hat,
                distribution=Delta,
                parents=[u, u_embs],
                parametrization=self.unknown_concept_mixer,
            )

        # epsilon_correction consumes the ordered list [h, k_hat, (u_hat)] =
        # [target, *parts]; the aggregate hands it exactly that list.
        epsilon_cpd = ParametricCPD(
            variable=epsilon,
            distribution=Delta,
            parents=[h, k_hat] + ([u_hat] if self.use_unknown else []),
            parametrization=self.epsilon_correction,
            aggregate=lambda parent_values: list(parent_values.values()),
        )
        # h_bar = sum(parts) + epsilon = k_hat (+ u_hat) + epsilon.
        h_bar_cpd = ParametricCPD(
            variable=h_bar,
            distribution=Delta,
            parents=[k_hat] + ([u_hat] if self.use_unknown else []) + [epsilon],
            parametrization=nn.Identity(),
            aggregate=lambda parent_values: sum(parent_values.values()),
        )
        new_token_cpd = ParametricCPD(
            variable=new_token, 
            distribution=OneHotCategorical,
            parents=[h_bar], 
            parametrization={"logits": self.lm_head}
        )

        # ── BayesianNetwork + inference engine ────────────────────────────
        variables = [
            input, h, k, k_embs, k_hat,
            *([u, u_embs, u_hat] if self.use_unknown else []),
            epsilon, h_bar, new_token,
        ]
        factors = [
            input_cpd, h_cpd, k_cpd, k_embs_cpd, k_hat_cpd,
            *([u_cpd, u_embs_cpd, u_hat_cpd] if self.use_unknown else []),
            epsilon_cpd, h_bar_cpd, new_token_cpd,
        ]
        self.model = BayesianNetwork(variables=variables, factors=factors)
        # Test-time model: a single (evaluation) inference engine, no training inference.
        self.eval_inference = inference(self.model, **(inference_kwargs or {}))
        self.train_inference = None

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------

    def _default_evidence(self, input_ids: torch.Tensor) -> dict:
        """Build the evidence dict for a forward pass.

        Only ``input`` is observed. It holds the integer token ids, with shape
        ``(B, T, 1)``.
        """
        return {"input": input_ids.unsqueeze(-1)}

    def _default_query(self) -> list[str]:
        return ["concepts",  "new_token"]
    
    def _build_annotations(self) -> Annotations:
        """Build the annotations of the concepts and of ``new_token``.

        The labels are the known concepts, the unknown concepts (``unknown_<i>``) and
        ``new_token``. The concepts are binary. ``new_token`` is categorical, with one
        state per token of the vocabulary.
        """
        from torch_concepts.annotations import Annotations

        labels = list(self.known_names) + list(self.unknown_names) + ["new_token"]
        cardinalities = (
            [1] * self.n_known
            + [1] * len(self.unknown_names)
            + [self.vocab_size]
        )
        types = ['binary'] * (self.n_known + len(self.unknown_names)) + ['categorical']
        return Annotations(
            labels=labels,
            cardinalities=cardinalities,
            types=types,
        )

    def _build_graph(self) -> ConceptGraph:
        """Build the bipartite concept→token graph.

        Every concept, known or unknown, points to the single task ``new_token``. The
        nodes are the labels of the concept annotations, in the same order.

        Returns:
            ConceptGraph: the concept→token bipartite adjacency.
        """
        # `self.concept_names` contains only the known concepts.
        labels = list(self.concept_annotations.labels)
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

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def inference(self):
        """The inference engine. The model has no separate training engine."""
        if self.training and self.train_inference is not None:
            return self.train_inference
        return self.eval_inference

    # ------------------------------------------------------------------
    # Forward - mirror high-level PyC models
    # ------------------------------------------------------------------

    def forward(
        self,
        query: Optional[list[str]] = None,
        evidence: Optional[dict] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> InferenceOutput:
        """Run inference over the concept-bottleneck PGM.

        Args:
            input_ids: Token ids ``(B, T)``. Required when ``evidence`` is None.
            query: Names of the variables or concepts to return. Defaults to
                ``["concepts", "new_token"]``.
            evidence: Observed variables, by name. It must contain ``input``, the token
                ids with shape ``(B, T, 1)``. Defaults to the evidence built from
                ``input_ids``.

        Returns:
            InferenceOutput: the parameters of the queried variables. ``out.logits``
            holds the logits of concepts and tokens, and ``out.value`` the latent
            features. Both are indexed by variable name and have shape ``(B, T, ...)``,
            except ``embeddings`` and ``unknown_embeddings``, which do not depend on
            the input and have shape ``(1, size)``.
        """
        if query is None:
            query = self._default_query()
        if evidence is None:
            if input_ids is None:
                raise ValueError(
                    "forward requires explicit `input_ids` " \
                    "when `evidence` is not provided."
                )
            evidence = self._default_evidence(input_ids)

        # FIXME: placeholder assert for `input` until PyC supports a Categorical 
        # over the vocabulary and simple interface to mix inferences (see above)
        # (events should be passed to backbone, params should be passed to other layers)
        assert "input" in evidence, (
            "evidence must always include 'input' (the token sequence)."
        )

        return self.inference.query(query, evidence=evidence)

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        n_new_tokens: int,
        topk_concepts: int | None = None,
        verbose: bool = True,
    ) -> str:
        """Procedurally unmask and generate tokens after a text prompt.

        At each step the model is queried for the ``new_token`` logits at all
        positions. The masked position with the highest token probability is filled
        with its most probable token, and the process repeats.

        Args:
            prompt: Text prompt to condition on.
            n_new_tokens: Number of tokens to generate.
            topk_concepts: If set, print this many top known concepts for each
                newly filled token.
            verbose: Print each decoding step to stdout.

        Returns:
            The generated continuation (excluding the prompt).
        """
        tokenizer = self.tokenizer
        mask_id = tokenizer.mask_token_id

        # Special tokens that must not be generated. The model gives a high score to
        # the mask token at masked positions.
        banned_ids = [mask_id]
        if tokenizer.pad_token_id is not None:
            banned_ids.append(tokenizer.pad_token_id)

        input_ids, _, _ = self.build_input(prompt, n_new_tokens)
        input_ids = input_ids.to(self.device)

        prompt_len = (input_ids[0] != mask_id).sum().item()

        if verbose:
            print(f"\nGenerating {n_new_tokens} tokens one at a time:")

        for step in range(n_new_tokens):
            # 1. Query token (and optionally concept) parameters through the PGM
            query = ["new_token"] + (["concepts"] if topk_concepts is not None else [])
            out = self.forward(query=query, input_ids=input_ids)
            logits = out.logits["new_token"].clone()                  # (1, T, vocab)
            logits[..., banned_ids] = float("-inf")                   # never emit mask / pad
            token_probs = torch.softmax(logits, dim=-1)

            # 2. Pick the most confident masked position, take argmax
            masked_positions = (input_ids[0] == mask_id).nonzero(as_tuple=False).squeeze(-1)
            if masked_positions.numel() == 0:
                break

            masked_probs = token_probs[0, masked_positions]           # (n_masked, vocab)
            confidences  = masked_probs.max(dim=-1).values            # (n_masked,)
            best         = confidences.argmax()
            seq_idx      = masked_positions[best].item()
            chosen_token = masked_probs[best].argmax().item()

            # 3. Fill the chosen position
            input_ids[0, seq_idx] = chosen_token
            if verbose:
                decoded = tokenizer.decode([chosen_token])
                print(f"  step {step + 1}: position {seq_idx} → {decoded!r}")
                if topk_concepts is not None:
                    # `top_concepts` takes raw logits and applies the sigmoid itself.
                    concepts = top_concepts(out.logits["concepts"][0, seq_idx], topk=topk_concepts)
                    print(concepts.to_string(index=False))

        generated_ids  = input_ids[0, prompt_len:].tolist()
        generated_text = tokenizer.decode(generated_ids)

        if verbose:
            print(f"\n{prompt}{generated_text}")

        return generated_text

    def __repr__(self) -> str:
        return (
            f"SteerlingModel("
            f"n_known={self.n_known}, "
            f"n_unknown={self.n_unknown}, "
            f"latent_size={self.latent_size}, "
            f"vocab={self.vocab_size})"
        )
