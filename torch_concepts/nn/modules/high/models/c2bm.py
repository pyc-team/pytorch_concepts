"""Causally-Reliable Concept Bottleneck Model (C2BM).

A concept model over an explicit (causal) DAG. Every concept has one embedding per
state, produced from the latent. Root concepts are decoded from their embeddings.
Each internal concept is a linear function of its parent concepts, whose weights are
generated from the embeddings of the concept by a hypernetwork.

References:
    Dominici et al. "Causal Concept Graph Models: Beyond Causal Opacity in Deep
    Learning", ICLR 2025. https://arxiv.org/abs/2405.16507
    De Felice et al. "Causally Reliable Concept Bottleneck Models", NeurIPS 2025.
    https://arxiv.org/abs/2503.04363
"""
from typing import Optional

from torch.distributions import Bernoulli, Normal, OneHotCategorical

from .....annotations import Annotations
from .....concept_graph import ConceptGraph
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.predictors.hypernet import HyperlinearConceptEmbeddingToConcept
from ...mid.inference.base import BaseInference
from ...mid.inference.torch.deterministic import DeterministicInference
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ..base.homogen import HomogenGraphModel


class CausallyReliableConceptBottleneckModel(HomogenGraphModel):
    """Causally-reliable concept bottleneck model over an explicit DAG.

    Root concepts are decoded from their own embeddings. Internal concepts are
    predicted from their parent concepts by a linear layer, whose weights a
    hypernetwork generates from the embeddings of the concept.

    Args:
        input_size (int or tuple): Shape of the raw input, before the backbone if any.
        annotations (Annotations): Concept annotations (labels, cardinalities, types).
        graph (ConceptGraph): Directed acyclic graph over the concepts. Its node names
            must be the annotation labels, in the same order.
        embedding_size (int, optional): Width of each per-state concept embedding.
            Defaults to ``8``.
        hypernet_hidden_size (int, optional): Hidden width of the hypernetwork that
            generates the predictor weights. Defaults to ``8``.
        hypernet_use_bias (bool, optional): Whether the hypernetwork predictor adds a
            stochastic bias. Defaults to ``False``.
        inference, inference_kwargs, train_inference, train_inference_kwargs: Inference
            engine configuration (see :class:`ConceptBottleneckModel`).
        lightning (bool, optional): If True, adds Lightning training capabilities.
            Defaults to ``False``.
        **kwargs: Forwarded to :class:`BaseModel` (e.g. ``backbone``, ``latent_size``).
    """

    supported_concept_types = frozenset({"binary", "categorical", "continuous"})
    param_for_discrete_var = "logits"
    source_embeddings = True
    internal_embeddings = True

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
        graph: ConceptGraph,
        embedding_size: int = 8,
        hypernet_hidden_size: int = 8,
        hypernet_use_bias: bool = False,
        inference: Optional[BaseInference] = DeterministicInference,
        inference_kwargs: Optional[dict] = None,
        train_inference: Optional[BaseInference] = None,
        train_inference_kwargs: Optional[dict] = None,
        lightning: bool = False,
        **kwargs,
    ):
        super().__init__(
            input_size=input_size,
            annotations=annotations,
            graph=graph,
            lightning=lightning,
            **kwargs,
        )
        self.embedding_size = embedding_size
        self.hypernet_hidden_size = hypernet_hidden_size
        self.hypernet_use_bias = hypernet_use_bias
        self.pgm = self._build_model()

        # once self.pgm is built, we can set up the inference engines (train and eval)
        self.setup_inference(
            inference,
            inference_kwargs,
            train_inference,
            train_inference_kwargs,
        )

    # ------------------------------------------------------------------
    # Layer hooks (the only model-specific pieces)
    # ------------------------------------------------------------------
    def build_encoder(self, in_embeddings, out_concepts):
        return LinearEmbeddingToConcept(in_embeddings=in_embeddings, out_concepts=out_concepts)

    def build_predictor(self, in_concepts: Annotations, in_embeddings, out_concepts):
        return HyperlinearConceptEmbeddingToConcept(
            in_concepts=int(sum(in_concepts.cardinalities)),
            in_embeddings=in_embeddings,
            hidden_size=self.hypernet_hidden_size,
            use_bias=self.hypernet_use_bias,
        )
