"""Concept Bottleneck Generative Model (CBGM), the VAE variant.

The model generates the observation from concepts, in the direction
``z → concepts → input``. A latent ``z ~ N(0, I)`` produces the embeddings of each
concept, and each concept is predicted from its own embeddings. The embeddings of a
concept are then mixed by the value of the concept into one context embedding, as in
the Concept Embedding Model. The decoder maps the ``k`` context embeddings, and one
additional *unsupervised* context embedding, to the observation.

Inference is variational, with a guide ``q(z | input)`` that approximates the
posterior of ``z``. The :class:`~torch_concepts.nn.VariationalInference` engine
requires ``pyro-ppl``.

References:
    Ismail et al. "Concept Bottleneck Generative Models", ICLR 2024.
    https://openreview.net/forum?id=L9U5MJJleF
"""

from typing import Optional

import torch
import torch.nn as nn

from torch.distributions import Bernoulli, Normal, OneHotCategorical

import torch_concepts as pyc
from .....annotations import Annotations
from .....concept_graph import ConceptGraph
from .....distributions import Delta
from ...low.dense_layers import MLPEmbeddingEncoder
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.predictors.mix import MixConceptEmbeddings
from ...low.priors import FixedPrior
from ...mid.inference.base import BaseInference
from ...mid.inference.pyro.variational import VariationalInference
from ...mid.graph.bayesian_network import BayesianNetwork
from ...mid.factors.cpd import ParametricCPD
from ...mid.variable import ConceptVariable, EmbeddingVariable
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ..base.graph import DirectedGraphModel


class ConceptBottleneckVAE(DirectedGraphModel):
    """Concept Bottleneck Generative Model (VAE variant).

    Generative process ``z → concepts → input``, trained as a VAE through a
    variational guide ``q(z | input)``. The concept bottleneck layer
    (:class:`~torch_concepts.nn.MixConceptEmbeddings`) lies between ``z`` and the
    decoder, so intervening on a concept changes the generated output.

    Args:
        input_size (int): Dimensionality of one observation (the generated variable).
        annotations (Annotations): Concept annotations (labels, cardinalities, types).
            Every concept is supervised; there are no task variables.
        encoder (nn.Module, optional): Feature extractor of the guide. It maps an
            observation (``input_size``) to features, from which two linear layers
            predict the ``loc`` and ``scale`` of ``z``. This model takes no
            ``backbone``: any feature extractor goes here. Defaults to the identity.
        decoder (nn.Module, optional): Maps the flattened bottleneck to ``input_size``
            values, which are the reconstruction (``input`` has a ``Delta``
            distribution). The bottleneck is ``embedding_size * (n_concepts + 1)`` wide.
            ``use_unknown`` and ``concepts_to_decoder`` change this width. Defaults to
            the identity.
        latent_size (int, optional): Dimensionality of ``z``. Defaults to ``64``.
        embedding_size (int, optional): Width ``m`` of a single context embedding.
            Defaults to ``16``.
        use_unknown (bool, optional): Whether the bottleneck includes the unsupervised
            context embedding. ``True`` is the paper's ``w = [w_1, ..., w_k, w_{k+1}]``.
            ``False`` removes ``w_{k+1}``: the bottleneck is ``m * k`` wide, and the
            orthogonality penalty, which reads ``w_{k+1}``, cannot be used. Defaults to
            ``True``.
        concepts_to_decoder (bool, optional): Whether the decoder also reads the concept
            values, concatenated after the context embeddings. Widens the decoder's
            input by ``sum(cardinalities)``. Defaults to ``False``.
        context_net_kwargs (dict, optional): Arguments of the ``MLPEmbeddingEncoder``
            networks that map ``z`` to the embeddings: ``hidden_size`` (default
            ``latent_size // 2``), ``n_layers``, ``activation``, ``norm``, ``dropout``.
        inference, inference_kwargs, train_inference, train_inference_kwargs: Inference
            engine configuration. Defaults to
            :class:`~torch_concepts.nn.VariationalInference`. The model adds the guide
            on ``z`` to the engine arguments, as ``latents``.
        lightning (bool, optional): If True, adds Lightning training capabilities.
            Defaults to ``False``.
        plate (bool or None, optional): ``None`` or ``True`` groups concepts of the same
            type and cardinality into one variable. ``False`` creates one variable per
            concept. Defaults to ``False``.
        **kwargs: Forwarded to :class:`BaseModel`.

    Example:
        >>> import torch
        >>> from torch_concepts.annotations import Annotations
        >>> from torch_concepts.nn import ConceptBottleneckVAE, MLP
        >>>
        >>> ann = Annotations(labels=['digit', 'color'], cardinalities=[10, 2],
        ...                   types=['categorical', 'categorical'])
        >>> model = ConceptBottleneckVAE(
        ...     input_size=784, annotations=ann,
        ...     encoder=MLP(784, 128, 32),
        ...     # The decoder's output is the reconstruction, unactivated.
        ...     decoder=MLP(3 * 8, 128, 784),
        ...     latent_size=32, embedding_size=8,
        ... )  # doctest: +SKIP
        >>> out = model(query=list(model.pgm.variables), input=torch.rand(4, 784))  # doctest: +SKIP

    See Also:
        - :obj:`~torch_concepts.nn.MixConceptEmbeddings`: the concept bottleneck layer
        - :obj:`~torch_concepts.nn.functional.concept_orthogonality`: the orthogonality
          penalty
    """

    supported_concept_types = frozenset({"binary", "categorical", "continuous"})
    param_for_discrete_var = "logits"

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
        encoder: nn.Module = None,
        decoder: nn.Module = None,
        latent_size: int = 64,
        embedding_size: int = 16,
        use_unknown: bool = True,
        concepts_to_decoder: bool = False,
        context_net_kwargs: Optional[dict] = None,
        inference: Optional[BaseInference] = VariationalInference,
        inference_kwargs: Optional[dict] = None,
        train_inference: Optional[BaseInference] = None,
        train_inference_kwargs: Optional[dict] = None,
        lightning: bool = False,
        plate: Optional[bool] = False,
        **kwargs,
    ):
        if kwargs.pop("backbone", None) is not None:
            raise TypeError(
                f"{type(self).__name__} does not accept a `backbone` parameter. "
                "The guide reads the raw observation directly, so any feature "
                "extractor belongs in `encoder`."
            )
        super().__init__(
            input_size=input_size,
            annotations=annotations,
            latent_size=latent_size,
            lightning=lightning,
            plate=plate,
            **kwargs,
        )
        self.embedding_size = embedding_size
        self.use_unknown = bool(use_unknown)
        self.concepts_to_decoder = bool(concepts_to_decoder)
        self.context_net_kwargs = dict(context_net_kwargs or {})
        self.encoder = encoder if encoder is not None else nn.Identity()
        self.decoder = decoder if decoder is not None else nn.Identity()

        self.pgm = self._build_model()

        # The guide q(z | input).
        guide = {"latents": {"z": self._build_guide()}}
        self.setup_inference(
            inference,
            {**guide, **(inference_kwargs or {})},
            train_inference,
            {**guide, **(train_inference_kwargs or {})},
        )

    def __repr__(self):
        # This model has no `backbone` to report.
        fields = (
            f"input_size={self.input_size}, "
            f"latent_size={self.latent_size}, "
            f"n_concepts={len(self.concept_names)}, "
            f"embedding_size={self.embedding_size}, "
            f"use_unknown={self.use_unknown}, "
            f"encoder={self.encoder.__class__.__name__}, "
            f"decoder={self.decoder.__class__.__name__}"
        )
        if self.plate:
            fields += f", plate={self.plate}"
        return f"{self.__class__.__name__}({fields})"

    # ------------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------------
    def _resolve_graph(self) -> ConceptGraph:
        """Build the edgeless concept graph.

        The concepts of a CBGM are conditionally independent given ``z``.
        """
        labels = list(self.concept_names)
        return ConceptGraph(
            torch.zeros(len(labels), len(labels)),
            node_names=labels,
        )

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------

    def prepare_query(self, batch, step='train'):
        """Query every variable of the model.

        The concepts have their ground truth during training and ``None`` during
        validation and test. All other variables are ``None``. The input is always
        observed, since it is passed as evidence. The generative loss terms read
        ``input`` (reconstruction), ``mixing`` and ``unknown`` (orthogonality penalty).
        """
        return {
            **{name: None for name in self.pgm.variables},
            **super().prepare_query(batch, step),
        }

    # ------------------------------------------------------------------
    # Model assembly
    # ------------------------------------------------------------------

    def _build_guide(self) -> ParametricCPD:
        """The variational posterior ``q(z | input)``, a Normal CPD on ``z``.

        ``encoder`` is the trunk of the CPD, i.e. the network shared by its
        parameters. ``loc`` and ``scale`` are two linear readouts of its features.
        """
        z = self.pgm.variables["z"]
        observed = self.pgm.variables["input"]

        # Width of the encoder's output, measured with a dry run if not declared.
        width = getattr(self.encoder, "out_features", None)
        if width is None:
            with torch.no_grad():
                width = self.encoder(torch.zeros(1, *observed.shape)).shape[-1]

        return ParametricCPD(
            variable=z,
            distribution=Normal,
            parents=[observed],
            trunk=self.encoder,
            parametrization={
                "loc": nn.Linear(width, z.size),
                "scale": nn.Sequential(nn.Linear(width, z.size), nn.Softplus()),
            },
        )

    def _build_model(self) -> BayesianNetwork:
        """Assemble the CBGM Bayesian network.

        The variables are ``z``, the concept embeddings, ``unknown`` (the
        unsupervised context embedding), the concepts, ``mixing`` (the context
        embeddings of the concepts) and ``input``. ``z`` has a standard Normal prior
        and is the parent of the embeddings and of ``unknown``. Each concept is
        predicted from its embeddings, and ``mixing`` from both. The decoder reads
        ``mixing`` and ``unknown``, and the concepts if ``concepts_to_decoder``.

        With ``use_unknown=False`` the graph has no ``unknown`` variable.
        """

        # --- variables ---
        observed = EmbeddingVariable("input", shape=self.input_size)
        latent = EmbeddingVariable("z", size=self.latent_size)
        # Concepts and their embeddings share the grouping, hence align 1:1.
        concepts = self.build_concept_variables(self.concept_names, plate_name="concepts")
        embeddings = self.build_concept_embedding_variables(
            self.concept_names,
            self.embedding_size,
            plate_name="embeddings",
        )
        # The pre-defined concepts are incomplete in a generative setting, so the
        # bottleneck carries one extra, unsupervised context embedding.
        unknowns = [
            EmbeddingVariable("unknown", shape=(1, self.embedding_size))
        ] if self.use_unknown else []
        ordered_names = [m for cvar in concepts for m in cvar.members]
        reordered_axis = self.concept_annotations.subset(ordered_names)
        n_concepts = len(ordered_names)
        mixing = EmbeddingVariable("mixing", shape=(n_concepts, self.embedding_size))
    

        # --- factors ---
        # p(z) = N(0, I): fixed, not learned, so the guide has a fixed target.
        latent_cpd = ParametricCPD(
            latent,
            Normal,
            parents=[],
            parametrization={
                "loc": FixedPrior(torch.zeros(self.latent_size)),
                "scale": FixedPrior(torch.ones(self.latent_size)),
            },
        )
        # z -> embeddings: one context network per group.
        emb_encoders = ParametricCPD(
            variable=[*embeddings, *unknowns],
            distribution=Delta,
            parents=[latent],
            parametrization=[
                {"value": MLPEmbeddingEncoder(
                    in_features=self.latent_size,
                    out_features=self.embedding_size,
                    n_embeddings=e.shape[0],
                    **{'hidden_size': self.latent_size // 2, **self.context_net_kwargs},
                )}
                for e in [*embeddings, *unknowns]
            ],
        )
        # embeddings → concepts: one score per state embedding (per group).
        c_encoders = [
            self.concept_cpd(
                cvar,
                parents=[evar],
                first=pyc.nn.Sequential(
                    LinearEmbeddingToConcept(
                        in_embeddings=self.embedding_size,
                        out_concepts=1,
                    ),
                    # Collapse the (n_concepts, 1) score dims -> n_concepts
                    nn.Flatten(start_dim=-2),
                ),
                second="copy",
            )
            for cvar, evar in zip(concepts, embeddings)
        ]

        mixing_cpd = ParametricCPD(
            variable=mixing,
            distribution=Delta,
            parents=[*concepts, *embeddings],
            parametrization={
                "value": MixConceptEmbeddings(
                    in_concepts=reordered_axis, # require Annotations as in_concepts
                    in_embeddings=self.embedding_size,
            )},
            # Default concatenation is along dim=-1; embeddings need dim=-2
            aggregate=lambda concepts, embeddings: {
                "concepts": torch.cat(list(concepts.values()), dim=-1),
                "embeddings": torch.cat(list(embeddings.values()), dim=-2),
            },
        )

        def decoder_inputs(inputs):
            """Contexts concatenated on dim=-2 and flattened, then the concept
            scores (present only under `concepts_to_decoder`) on dim=-1."""
            contexts = [t for v, t in inputs.items() if isinstance(v, EmbeddingVariable)]
            scores = [t for v, t in inputs.items() if isinstance(v, ConceptVariable)]
            flat = torch.cat(contexts, dim=-2).flatten(start_dim=-2)
            return torch.cat([flat, *scores], dim=-1) if scores else flat

        decoder_cpd = ParametricCPD(
            variable=observed,
            distribution=Delta,
            parents=[mixing, *unknowns, *(concepts if self.concepts_to_decoder else [])],
            parametrization={
                'value': self.decoder
            },
            aggregate=decoder_inputs,
        )

        return BayesianNetwork(
            variables=[latent, *embeddings, *unknowns, *concepts, mixing, observed],
            factors=[latent_cpd, *emb_encoders, *c_encoders, mixing_cpd, decoder_cpd],
        )
