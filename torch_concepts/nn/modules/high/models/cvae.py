"""Conditional Variational Autoencoder (CVAE), conditioned on a set of concepts.

The concepts are the condition ``c`` of the VAE. The joint distribution factorises
as ``p(c) p(z | c) p(x | z, c)``, and the guide is ``q(z | x, c)`` (the recognition
network of the paper). The prior ``p(z | c)`` can be replaced by a fixed ``N(0, I)``
with ``conditional_prior=False``. The prior, the guide and the decoder share one
learned embedding of the concepts.

The Gaussian stochastic neural network and the hybrid objective of the paper
(Sec. 4.2) are not implemented.

References:
    Sohn et al. "Learning Structured Output Representation using Deep
    Conditional Generative Models", NeurIPS 2015.
"""
from typing import List, Optional

import torch
import torch.nn as nn

from torch.distributions import Bernoulli, Normal, OneHotCategorical

import torch_concepts as pyc
from .....annotations import Annotations
from .....concept_graph import ConceptGraph
from .....distributions import Delta
from ...low.dense_layers import MLP
from ...low.priors import FixedPrior, LearnablePrior
from ...mid.inference.base import BaseInference
from ...mid.inference.pyro.variational import VariationalInference
from ...mid.graph.bayesian_network import BayesianNetwork
from ...mid.factors.cpd import ParametricCPD
from ...mid.variable import ConceptVariable, EmbeddingVariable
from ...mid.distributions import DEFAULT_DIST_KWARGS, spec_for
from ..base.graph import DirectedGraphModel


class ConceptEmbedding(nn.Module):
    """One learnable ``Linear(size_i, m)`` per concept.

    Concepts arrive concatenated on the last axis; the result is
    ``[..., n_concepts * m]``.

    Args:
        sizes (list of int): Width of each concept's value, in concatenation order:
            ``1`` for a binary or continuous concept, ``cardinality`` for a categorical
            one.
        embedding_size (int): Width ``m`` of every embedding.
    """

    def __init__(self, sizes: List[int], embedding_size: int):
        super().__init__()
        self.sizes = [int(s) for s in sizes]
        self.embeddings = nn.ModuleList(
            nn.Linear(size, embedding_size) for size in self.sizes
        )
        self.out_features = len(self.sizes) * embedding_size

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        weight = self.embeddings[0].weight
        parts = torch.split(concepts.to(weight.dtype), self.sizes, dim=-1)
        return torch.cat(
            [embed(part) for embed, part in zip(self.embeddings, parts)], dim=-1
        )


class ConditionedInput(nn.Module):
    """Join a feature vector with the embedded condition."""

    def __init__(self, embedder: ConceptEmbedding, encoder: Optional[nn.Module] = None):
        super().__init__()
        self.embedder = embedder
        self.encoder = encoder

    def forward(self, embeddings, concepts=None):
        features = embeddings if self.encoder is None else self.encoder(embeddings)
        if concepts is None:
            return features
        return torch.cat([features, self.embedder(concepts)], dim=-1)


class ConditionalVAE(DirectedGraphModel):
    """Conditional VAE whose condition is the set of concepts.

    Generative process ``p(c) p(z | c) p(input | z, c)``, trained as a VAE through a
    variational guide ``q(z | input, c)``. The decoder reads ``z`` and the embedded
    concepts, so intervening on a concept changes the generated output.

    Args:
        input_size (int or tuple): Shape of one observation (the generated variable).
        annotations (Annotations): Concept annotations (labels, cardinalities, types).
            Every concept is a conditioning variable; there are no task variables.
        encoder (nn.Module, optional): Feature extractor of the guide. It maps an
            observation (``input_size``) to features. The embedded concepts are appended
            to these features, and two linear layers predict the ``loc`` and ``scale``
            of ``z``. This model takes no ``backbone``: any feature extractor goes here.
            Defaults to the identity.
        decoder (nn.Module, optional): Maps ``latent_size + condition_size`` values to
            ``input_size`` values, which are the reconstruction (``input`` has a
            ``Delta`` distribution). Defaults to the identity.
        latent_size (int, optional): Dimensionality of ``z``. Defaults to ``64``.
        embedding_size (int, optional): Width ``m`` of the embedding of one concept
            (:class:`ConceptEmbedding`). Every concept has the same width ``m``,
            whatever its cardinality. Defaults to ``16``.
        conditional_prior (bool, optional): ``True`` uses the prior ``p(z | c)`` of the
            paper. ``False`` uses a fixed ``N(0, I)`` (see the note below). The guide
            is ``q(z | input, c)`` in both cases. Defaults to ``True``.
        prior_encoder (nn.Module, optional): Network of the prior ``p(z | c)``. It maps
            the embedded concepts (``condition_size``) to features, from which two
            linear layers predict ``loc`` and ``scale``. Defaults to an ``MLP``
            configured by ``prior_net_kwargs``. Unused when ``conditional_prior`` is
            False.
        prior_net_kwargs (dict, optional): Arguments of the default ``MLP``:
            ``hidden_size`` (default ``latent_size``), ``n_layers``, ``activation``,
            ``dropout``. Ignored when ``prior_encoder`` is given.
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

    Attributes:
        condition_size (int): Width of the embedded concepts,
            ``n_concepts * embedding_size``.
        condition_embedding (ConceptEmbedding): The embeddings of the concepts, shared
            by decoder, guide and prior.

    Note:
        The model does not predict the concepts from the input. The concept loss fits the
        marginal ``p(c)``, so the concept accuracy after training is that of the majority
        class and cannot be compared with the accuracy of a concept bottleneck model.

        With ``conditional_prior=True`` the KL term may vanish because the guide ignores
        ``input`` and matches the learned prior. ``z`` then has no information about the
        input (posterior collapse). ``KLDivergenceLoss(free_bits=...)`` sets a minimum for
        the KL of each latent dimension. ``conditional_prior=False`` gives the KL a fixed
        target.

        A concept with a ``MultivariateNormal`` distribution (set through
        ``variable_distributions``) requires ``plate=False``.

    Example:
        >>> import torch
        >>> from torch_concepts.annotations import Annotations
        >>> from torch_concepts.nn import ConditionalVAE, MLP
        >>>
        >>> ann = Annotations(labels=['digit', 'color'], cardinalities=[10, 2],
        ...                   types=['categorical', 'categorical'])
        >>> condition = len(ann.labels) * 8  # n_concepts * embedding_size
        >>> model = ConditionalVAE(
        ...     input_size=784, annotations=ann,
        ...     encoder=MLP(784, 128, 32),
        ...     # The decoder's output is the reconstruction, unactivated.
        ...     decoder=MLP(32 + condition, 128, 784),
        ...     latent_size=32, embedding_size=8,
        ... )  # doctest: +SKIP
        >>> # The guide reads the concepts, so the query must contain their values.
        >>> c = torch.tensor([[3, 1]])
        >>> query = model.prepare_query({'concepts': {'c': c}})  # doctest: +SKIP
        >>> out = model(query=query, input=torch.rand(1, 784))  # doctest: +SKIP

    See Also:
        - :obj:`~torch_concepts.nn.ConceptBottleneckVAE`: VAE that predicts the concepts
          from ``z``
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
        conditional_prior: bool = True,
        prior_encoder: nn.Module = None,
        prior_net_kwargs: Optional[dict] = None,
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
        self.conditional_prior = bool(conditional_prior)
        self.encoder = encoder if encoder is not None else nn.Identity()
        self.decoder = decoder if decoder is not None else nn.Identity()

        self.condition_size = len(self.concept_names) * embedding_size
        # Network of p(z | c), over the embedded concepts.
        self.prior_encoder = None
        if self.conditional_prior:
            self.prior_encoder = prior_encoder or MLP(
                self.condition_size,
                **{"hidden_size": self.latent_size, **(prior_net_kwargs or {})},
            )

        self.pgm = self._build_model()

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
            f"conditional_prior={self.conditional_prior}, "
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

        The concepts are modelled as mutually independent: ``p(c)`` is the product of
        one marginal per concept.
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
        """Query every variable of the model, with the concepts always observed.

        The concepts have their ground truth at every ``step``, including validation
        and test, because the guide ``q(z | input, c)`` reads them. All other
        variables are ``None``.
        """
        return {
            **{name: None for name in self.pgm.variables},
            **self.fully_observed_query(batch['concepts']['c']),
        }

    # ------------------------------------------------------------------
    # Model assembly
    # ------------------------------------------------------------------
    def _build_guide(self) -> ParametricCPD:
        """The variational posterior ``q(z | input, c)``, a Normal CPD on ``z``.

        The trunk of the CPD, i.e. the network shared by its parameters, concatenates
        the output of ``encoder`` with the embedded concepts. ``loc`` and ``scale`` are
        two linear readouts of the result.
        """
        z = self.pgm.variables["z"]
        observed = self.pgm.variables["input"]

        # Width of the encoder's output, measured with a dry run if not declared.
        width = getattr(self.encoder, "out_features", None)
        if width is None:
            with torch.no_grad():
                width = self.encoder(torch.zeros(1, *observed.shape)).shape[-1]
        # The condition's variables, in the order they are concatenated.
        conditioning = [v for v in self.pgm.variables.values()
                        if isinstance(v, ConceptVariable)]
        width = int(width) + self.condition_size
        return ParametricCPD(
            variable=z,
            distribution=Normal,
            parents=[observed, *conditioning],
            trunk=ConditionedInput(self.condition_embedding, encoder=self.encoder),
            parametrization={
                "loc": nn.Linear(width, z.size),
                "scale": nn.Sequential(nn.Linear(width, z.size), nn.Softplus()),
            },
        )

    def _build_model(self) -> BayesianNetwork:
        """Assemble the CVAE Bayesian network.

        The factors are one learnable marginal per concept variable, the prior over
        ``z``, and the decoder. The decoder reads ``z`` followed by one block of width
        ``embedding_size`` per concept. The blocks follow the order of the concept
        variables, which is the annotation order when ``plate=False``.
        """
        # --- variables ---
        observed = EmbeddingVariable("input", shape=self.input_size)
        latent = EmbeddingVariable("z", size=self.latent_size)
        concepts = self.build_concept_variables(self.concept_names, plate_name="concepts")

        # One embedding per concept. A variable that groups several concepts gives
        # one entry per concept, in the order its values are concatenated.
        self.condition_embedding = ConceptEmbedding(
            sizes=[cvar.member_size for cvar in concepts for _ in cvar.members],
            embedding_size=self.embedding_size,
        )

        # --- factors ---
        # p(z | c): the embedded concepts, `prior_encoder`, then one readout per
        # parameter.
        if self.conditional_prior:
            prior_width = getattr(self.prior_encoder, "out_features", None)
            if prior_width is None:
                with torch.no_grad():
                    prior_width = self.prior_encoder(
                        torch.zeros(1, self.condition_size)).shape[-1]
            latent_cpd = ParametricCPD(
                variable=latent,
                distribution=Normal,
                parents=[*concepts],
                trunk=pyc.nn.Sequential(self.condition_embedding, self.prior_encoder),
                parametrization={
                    "loc": nn.Linear(prior_width, latent.size),
                    "scale": nn.Sequential(
                        nn.Linear(prior_width, latent.size), nn.Softplus()
                    ),
                },
            )
        else:
            # p(z) = N(0, I), not learned.
            latent_cpd = ParametricCPD(
                latent,
                Normal,
                parents=[],
                parametrization={
                    "loc": FixedPrior(torch.zeros(self.latent_size)),
                    "scale": FixedPrior(torch.ones(self.latent_size)),
                },
            )
        # p(c): one learnable marginal per concept, fitted by the concept loss.
        # `param_sizes` gives the number of values of each parameter: the `scale_tril`
        # of a MultivariateNormal needs size * (size + 1) // 2, and every other
        # parameter one per element.
        def prior_heads(variable) -> dict:
            sizes = spec_for(self.variable_distributions[variable.type]).param_sizes
            if "loc" not in sizes:
                # Discrete (probs/logits) or Delta (value) — a single head, and
                # every candidate parameter has the same width.
                return {"first": LearnablePrior(variable.size), "second": None}
            scale_param = next(param for param in sizes if param != "loc")
            return {
                "first": LearnablePrior(sizes["loc"](variable.size)),
                "second": LearnablePrior(sizes[scale_param](variable.size)),
            }

        concept_cpds = [
            self.concept_cpd(cvar, parents=[], **prior_heads(cvar))
            for cvar in concepts
        ]

        decoder_cpd = ParametricCPD(
            variable=observed,
            distribution=Delta,
            parents=[latent, *concepts],
            # ConditionedInput concatenates `z` with the embedded concepts.
            parametrization={
                "value": pyc.nn.Sequential(
                    ConditionedInput(self.condition_embedding), self.decoder
                ),
            },
        )

        return BayesianNetwork(
            variables=[latent, *concepts, observed],
            factors=[latent_cpd, *concept_cpds, decoder_cpd],
        )

