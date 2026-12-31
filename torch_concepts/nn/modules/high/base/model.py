"""Base model class for concept-based neural networks.

This module defines the abstract BaseModel class, the parent of the high-level
models. It stores the concept annotations and the backbone, builds the concept
variables, and selects the inference engine. A model is a regular ``nn.Module``
by default, and a PyTorch Lightning module with ``lightning=True``.

See Also:
    - ``torch_concepts.nn.modules.high.base.learner.BaseLearner``: Lightning training
      logic
    - :class:`~torch_concepts.nn.ConceptBottleneckModel`: a concrete model
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Mapping, Dict, Type, Union
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F

from .....annotations import Annotations
from .....tensor import AnnotatedTensor
from ...utils import with_training_mode
from ...outputs import InferenceOutput
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.sequential import Sequential
from ...mid.distributions import DEFAULT_DIST_KWARGS
from ...mid.variable import ConceptVariable, EmbeddingVariable

class BaseModel(nn.Module, ABC):
    """Abstract base class for concept-based models.

    Stores the concept annotations and the backbone, and runs the queries on the
    probabilistic graphical model (PGM) that each subclass builds in ``self.pgm``.

    BaseModel supports two usage modes controlled by the `lightning` parameter:

    **Mode 1: Standard PyTorch Module (lightning=False, default)**
    
    Initialize model without lightning=True for full manual control.
    You define the training loop, optimizer, and loss function externally.
    
    **Mode 2: PyTorch Lightning Module (lightning=True)**
    
    Initialize model with lightning=True, loss, optim_class, and optim_kwargs 
    for automatic training via PyTorch Lightning Trainer.

    Args:
        input_size (int or tuple): Shape of the raw input: an int for flat features, or
            a tuple (e.g. ``(C, H, W)``) when a backbone consumes structured data.
        annotations (Annotations): Concept annotations: the names, cardinalities and
            types of the concepts.
        lightning (bool, optional): If True, adds Lightning training capabilities
            (BaseLearner mixin). ``loss`` and the arguments after it configure the
            training and are accepted only in this case. If False, works as a pure
            PyTorch module. Defaults to ``False``.
        variable_distributions (Mapping, optional): Distribution family of each concept
            type, mapping ``'binary'``, ``'categorical'`` or ``'continuous'`` to a
            ``torch.distributions`` class (e.g. ``{'binary': RelaxedBernoulli}``). The
            conditional probability distributions (CPDs) of the concepts of that type
            use this family. Types left out keep the default of the model, the class
            attribute :attr:`variable_distributions`. Defaults to None.
        variable_dist_kwargs (Mapping, optional): Keyword arguments of each distribution
            family, mapping a ``torch.distributions`` class to its kwargs (e.g.
            ``{RelaxedBernoulli: {'temperature': 0.7}}`` to change the relaxation
            temperature). Families left out keep the default of the model, the class
            attribute :attr:`variable_dist_kwargs`. Defaults to None.
        backbone (nn.Module, optional): Module mapping the raw input (``input_size``) to
            the ``latent`` representation (``latent_size``). It runs *inside* the PGM as
            the ``latent | input`` CPD. Can be any ``nn.Module`` (e.g. ResNet, ViT,
            MLP). If None, defaults to ``nn.Identity`` (``latent`` equals the raw
            input). Defaults to None.
        latent_size (int, optional): Dimensionality of the ``latent`` variable (the
            backbone's output). Inferred from ``backbone.out_features`` when the
            backbone exposes it (e.g. :class:`~torch_concepts.Backbone`); otherwise
            required. Defaults to ``input_size`` when no backbone is used.
        plate (bool, optional): Layout of the concept variables. ``None`` (default) and
            ``True`` group the concepts of the same type and cardinality into a single
            variable, called a plate. ``False`` builds one variable per concept.
        loss (nn.Module, optional): Loss function for training, called as
            ``loss(output, target, model)`` (e.g.
            :class:`~torch_concepts.nn.ConceptLoss`, which applies plain PyTorch losses
            to each concept type).
        metrics (ConceptMetrics, optional): Metrics for evaluation. They are cloned for
            the train, validation and test splits.
        optim_class (torch.optim.Optimizer, optional): Optimizer class (not instance),
            e.g. ``torch.optim.AdamW``.
        optim_kwargs (dict, optional): Keyword arguments for the optimizer, e.g.
            ``{'lr': 0.001, 'weight_decay': 1e-4}``.
        scheduler_class (torch.optim.lr_scheduler._LRScheduler, optional): Learning rate
            scheduler class, e.g. ``StepLR`` or ``CosineAnnealingLR``.
        scheduler_kwargs (dict, optional): Keyword arguments for the scheduler. Include
            the ``'monitor'`` key for ``ReduceLROnPlateau``.
        scale_concepts (bool, optional): Whether to train on scaled continuous concepts
            when the batches provide a scaler for them. Metrics are computed on the
            original scale in both cases. Defaults to ``True``.

    Attributes:
        supported_concept_types (frozenset): Class-level declaration of which concept
            types this model supports. An empty set means no restriction. Concrete
            models set this to e.g. ``frozenset({"binary", "categorical"})``. The
            recognized strings are the keys of
            :attr:`~torch_concepts.annotations.Annotations.type_groups`: ``"binary"``,
            ``"categorical"``, ``"continuous"``.
        concept_annotations (Annotations): Concept-axis annotations for each concept.
        concept_names (List[str]): List of concept variable names from annotations.
        backbone (nn.Module): Module mapping the raw input to the ``latent`` variable
            (``nn.Identity`` if none was provided). Runs inside the PGM as the
            ``latent | input`` CPD.
        input_size (int or tuple): Shape of the raw input (the PGM's ``input`` node).
        latent_size (int): Dimensionality of the ``latent`` variable (input to the
            concept encoders).

    Note:
        - Subclasses must build ``self.pgm`` in their ``__init__`` and then call
          :meth:`setup_inference`.
        - Subclasses can redefine the class attributes :attr:`variable_distributions`
          and :attr:`variable_dist_kwargs` to change the default distribution family
          of a concept type.

    Example:
        The model picks a distribution for each concept from its type; override a
        whole type with ``variable_distributions``:

        >>> import torch
        >>> import torch.nn as nn
        >>> from torch.distributions import Bernoulli, RelaxedBernoulli
        >>> from torch_concepts.nn import ConceptBottleneckModel
        >>> from torch_concepts.annotations import Annotations
        >>>
        >>> ann = Annotations(
        ...     labels=['c1', 'c2', 'task'],
        ...     cardinalities=[1, 1, 1],
        ...     types=['binary', 'binary', 'binary'],
        ... )
        >>>
        >>> # Option 1: let the model pick distributions from each concept's type
        >>> model = ConceptBottleneckModel(
        ...     input_size=10, annotations=ann, task_names=['task']
        ... )
        >>> model.variable_distributions['binary'] is Bernoulli
        True
        >>>
        >>> # Option 2: override how this model models a whole type
        >>> model = ConceptBottleneckModel(
        ...     input_size=10, annotations=ann, task_names=['task'],
        ...     variable_distributions={'binary': RelaxedBernoulli},
        ... )
        >>>
        >>> # Manual training loop
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        >>> loss_fn = nn.BCEWithLogitsLoss()
        >>> x = torch.randn(32, 10)
        >>> y = torch.randint(0, 2, (32, 3)).float()
        >>> 
        >>> for epoch in range(3):
        ...     optimizer.zero_grad()
        ...     out = model(query=['c1', 'c2', 'task'], input=x)
        ...     loss = loss_fn(out.logits, y)
        ...     loss.backward()
        ...     optimizer.step()

    See Also:
        - :class:`~torch_concepts.nn.ConceptBottleneckModel`: a concrete model
        - ``torch_concepts.nn.modules.high.base.learner.BaseLearner``: Lightning
          training logic
        - :class:`~torch_concepts.Annotations`: concept annotation container
    """

    supported_concept_types: frozenset = frozenset()

    #: Distribution family that the CPDs of each concept type use
    #: (``'binary'`` / ``'categorical'`` / ``'continuous'``). The constructor
    #: argument of the same name overrides it for one instance.
    variable_distributions: Dict[str, Type] = {
        "binary": torch.distributions.Bernoulli,
        "categorical": torch.distributions.OneHotCategorical,
        "continuous": torch.distributions.Normal,
    }
    #: Default keyword arguments per distribution class (e.g. relaxation temperature).
    variable_dist_kwargs: Dict[Type, dict] = dict(DEFAULT_DIST_KWARGS)

    def __new__(cls, *args, lightning: bool = False, **kwargs):
        """Create instance with BaseLearner mixin for Lightning training.
        
        This method dynamically creates a combined class that includes
        BaseLearner when lightning=True.
        
        Args:
            lightning (bool, optional): If True, adds BaseLearner mixin for Lightning
                training. If False, returns a pure PyTorch module without Lightning
                integration. Defaults to ``False``.

        Returns:
            BaseModel: Instance of the combined class with BaseLearner mixin.
        """
        combined_class = with_training_mode(cls, lightning)
        instance = object.__new__(combined_class)
        instance._lightning_enabled = lightning
        return instance

    def __init__(
        self,
        input_size: int,
        annotations: Annotations,
        variable_distributions: Optional[Mapping] = None,
        variable_dist_kwargs: Optional[Mapping] = None,
        backbone: Optional[nn.Module] = None,
        latent_size: Optional[int] = None,
        lightning: bool = False,  # Consumed by __new__, included for signature
        plate: Optional[bool] = None,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)

        # Per-instance overrides of the model's distribution policy: the per-type
        # distribution and the per-distribution kwargs (e.g. relaxation temperature).
        if variable_distributions is not None:
            self.variable_distributions = {**self.variable_distributions, **variable_distributions}
        if variable_dist_kwargs is not None:
            self.variable_dist_kwargs = {**self.variable_dist_kwargs, **variable_dist_kwargs}

        # Plate preference used by the level factories: None/True groups
        # homogeneous concepts into the minimum number of plates, False gives one
        # variable per concept.
        self.plate = plate

        self._setup_annotations(annotations)
        self._setup_backbone(backbone, input_size, latent_size)

    def _setup_annotations(self, annotations: Optional[Annotations]) -> None:
        """Store :attr:`concept_annotations` and :attr:`concept_names`.

        Rejects concept types this model cannot handle.
        """
        if annotations is None:
            return

        self.concept_annotations = annotations
        self.concept_names = self.concept_annotations.labels

        # Reject annotations that contain concept types this model cannot handle.
        self._validate_concept_types()

    # ------------------------------------------------------------------
    # Level factories (plate grouping) — shared by all concept models
    # ------------------------------------------------------------------
    def _plate_groups(self, names: List[str]) -> list:
        """Partition ``names`` into homogeneous ``(type, cardinality)`` groups.

        Returns ``[((type, cardinality), [names]), ...]`` in first-appearance
        order, with one entry per distinct ``(type, cardinality)``. The members of
        a plate share type and cardinality, so this is the **minimum** number of
        plates that can cover ``names``. For example, 10 binary concepts and 10
        categorical concepts of equal cardinality give 2 groups.
        """
        axis = self.concept_annotations
        groups: Dict[tuple, List[str]] = {}
        for n in names:
            c = axis.concept(n)
            groups.setdefault((c.type, c.cardinality), []).append(n)
        return list(groups.items())

    def _plate_layout(self, names: List[str], plate_name: str) -> list:
        """Resolve how a level is laid out, shared by the variable factories.

        Returns a list of ``(kind, name, members)`` where ``kind`` is ``"plate"``
        or ``"individual"``. Honours the ``plate`` preference (:attr:`plate`):

        * ``None`` (default) / ``True`` — group homogeneous concepts into the
          minimum number of plates; even a lone concept becomes a single-member
          plate, so the level is always a list of plates and ``plate_name`` is
          always used.
        * ``False`` — no plates: one individual variable per concept, named after
          the concept.

        A single plate keeps the bare ``plate_name``; multiple plates are suffixed
        with their ``type`` and ``cardinality`` (e.g. ``concepts_binary_1``) so the
        names are unique.
        """
        if self.plate is False:
            return [("individual", n, [n]) for n in names]
        # None / True: always plates (a lone concept is a single-member plate).
        groups = self._plate_groups(names)
        single = len(groups) == 1
        return [
            ("plate", plate_name if single else f"{plate_name}_{ctype}_{card}", members)
            for (ctype, card), members in groups
        ]

    def _make_concept_plate(self, members: List[str], name: str) -> ConceptVariable:
        """A single plate :class:`ConceptVariable` over homogeneous ``members``."""
        c0 = self.concept_annotations.concept(members[0])
        return ConceptVariable(
            name=name,
            members=list(members),
            type=c0.type,
            size=c0.cardinality,
        )

    def _make_concept_variable(self, name: str) -> ConceptVariable:
        """A single (non-plate) :class:`ConceptVariable` for concept ``name``."""
        c = self.concept_annotations.concept(name)
        return ConceptVariable(
            name=c.name,
            type=c.type,
            size=c.cardinality,
        )

    def build_concept_variables(self, names: List[str], plate_name: str) -> List[ConceptVariable]:
        """Build the concept variable(s) for a set of concepts, as a list of ``ConceptVariable``.

        By default (``plate`` ``None``/``True``) the concepts of the same type and
        cardinality are grouped into one plate, a :class:`ConceptVariable` with one
        member per concept. A concept whose type and cardinality are unique is a
        plate with one member. A single plate is named ``plate_name``. Several
        plates are named ``{plate_name}_{type}_{cardinality}`` (e.g.
        ``concepts_binary_1``). With ``plate=False`` each concept is an individual
        variable named after itself.
        """
        out: List[ConceptVariable] = []
        for kind, name, members in self._plate_layout(names, plate_name):
            if kind == "plate":
                out.append(self._make_concept_plate(members, name))
            else:
                out.append(self._make_concept_variable(name))
        return out

    def build_concept_embedding_variables(
        self,
        names: List[str],
        embedding_size: int,
        plate_name: str,
        name_fmt: str = "{}_embedding",
    ) -> List[EmbeddingVariable]:
        """Build the per-concept state-embedding variable(s), aligned with the concepts.

        Each concept contributes ``cardinality`` state embeddings of width
        ``embedding_size``. The concepts are grouped as in
        :meth:`build_concept_variables`. For the same ``names``, element ``i`` of
        this list therefore holds the embeddings of the concepts in element ``i`` of
        that list. The list contains:

        * for a plate of ``k`` concepts, one :class:`EmbeddingVariable` of shape
          ``(k * cardinality, embedding_size)``, the state embeddings of its members
          stacked into one matrix;
        * with ``plate=False``, one ``EmbeddingVariable`` per concept of shape
          ``(cardinality, embedding_size)``, named via ``name_fmt``.

        ``plate_name`` must differ from the ``plate_name`` of the concepts, since the
        variables of a model have unique names. Embeddings that do not belong to a
        concept (``input``, ``latent``) are built directly with
        :class:`EmbeddingVariable`.
        """
        out: List[EmbeddingVariable] = []
        for kind, name, members in self._plate_layout(names, plate_name):
            if kind == "plate":
                c0 = self.concept_annotations.concept(members[0])
                shape = (len(members) * c0.cardinality, embedding_size)
            else:
                name = name_fmt.format(name)
                c = self.concept_annotations.concept(members[0])
                shape = (c.cardinality, embedding_size)
            out.append(EmbeddingVariable(name, shape=shape))
        return out

    def _setup_backbone(
        self,
        backbone: Optional[nn.Module],
        input_size: int,
        latent_size: Optional[int],
    ) -> None:
        """Store the backbone (raw input → latent) and resolve the sizes.

        The backbone maps whatever the dataloader provides (``input_size``) to the
        ``latent`` representation (``latent_size``); it runs *inside* the PGM as the
        ``latent | input`` CPD. When no backbone is given it defaults to
        ``nn.Identity`` (so :attr:`backbone` is always callable) and ``latent_size``
        falls back to ``input_size``. With a custom backbone, ``latent_size``
        is taken from the backbone's ``out_features`` when it exposes one
        (e.g. :class:`~torch_concepts.Backbone`, ``nn.Linear``); otherwise it
        must be passed explicitly.
        """
        self.input_size = input_size
        if backbone is not None:
            self._backbone = backbone
            self.latent_size = latent_size or getattr(backbone, 'out_features', None)
            if self.latent_size is None:
                raise ValueError(
                    "Pass `latent_size` when the `backbone` does not expose "
                    "`out_features`."
                )
        else:
            self._backbone = nn.Identity()
            self.latent_size = latent_size or input_size
            if not isinstance(self.latent_size, int):
                raise ValueError(
                    "Without a `backbone` the latent equals the raw input, so "
                    f"`input_size` must be an int; got {self.latent_size!r}. Add a "
                    "`backbone` to map multi-dimensional inputs to a vector latent."
                )

    @property
    def inference(self):
        """Return the active inference engine based on train/eval mode.

        When ``self.training`` is True (after ``.train()``), returns
        ``self.train_inference``.  When False (after ``.eval()``),
        returns ``self.eval_inference``.  This mirrors PyTorch and
        Lightning conventions so that calling ``.train()`` / ``.eval()``
        automatically selects the correct engine.

        Returns:
            BaseInference: The currently active inference engine.
        """
        if self.training and self.train_inference is not None:
            return self.train_inference
        return self.eval_inference

    def _validate_concept_types(self) -> None:
        """Raise if the annotations contain concept types this model does not support.

        Does nothing when :attr:`supported_concept_types` is empty (no restriction).
        The types come from :attr:`torch_concepts.Annotations.type_groups`.
        """
        if not self.supported_concept_types:
            return
        groups = self.concept_annotations.type_groups
        unsupported = [
            (type_name, group["labels"])
            for type_name, group in groups.items()
            if group["labels"] and type_name not in self.supported_concept_types
        ]
        if unsupported:
            details = "; ".join(
                f"{t}: {names}" for t, names in unsupported
            )
            raise ValueError(
                f"{type(self).__name__} only supports "
                f"{sorted(self.supported_concept_types)} concept types, but the "
                f"annotations contain: {details}."
            )

    def setup_inference(
        self,
        inference=None,
        inference_kwargs=None,
        train_inference=None,
        train_inference_kwargs=None,
    ):
        """Set up, or later replace, the evaluation and training inference engines.

        Subclasses call it at construction, once ``self.pgm`` is built. Call it
        again to change the engines of an existing model. In that case an engine
        whose class is ``None`` keeps its current instance, and the keyword
        arguments given for it are ignored.

        Args:
            inference (type, optional): Class of the evaluation engine. Required at
                construction.
            inference_kwargs (dict, optional): Keyword arguments of the evaluation
                engine.
            train_inference (type, optional): Class of the training engine. At
                construction it defaults to ``inference``.
            train_inference_kwargs (dict, optional): Keyword arguments of the training
                engine. They do not default to ``inference_kwargs``.
        """
        if inference is not None:
            self.eval_inference = inference(self.pgm, **(inference_kwargs or {}))
        # First setup: train falls back to the eval class. Later swaps: replace
        # the train engine only when a class is passed explicitly.
        first_setup = not hasattr(self, "train_inference")
        train_inference_cls = train_inference or (inference if first_setup else None)
        if train_inference_cls is not None:
            self.train_inference = train_inference_cls(
                self.pgm,
                **(train_inference_kwargs or {}),
            )

    def __repr__(self):
        backbone_name = self.backbone.__class__.__name__
        fields = f"backbone={backbone_name}"
        if getattr(self, "input_size", None) is not None:
            fields += f", input_size={self.input_size}"
        if getattr(self, "latent_size", None) is not None:
            fields += f", latent_size={self.latent_size}"
        if getattr(self, "concept_annotations", None) is not None:
            fields += f", n_concepts={len(self.concept_annotations.labels)}"
        if getattr(self, "plate", None) is not None:
            fields += f", plate={self.plate}"
        return f"{self.__class__.__name__}({fields})"

    @property
    def backbone(self) -> nn.Module:
        """The backbone mapping raw input to the latent representation.

        Maps whatever the dataloader provides (``input_size``) to the ``latent``
        variable (``latent_size``); inside the PGM it is the ``latent | input`` CPD.
        Defaults to ``nn.Identity`` when no backbone was provided, so it is always
        callable.

        Returns:
            nn.Module: Backbone module (e.g., ResNet, ViT, MLP) or ``nn.Identity``.
        """
        return self._backbone

    # TODO: add decoder?
    # @property
    # def encoder(self) -> nn.Module:
    #     """The decoder mapping back to the input space.

    #     Returns:
    #         nn.Module: Decoder network.
    #     """
    #     return self._encoder

    def forward(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
        evidence: Optional[Dict[str, torch.Tensor]] = None,
        input: Optional[torch.Tensor] = None,
        **inference_kwargs,
    ) -> InferenceOutput:
        """Query the model through its active inference engine.

        The engine is selected by ``self.training`` (toggled by ``.train()`` /
        ``.eval()``). The result is keyed by *quantity*, the name of a distribution
        parameter. ``out.logits`` (equivalently ``out.params['logits']``) is one
        annotated tensor with the logits of all the queried concepts that report
        them. It is sliced by name, as in ``out.logits['c1']``. A concept with a
        ``Normal`` distribution is found under ``out.loc`` and ``out.scale``.

        Args:
            query (List[str] or Dict[str, torch.Tensor or None]): Names of the concepts
                or variables to query. A dict maps each name to its ground truth, or to
                ``None``. Engines with teacher forcing (``p_int > 0``) use the values as
                ground truth. Engines that estimate a probability (e.g.
                :class:`~torch_concepts.nn.RejectionSampling`) require them, and return
                in ``out.probabilities`` their probability given the evidence.
            evidence (Dict[str, torch.Tensor], optional): Evidence dict mapping variable
                names to observed tensors.
            input (torch.Tensor, optional): Raw input tensor, observed as
                ``evidence['input']``.
            **inference_kwargs: Further arguments of the ``query`` method of the engine.

        Returns:
            InferenceOutput: ``params``/``samples``/``probabilities`` from the engine.
        """
        if evidence is None:
            evidence = {}
        if input is not None:
            evidence['input'] = input

        return self.inference.query(query=query, evidence=evidence, **inference_kwargs)

    @functools.cached_property
    def _query_plan(self):
        """Per-concept-variable assembly recipe, computed once (the PGM structure
        is fixed after construction).

        Returns a list ``[(variable_name, [(gt_col_index, cardinality), ...]), ...]``
        over the concept variables only — a plate contributes one entry whose member
        list has all its members, an individual concept contributes a single-member
        entry. :meth:`fully_observed_query` applies this without re-deriving structure or
        touching non-concept variables, keeping per-query cost at ``O(n_query)``.
        """
        axis = self.concept_annotations
        return [
            (var.name, [(axis.get_index(m), axis.concept(m).cardinality) for m in var.members])
            for var in self.pgm.variables.values()
            if isinstance(var, ConceptVariable)
        ]

    @functools.cached_property
    def _query_segments(self):
        """Precompute the gather/one-hot plan used by :meth:`fully_observed_query`.

        Run-length-encodes each concept variable's members (from :attr:`_query_plan`)
        into segments, in member order: a maximal run of consecutive cardinality-1
        members (binary and/or continuous, which need no expansion) is merged into
        one ``'plain'`` segment fetched with a single vectorized gather; each
        cardinality>1 member (categorical) becomes its own ``'onehot'`` segment.
        Computed once and cached, since the PGM structure is fixed after construction.

        Returns:
            dict[str, list[tuple]]: Map from concept variable name to its ordered
            list of segments. Each segment is one of:

            - ``('plain', index_tensor)`` — a :class:`torch.LongTensor` of
              ground-truth column indices to gather directly (no expansion).
            - ``('onehot', (index, cardinality))`` — a single ground-truth column
              index and its number of classes, to be one-hot encoded.
        """
        segments = {}
        for name, members in self._query_plan:
            var_segments = []
            run = []
            for i, card in members:
                if card == 1:
                    run.append(i)
                    continue
                if run:
                    var_segments.append(('plain', torch.tensor(run, dtype=torch.long)))
                    run = []
                var_segments.append(('onehot', (i, card)))
            if run:
                var_segments.append(('plain', torch.tensor(run, dtype=torch.long)))
            segments[name] = var_segments
        return segments

    def fully_observed_query(self, ground_truth: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Build the teacher-forcing query from full concept ground truth.

        Assembles, for every concept variable in the PGM, the tensor the inference
        engine should force it to during a fully-observed pass (e.g. teacher forcing
        in training/eval). Each variable's tensor is built from :attr:`_query_segments`:
        binary/continuous columns are gathered directly, categorical columns are
        one-hot encoded. Evidence (the raw input) is supplied separately by the caller.

        Args:
            ground_truth: Batch concept ground truth of shape ``(batch, n_concepts)``,
                integer-coded, with columns ordered as in ``concept_annotations.labels``.
                The columns of an :class:`AnnotatedTensor` are matched by name
                instead, so they can come in any order.

        Returns:
            dict[str, torch.Tensor]: Map from concept variable name to its query
            tensor, keyed for lookup via ``query.get(variable.name)``.
        """
        # By name, not position: the batch may order (or hold more) concepts.
        if isinstance(ground_truth, AnnotatedTensor):
            ground_truth = ground_truth[self.concept_annotations].tensor
        raw = ground_truth
        query = {}
        for name, segments in self._query_segments.items():
            if len(segments) == 1 and segments[0][0] == 'plain':
                query[name] = raw[..., segments[0][1]].float()
                continue
            pieces = []
            for kind, payload in segments:
                if kind == 'plain':
                    pieces.append(raw[..., payload].float())
                else:
                    i, card = payload
                    pieces.append(F.one_hot(raw[..., i].long(), card).float())
            query[name] = torch.cat(pieces, dim=-1)
        return query

    def prepare_query(self, batch: Dict, step='train') -> Dict:
        """Build the query of a training or evaluation step from a batch.

        The query contains every concept, with its ground truth at ``'train'`` and
        with ``None`` otherwise. The ground truth has an effect only with a training
        engine that applies teacher forcing (``p_int > 0``), such as
        ``VariationalInference`` or ``IndependentInference``. Override to observe a
        subset, or to read other batch entries::

            q = self.fully_observed_query(batch['concepts']['c'])
            return {n: (v if n in KEEP else None) for n, v in q.items()}

        Args:
            batch (dict):
                ``{'inputs': {...}, 'concepts': {'c': AnnotatedTensor, ...}, ...}`` —
                under the learner, with inputs and concepts already scaled.
            step (str): One of ``'train'``, ``'val'`` or ``'test'``.
        """
        query = self.fully_observed_query(batch['concepts']['c'])
        return query if step == 'train' else {name: None for name in query}

    def prepare_evidence(self, batch: Dict, step='train') -> Dict:
        """Build the evidence of a training or evaluation step from a batch.

        The evidence is the input only (``{"input": batch['inputs']['x']}``).
        Override to supply additional observed (non-concept) variables, per
        ``step`` if they differ between training and evaluation.
        """
        return {"input": batch['inputs']['x']}

    def prepare_target(self, batch: Dict) -> Dict:
        """The ``target`` a loss receives, built from a batch.

        By default it contains the batch inputs (``'x'``, ...) and, under ``'c'``,
        the concept ground truth: an :class:`AnnotatedTensor` with one column per
        concept. Losses and metrics match it to the predictions by name. Override to
        organize the target for a model (e.g. supervise only the tasks).

        Args:
            batch (dict):
                ``{'inputs': {...}, 'concepts': {'c': AnnotatedTensor, ...}, ...}`` —
                under the learner, with inputs and concepts already scaled.

        Returns:
            dict: ``{**batch['inputs'], 'c': concept-space AnnotatedTensor}``.
        """
        return {**batch['inputs'], 'c': batch['concepts']['c']}
