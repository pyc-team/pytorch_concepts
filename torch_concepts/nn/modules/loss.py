"""Loss functions for concept-based models."""
import inspect
import warnings
from typing import List, Optional, Union, Dict, Sequence, Mapping
import torch
import torch.distributions as dist
import torch.nn.functional as F
from torch import nn

from .utils import TYPES, by_type, check_collection
from .outputs import (CONTINUOUS_QUANTITIES, DISCRETE_QUANTITIES, InferenceOutput,
                      resolve_quantity, supervised_subset)
from ..functional import concept_orthogonality
from ...concept_graph import ConceptGraph
from ...tensor import AnnotatedTensor


def _get_forward_signature(module: nn.Module):
    """Introspect forward() to get accepted parameter names and whether it has **kwargs.
    
    Returns:
        Tuple[set, bool]: (set of parameter names, has_var_keyword)
    """
    params = inspect.signature(module.forward).parameters
    names = set()
    has_var_keyword = False
    for name, param in params.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
        else:
            names.add(name)
    return names, has_var_keyword


def _filter_kwargs(kwargs: dict, accepted: set, has_var_keyword: bool) -> dict:
    """The subset of ``kwargs`` that a term's ``forward`` declares, or all of them
    if it takes ``**kwargs``."""
    if has_var_keyword:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in accepted}


def _unique_names(terms) -> List[str]:
    """Class name per term, with a numeric suffix where one class appears twice."""
    names = [type(t).__name__ for t in terms]
    unique = []
    for i, name in enumerate(names):
        if names.count(name) > 1:
            unique.append(f"{name}_{names[:i].count(name)}")
        else:
            unique.append(name)
    return unique


def _plain(tensor):
    """``tensor`` without its annotation, which would slow down every ``torch.*``
    call inside a term."""
    return getattr(tensor, "tensor", tensor)


def _normalize_loss_terms(terms, weights):
    """Normalize loss terms and weights to consistent list form.
    
    A ``None`` entry in ``terms`` is dropped together with its weight.

    Args:
        terms: A single nn.Module, a list of nn.Module (entries may be None),
            or None.
        weights: A list of floats, one per entry of ``terms``, or None.

    Returns:
        Tuple of (list_of_modules, list_of_weights), or (None, None) if terms is None.
    """
    if terms is None:
        return None, None
    if isinstance(terms, nn.Module):
        terms = [terms]
    if not isinstance(terms, (list, tuple)):
        raise TypeError(
            f"Loss terms must be an nn.Module or a list of nn.Module, got {type(terms)}"
        )
    if weights is None:
        weights = [1.0] * len(terms)
    if len(weights) != len(terms):
         raise ValueError(
            f"Number of weights ({len(weights)}) must match "
            f"number of loss terms ({len(terms)})."
        )
    kept = [(t, w) for t, w in zip(terms, weights) if t is not None]
    return [t for t, _ in kept], [w for _, w in kept]


def _concepts(target) -> AnnotatedTensor:
    """The concept ground truth: ``target['c']``, or ``target`` itself when it
    is a bare :class:`AnnotatedTensor`."""
    return target if isinstance(target, AnnotatedTensor) else target['c']


def subset_output(output: InferenceOutput, names: List[str]) -> InferenceOutput:
    """An :class:`InferenceOutput` restricted to the concepts in ``names``.

    The result keeps every quantity these concepts report in ``params`` (e.g.
    ``logits`` or ``loc``/``scale``). ``guide_params``, ``samples`` and
    ``probabilities`` are not kept.
    """
    sub = InferenceOutput()
    for quantity, tensor in output.params.items():
        present = [n for n in names if n in tensor.annotations.label_to_index]
        if present:
            sub.params[quantity] = tensor[present]
    return sub


def _variable_params(
    params: Mapping[str, torch.Tensor], name: str
) -> Dict[str, torch.Tensor]:
    """The quantities reported for one variable, as plain tensors.

    They are passed to a ``torch.distributions`` constructor. See
    :class:`ParamsDict` for ``params[name]``.
    """
    return {q: _plain(t) for q, t in params[name].items()}


class PyCLoss(nn.Module):
    """Base class of the losses computed on a whole :class:`InferenceOutput`.

    Every subclass implements ``forward(input, target=None, model=None)``:

    - ``input``: the :class:`InferenceOutput` of the queried variables. A loss
      reads it by concept name, concept type or quantity (e.g. ``logits``).
    - ``target``: a dict of batch tensors, with the concept ground truth under
      ``'c'``. A single :class:`AnnotatedTensor` is taken as the concept ground
      truth.
    - ``model``: the module being trained, for losses that need it (e.g. a
      penalty on its weights).

    Losses on plain tensors, such as ``BCEWithLogitsLoss`` or
    :class:`L1LogitRegularizer`, are not subclasses. Pass them to
    :class:`ConceptLoss`, which calls them with the tensors of one concept type.
    """


class CompositeLoss(PyCLoss):
    """Weighted sum of any number of :class:`PyCLoss` terms.

    Use it for objectives with several terms. An ELBO, for instance, sums a
    reconstruction term, a KL term and possibly a supervised concept term. Each
    term is called with the same ``(input, target, model)``.

    Args:
        terms (list of nn.Module): The loss terms to sum. A ``None`` entry is
            dropped together with its weight and name.
        weights (list of float, optional): Per-term weights, one per entry of
            ``terms``. Defaults to all ``1.0``. The ``weights`` attribute can be
            modified during training, e.g. by
            :class:`~torch_concepts.nn.LossWeightWarmup`.
        names (list of str, optional): Term names for the ``repr`` and for
            :meth:`breakdown`, one per entry of ``terms``. Defaults to each
            term's class name.

    Each term receives the **whole** output, so a penalty on an embedding or a
    latent variable is added here. A penalty on the predictions of one concept
    type is added to that type's list in :class:`ConceptLoss`.

    Example:
        Concept supervision plus a penalty on two embeddings:

        >>> import torch
        >>> from torch_concepts.nn import CompositeLoss, ConceptLoss, OrthogonalityLoss
        >>> loss_fn = CompositeLoss(
        ...     terms=[ConceptLoss(binary=torch.nn.BCEWithLogitsLoss()),
        ...            OrthogonalityLoss('mixing', 'unknown', 2)],
        ...     weights=[1.0, 0.5],
        ... )
        >>> loss_fn
        CompositeLoss(ConceptLoss + 0.5*OrthogonalityLoss)

        An ELBO with concept supervision and named terms:

        >>> from torch_concepts.nn import (KLDivergenceLoss, NLLProbLoss,
        ...                                MSEReconstructionLoss)
        >>> loss_fn = CompositeLoss(
        ...     terms=[MSEReconstructionLoss('input'),
        ...            KLDivergenceLoss(['z']),
        ...            ConceptLoss(categorical=NLLProbLoss())],
        ...     weights=[1.0, 1.0, 5.0],
        ...     names=['recon', 'kl', 'concepts'],
        ... )
        >>> loss_fn
        CompositeLoss(recon + kl + 5.0*concepts)
    """

    def __init__(
        self,
        terms: Union[nn.Module, List[nn.Module]],
        weights: Optional[List[float]] = None,
        names: Optional[List[str]] = None,
    ):
        super().__init__()
        if names is not None and isinstance(terms, (list, tuple)):
            # A dropped `None` term takes its name with it, as it does its weight.
            names = [n for n, t in zip(names, terms) if t is not None]
        terms, weights = _normalize_loss_terms(terms, weights)
        if not terms:
            raise ValueError("CompositeLoss: `terms` must not be empty.")
        if names is not None and len(names) != len(terms):
            raise ValueError(
                f"Number of names ({len(names)}) must match "
                f"number of loss terms ({len(terms)})."
            )
        self.terms = nn.ModuleList(terms)
        self.weights = list(weights)
        self.term_names = list(names) if names is not None else _unique_names(terms)
        if len(set(self.term_names)) != len(self.term_names):
            raise ValueError(f"CompositeLoss: term names must be unique, got {self.term_names}.")

    def __repr__(self) -> str:
        parts = [
            f"{w}*{name}" if w != 1.0 else name
            for name, w in zip(self.term_names, self.weights)
        ]
        return f"{self.__class__.__name__}({' + '.join(parts)})"

    def breakdown(self, input: InferenceOutput, target: dict=None, model: nn.Module=None) -> Dict[str, torch.Tensor]:
        """Each term's **weighted** contribution, keyed by term name.

        :meth:`forward` returns the sum of these values. Use this method to
        monitor the terms separately, e.g. to detect a KL term that collapses to
        zero.
        """
        return {
            name: weight * term(input, target, model)
            for name, term, weight in zip(self.term_names, self.terms, self.weights)
        }

    def forward(
        self, 
        input: InferenceOutput, 
        target: dict = None, 
        model: nn.Module = None
    ) -> torch.Tensor:
        return sum(self.breakdown(input, target, model).values())


class MSEReconstructionLoss(PyCLoss):
    """Squared error between an observed variable and its prediction.

    The reconstruction term for a variable with a ``Delta`` distribution. The
    error is summed over the features of the variable, then reduced over the
    batch. With weight ``0.5`` its gradients are those of the negative
    log-likelihood of a Gaussian with unit variance.

    Args:
        variable (str): The reconstructed variable, read from ``input.value``.
        key (str): Where its observation sits in the ``target`` dict. Default
            ``'x'``, the batch input.
        reduction (str): ``'mean'`` (default) or ``'sum'`` over the batch.

    Example:
        >>> from torch_concepts.nn import MSEReconstructionLoss
        >>> MSEReconstructionLoss('input')
        MSEReconstructionLoss(variable='input', key='x', reduction='mean')
    """

    def __init__(self, variable: str, key: str = "x", reduction: str = "mean"):
        super().__init__()
        self.variable = variable
        self.key = key
        self.reduction = reduction

    def extra_repr(self) -> str:
        return f"variable={self.variable!r}, key={self.key!r}, reduction={self.reduction!r}"

    def forward(self, input: InferenceOutput, target=None, model=None) -> torch.Tensor:
        predicted = _plain(input.params["value"][self.variable])
        observed = _plain(target[self.key])
        # The prediction is flat ``(*leading, size)`` while the observation may
        # still carry its event shape (an image stays ``(B, C, H, W)``).
        observed = observed.reshape(predicted.shape).to(predicted.dtype)

        error = F.mse_loss(predicted, observed, reduction="none").sum(-1)
        return getattr(error, self.reduction)()

    
#: Distribution family of a latent variable, given its parameter names.
_KL_FAMILIES = {
    frozenset({"loc", "scale"}): dist.Normal,
    frozenset({"loc", "scale_tril"}): dist.MultivariateNormal,
}


def _as_mvn(d: dist.Distribution) -> dist.Distribution:
    """``d`` as a MultivariateNormal: a Normal gets a diagonal covariance."""
    if isinstance(d, dist.Normal):
        return dist.MultivariateNormal(d.loc, scale_tril=torch.diag_embed(d.scale))
    return d


class KLDivergenceLoss(PyCLoss):
    """``KL(q ‖ p)`` between the variational guide ``q`` and the prior ``p`` of
    the latent variables.

    The regularisation term of the ELBO. The parameters of the guide are read
    from ``input.guide_params`` and those of the prior from ``input.params``. The
    divergence of each latent dimension is averaged over the batch and floored at
    ``free_bits``. The result is the sum over dimensions and latent variables.

    Args:
        latents (list of str): Names of the latent variables.
        distribution (type, optional): Distribution family of both guide and
            prior. If omitted, the family is inferred from the parameter names:
            ``loc`` and ``scale`` give a ``Normal``, ``loc`` and ``scale_tril`` a
            ``MultivariateNormal``. If one side is a ``Normal`` and the other a
            ``MultivariateNormal``, both are treated as ``MultivariateNormal``.
            Required for discrete families, which all report ``probs`` or
            ``logits``.
        free_bits (float): Minimum contribution of each latent dimension, in
            nats. Default ``0.0`` (no minimum). A dimension whose batch-averaged
            KL is below the minimum gets no gradient from this term, which helps
            to prevent posterior collapse. A categorical or ``MultivariateNormal`` latent
            variable counts as a single dimension.

    Example:
        >>> from torch_concepts.nn import KLDivergenceLoss
        >>> KLDivergenceLoss(['z'])
        KLDivergenceLoss(latents=['z'], free_bits=0.0)
    """

    def __init__(
        self,
        latents: Sequence[str],
        distribution: Optional[type] = None,
        free_bits: float = 0.0,
    ):
        super().__init__()
        self.latents = list(latents)
        self.distribution = distribution
        self.free_bits = float(free_bits)

    def extra_repr(self) -> str:
        return f"latents={self.latents}, free_bits={self.free_bits}"

    def forward(self, input: InferenceOutput, target=None, model=None) -> torch.Tensor:
        total = 0.0
        for name in self.latents:
            q = _variable_params(input.guide_params, name)
            p = _variable_params(input.params, name)
            family = self.distribution or _KL_FAMILIES.get(frozenset(q))
            if family is None:
                raise ValueError(
                    f"KLDivergenceLoss: latent {name!r} reports {sorted(q)}, which "
                    f"names no single family "
                    f"({sorted(f.__name__ for f in _KL_FAMILIES.values())}). "
                    "Pass `distribution=` explicitly."
                )
            q_dist = family(**q)
            # The prior's family is read off its own names too. The one mixed
            # pair this allows, a Normal against a MultivariateNormal, is
            # compared as two MultivariateNormals.
            p_family = self.distribution or _KL_FAMILIES.get(frozenset(p), family)
            p_dist = p_family(**p)
            if type(q_dist) is not type(p_dist):
                q_dist, p_dist = _as_mvn(q_dist), _as_mvn(p_dist)
            kl = dist.kl_divergence(q_dist, p_dist)
            if q_dist.event_shape:
                # One divergence per row (a categorical, a MultivariateNormal):
                # the variable itself is the dimension, so give it that axis
                # rather than let the batch be read as one.
                kl = kl.unsqueeze(-1)
            per_dim = kl.reshape(-1, kl.shape[-1]).mean(0)
            total = total + per_dim.clamp_min(self.free_bits).sum()
        return total


class OrthogonalityLoss(PyCLoss):
    """Penalise the absolute cosine similarity between concept embeddings and an
    unsupervised residual embedding.

    Computed with :func:`~torch_concepts.nn.functional.concept_orthogonality`.

    Args:
        variable (str): Name of the variable holding the concept embeddings,
            concatenated along the last dimension:
            ``(*batch, n_concepts * embedding_size)``. It must have a ``Delta``
            distribution, since it is read from ``input.value``.
        residual (str): Name of the residual variable, of shape
            ``(*batch, embedding_size)``. Also a ``Delta``.
        n_concepts (int): Number of concept embeddings in ``variable``.
        reduction (str): ``'mean'`` (default) or ``'sum'`` over the batch.
            ``'sum'`` is Eq. 5 of the reference paper.

    Example:
        >>> from torch_concepts.nn import OrthogonalityLoss
        >>> OrthogonalityLoss('concept_embs', 'unknown', 2)
        OrthogonalityLoss(variable='concept_embs', residual='unknown', n_concepts=2, reduction='mean')
    
    References:
        Ismail et al. "Concept Bottleneck Generative Models", ICLR 2024.
        https://openreview.net/forum?id=L9U5MJJleF
    """

    def __init__(
        self,
        variable: str,
        residual: str,
        n_concepts: int,
        reduction: str = "mean"
    ):
        super().__init__()
        self.variable = variable
        self.residual = residual
        self.n_concepts = n_concepts
        self.reduction = reduction

    def extra_repr(self) -> str:
        return (f"variable={self.variable!r}, residual={self.residual!r}, "
                f"n_concepts={self.n_concepts}, reduction={self.reduction!r}")

    def forward(self, input: InferenceOutput, target=None, model=None) -> torch.Tensor:
        value = input.params["value"]
        contexts, residual = value[self.variable], value[self.residual]
        if contexts.shape[-1] != self.n_concepts * residual.shape[-1]:
            raise ValueError(
                f"OrthogonalityLoss: {self.variable!r} is {contexts.shape[-1]} wide, "
                f"but n_concepts={self.n_concepts} blocks of {self.residual!r} "
                f"({residual.shape[-1]} wide) need "
                f"{self.n_concepts * residual.shape[-1]}."
            )
        per_sample = concept_orthogonality(
            contexts.unflatten(-1, (self.n_concepts, -1)), residual
        )
        return getattr(per_sample, self.reduction)()


class NLLProbLoss(nn.Module):
    """Categorical negative log-likelihood for a model that reports ``probs``.

    ``CrossEntropyLoss`` expects logits and ``NLLLoss`` expects log-probabilities.
    This loss takes probabilities. Use it as the ``categorical`` term of a
    :class:`ConceptLoss`.

    Args:
        eps (float): Lower bound applied to the probabilities before the log.
            Default ``1e-8``.

    Example:
        >>> from torch_concepts.nn import ConceptLoss, NLLProbLoss
        >>> loss_fn = ConceptLoss(categorical=NLLProbLoss())
        >>> loss_fn
        ConceptLoss(categorical=NLLProbLoss)
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def extra_repr(self) -> str:
        return f"eps={self.eps}"

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Padded columns arrive as -inf (see ConceptLoss._prepare_categorical);
        # clamp_min lifts them to eps, and their target is never that class.
        return F.nll_loss(input.clamp_min(self.eps).log(), target.long())


class ConceptLoss(PyCLoss):
    """
    Concept loss for concept-based models.

    Applies a separate loss function to the concepts of each type (binary,
    categorical, continuous), read from the annotated model output, and sums the
    results. Each type accepts either a single loss module or a list of loss
    modules with optional per-term weights (e.g. to add a regularizer only to
    binary concepts).

    Args:
        binary (nn.Module or list of nn.Module, optional): Loss function(s)
            for binary concepts. A single module (e.g. ``BCEWithLogitsLoss()``)
            or a list of modules to be summed.
        categorical (nn.Module or list of nn.Module, optional): Loss function(s)
            for categorical concepts. A single module (e.g.
            ``CrossEntropyLoss()``) or a list of modules to be summed.
        continuous (nn.Module or list of nn.Module, optional): Loss function(s)
            for continuous concepts. A single module (e.g. ``MSELoss()``) or a
            list of modules to be summed.
        binary_weights (list of float, optional): Per-term weights when
            ``binary`` is a list. Defaults to ``[1.0, ...]``.
        categorical_weights (list of float, optional): Per-term weights when
            ``categorical`` is a list. Defaults to ``[1.0, ...]``.
        continuous_weights (list of float, optional): Per-term weights when
            ``continuous`` is a list. Defaults to ``[1.0, ...]``.
        binary_param (str, optional): Output quantity to read binary predictions
            from, ``'logits'`` or ``'probs'``. By default, the first of the two
            that holds any concept of the target, whatever its type.
        categorical_param (str, optional): Same, for categorical predictions.
        continuous_param (str, optional): Same, for continuous predictions, with
            ``'loc'`` (reported by a ``Normal``) and ``'value'`` (reported by a
            ``Delta``).
        annotations (Annotations, optional): Concept annotations of the data. When
            given, a ``ValueError`` is raised if a concept type they contain has
            no loss, and losses for other types are ignored.

    .. warning::
        If the model reports binary concepts under ``probs`` and categorical ones
        under ``logits`` (or the reverse), set ``binary_param`` and
        ``categorical_param``. With the defaults, both types are read from
        ``logits`` and the concepts reported under ``probs`` are not scored.

    Example:
        One loss per type. Types that the data does not contain can be omitted:

        >>> from torch_concepts.nn import ConceptLoss, L1LogitRegularizer
        >>> from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss
        >>> loss_fn = ConceptLoss(
        ...     binary=BCEWithLogitsLoss(),
        ...     categorical=CrossEntropyLoss(),
        ... )
        >>> loss_fn
        ConceptLoss(binary=BCEWithLogitsLoss, categorical=CrossEntropyLoss)

        Several weighted terms on one type. Here an L1 penalty is added to the
        binary concepts only:

        >>> loss_fn = ConceptLoss(
        ...     binary=[BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
        ...     binary_weights=[1.0, 0.5],
        ...     categorical=CrossEntropyLoss(),
        ... )
        >>> loss_fn
        ConceptLoss(binary=[BCEWithLogitsLoss + 0.5*L1LogitRegularizer], categorical=CrossEntropyLoss)
    """
    def __init__(
        self,
        binary: Optional[Union[nn.Module, List[nn.Module]]] = None,
        categorical: Optional[Union[nn.Module, List[nn.Module]]] = None,
        continuous: Optional[Union[nn.Module, List[nn.Module]]] = None,
        binary_weights: Optional[List[float]] = None,
        categorical_weights: Optional[List[float]] = None,
        continuous_weights: Optional[List[float]] = None,
        binary_param: Optional[str] = None,
        categorical_param: Optional[str] = None,
        continuous_param: Optional[str] = None,
        annotations=None,
    ):
        super().__init__()

        binary, binary_weights = _normalize_loss_terms(binary, binary_weights)
        categorical, categorical_weights = _normalize_loss_terms(categorical, categorical_weights)
        continuous, continuous_weights = _normalize_loss_terms(continuous, continuous_weights)
        self.terms_by_type = by_type(binary, categorical, continuous)
        if annotations is not None:
            self.terms_by_type = check_collection(annotations, self.terms_by_type, 'loss')

        # Register modules, weights, and signatures per type
        self._type_weights = {}
        self._type_signatures = {}
        weights_map = {
            'binary': binary_weights,
            'categorical': categorical_weights,
            'continuous': continuous_weights,
        }
        for type_name in TYPES:
            terms = self.terms_by_type.get(type_name)
            if terms is not None:
                # Register as nn.ModuleList for proper parameter tracking
                setattr(self, f'_{type_name}_terms', nn.ModuleList(terms))
                self._type_weights[type_name] = weights_map[type_name]
                # fill each loss type with (set of parameter names, has_var_keyword)
                self._type_signatures[type_name] = [
                    _get_forward_signature(m) for m in terms
                ]

        self.binary_param = binary_param
        self.categorical_param = categorical_param
        self.continuous_param = continuous_param

        # The categorical padding mask is only built when a term accepts it.
        self._wants_padding_mask = any(
            'padding_mask' in sig or has_var_kw
            for sig, has_var_kw in self._type_signatures.get('categorical', ())
        )

        # Static categorical padding layout, keyed by the tuple of per-concept
        # cardinalities (see _prepare_categorical). Data-independent, so rebuilt
        # only when a new cardinality signature is seen.
        self._cat_pad_cache = {}

    def __repr__(self) -> str:
        parts = []
        for t in TYPES:
            terms = self.terms_by_type.get(t)
            if terms is not None:
                weights = self._type_weights[t]
                if len(terms) == 1 and weights[0] == 1.0:
                    name = terms[0].__class__.__name__
                    parts.append(f"{t}={name}")
                else:
                    term_strs = []
                    for m, w in zip(terms, weights):
                        n = m.__class__.__name__
                        term_strs.append(f"{w}*{n}" if w != 1.0 else n)
                    parts.append(f"{t}=[{' + '.join(term_strs)}]")
        return f"{self.__class__.__name__}({', '.join(parts)})"

    def _compute_type_loss(self, type_name: str, kwargs: dict) -> torch.Tensor:
        """Weighted sum of one type's terms, each called with only the kwargs its
        ``forward`` declares (see :func:`_filter_kwargs`)."""
        terms = getattr(self, f'_{type_name}_terms')
        weights = self._type_weights[type_name]
        signatures = self._type_signatures[type_name]

        has_padding = 'padding_mask' in kwargs
        total = None

        for module, weight, (sig, has_var_kw) in zip(terms, weights, signatures):
            term_kwargs = _filter_kwargs(kwargs, sig, has_var_kw)
            if (has_padding and not has_var_kw
                    and 'padding_mask' not in sig and 'target' not in sig):
                # The term sees -inf padding without being told which columns it
                # is; it may or may not care, but silence would be worse.
                warnings.warn(
                    f"{module.__class__.__name__} does not accept a "
                    f"'padding_mask' parameter, so it cannot tell real "
                    f"categorical logits from the -inf padding added for "
                    f"concepts below the maximum cardinality. Add "
                    f"'padding_mask' to its forward() if that matters.",
                    stacklevel=2,
                )
            contribution = weight * module(**term_kwargs)
            total = contribution if total is None else total + contribution

        return total

    def _prepare_categorical(self, cat_logits: torch.Tensor, cat_target: torch.Tensor):
        """Pad and stack categorical logits/targets for CrossEntropy-style terms.

        ``cat_logits`` (one column per state) and ``cat_target`` (one column per
        concept) hold the categorical concepts in the same order.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor or None]:
                ``(padded_logits, targets, padding_mask)`` ready for loss
                functions like ``CrossEntropyLoss``. ``padding_mask`` is ``True``
                for real logit positions and ``False`` for padding. It is ``None``
                when every concept has the same cardinality or when no term
                accepts it.
        """
        cards = list(cat_logits.annotations.cardinalities)

        # Unwrap to plain tensors and fold any leading (batch-like) dimensions
        # into one batch axis, so the layout below is always (batch, width).
        # Both are flattened the same way, so their rows stay aligned.
        cat_logits = getattr(cat_logits, "tensor", cat_logits).reshape(-1, cat_logits.shape[-1])
        cat_target = getattr(cat_target, "tensor", cat_target).reshape(-1, cat_target.shape[-1])

        # The padding layout (max width and which columns are real per concept)
        # depends only on the cardinalities, so cache it per cardinality signature.
        key = tuple(cards)
        template = self._cat_pad_cache.get(key)
        if template is None:
            max_card = max(cards)
            # col_valid[i, j] is True where column j is a real class of concept i.
            col_valid = torch.zeros(len(cards), max_card, dtype=torch.bool)
            for i, c in enumerate(cards):
                col_valid[i, :c] = True
            template = (max_card, col_valid)
            self._cat_pad_cache[key] = template
        max_card, col_valid = template

        padded_logits = [
            nn.functional.pad(logits, (0, max_card - logits.shape[1]), value=float('-inf'))
            for logits in torch.split(_plain(cat_logits), cards, dim=1)
        ]
        cat_logits_out = torch.cat(padded_logits, dim=0)
        cat_targets = _plain(cat_target).T.reshape(-1).long()

        cat_mask = None
        if self._wants_padding_mask and len(set(cards)) > 1:
            # Repeat each concept's column-validity row over the batch to match
            # the concept-major row order of ``cat_logits_out``.
            batch = cat_logits.shape[0]
            cat_mask = col_valid.to(cat_logits_out.device).repeat_interleave(batch, dim=0)
        return cat_logits_out, cat_targets, cat_mask

    def forward(
        self, 
        input: Union[InferenceOutput, AnnotatedTensor], 
        target: Union[dict, AnnotatedTensor],
        model: nn.Module = None
    ) -> torch.Tensor:
        """Total loss across all concept types.

        Predictions are aligned to the target by concept name. Predicted variables
        that are not in the target are skipped.

        Args:
            input (InferenceOutput or AnnotatedTensor): The model's output, or a
                single annotated tensor with the predictions of all the concepts.
            target (dict or AnnotatedTensor): Batch tensors with the concept
                ground truth under ``'c'``, or the concept ground truth alone as an
                AnnotatedTensor.
            model (nn.Module, optional): Unused.

        Returns:
            torch.Tensor: Scalar loss.

        Raises:
            ValueError: If the output has no supervised concept of a configured
                type.
        """
        target = _concepts(target)
        if isinstance(input, AnnotatedTensor):
            # A bare prediction tensor holds the columns of every type.
            binary = categorical = input
            continuous, scale = input.continuous(), None
        else:
            binary = resolve_quantity(input.params, self.binary_param, DISCRETE_QUANTITIES, target)
            categorical = resolve_quantity(input.params, self.categorical_param, DISCRETE_QUANTITIES, target)
            continuous = resolve_quantity(input.params, self.continuous_param, CONTINUOUS_QUANTITIES, target)
            scale = input.scale
        # Binary and categorical are sliced by type out of their (shared) discrete
        # quantity; continuous is taken whole. The per-type accessors are memoised
        # on the stable annotation, so each resolves at most once and stays warm.
        binary = supervised_subset(None if binary is None else binary.binary(), target)
        categorical = supervised_subset(None if categorical is None else categorical.categorical(), target)
        continuous = supervised_subset(continuous, target)
        scale = supervised_subset(scale, continuous)  # the scale of the scored concepts

        contributions = []

        if self.terms_by_type.get('binary') and binary is not None:
            contributions.append(self._compute_type_loss('binary', {
                'input': _plain(binary),
                'target': _plain(target[binary.annotations]).float(),
            }))

        if self.terms_by_type.get('categorical') and categorical is not None:
            cat_logits, cat_targets, cat_mask = self._prepare_categorical(
                categorical, target[categorical.annotations]
            )
            kwargs = {'input': cat_logits, 'target': cat_targets}
            # Offer the key only when padding actually exists, i.e. the concepts
            # have different cardinalities. Otherwise there is nothing to mask and
            # a term that ignores the mask has nothing to be warned about.
            if len(set(categorical.annotations.cardinalities)) > 1:
                kwargs['padding_mask'] = cat_mask
            contributions.append(self._compute_type_loss('categorical', kwargs))

        if self.terms_by_type.get('continuous') and continuous is not None:
            kwargs = {
                'input': _plain(continuous),
                'target': _plain(target[continuous.annotations]),
            }
            if scale is not None:
                kwargs['scale'] = _plain(scale)
            contributions.append(self._compute_type_loss('continuous', kwargs))

        if not contributions:
            raise ValueError(
                f"ConceptLoss has terms for {sorted(self.terms_by_type)} but "
                f"scored nothing: the target covers "
                f"{sorted(set(target.annotations.types))}. "
                "Check that the model reports a quantity for those types (see its "
                "`param_for_discrete_var`) and that the target covers them."
            )
        return sum(contributions)


class ConceptSubset(PyCLoss):
    """``loss`` applied to a subset of the concepts, selected by name.

    Combine several of them in a :class:`CompositeLoss` to give each group of
    concepts its own weight, e.g. concepts and tasks. The loss is zero if the
    output holds none of the selected concepts.

    Args:
        loss (PyCLoss): The loss to apply to the subset, e.g. a
            :class:`ConceptLoss`.
        names (list of str, optional): The concepts in the subset.
        exclude (list of str, optional): The concepts left out of the subset, which
            then holds all the other concepts of the target.

    Exactly one of ``names`` / ``exclude`` is required. Every name given must be a
    concept of the target.

    Example:
        One group, scored on its own:

        >>> from torch_concepts.nn import CompositeLoss, ConceptLoss, ConceptSubset
        >>> from torch.nn import BCEWithLogitsLoss
        >>> tasks = ConceptSubset(ConceptLoss(binary=BCEWithLogitsLoss()),
        ...                       names=['cancer'])

        Two groups with their own weights. The first holds every concept except
        the task:

        >>> loss_fn = CompositeLoss(
        ...     terms=[ConceptSubset(ConceptLoss(binary=BCEWithLogitsLoss()),
        ...                          exclude=['cancer']),
        ...            tasks],
        ...     weights=[0.5, 1.0],
        ...     names=['concepts', 'tasks'],
        ... )
        >>> loss_fn
        CompositeLoss(0.5*concepts + tasks)
    """

    def __init__(self, loss: nn.Module, names=None, exclude=None):
        super().__init__()
        if (names is None) == (exclude is None):
            raise ValueError(
                "ConceptSubset: pass exactly one of `names` or `exclude`."
            )
        self.loss = loss
        self.names = list(names) if names is not None else None
        self.exclude = list(exclude) if exclude is not None else None

    def extra_repr(self) -> str:
        if self.names is not None:
            return f"names={self.names}"
        return f"exclude={self.exclude}"

    def forward(self, input: InferenceOutput, target, model=None) -> torch.Tensor:
        c = _concepts(target)
        # A name that is not a target concept (a typo, a plate name) raises here.
        given = set(self.names if self.names is not None else self.exclude)
        assert given <= c.annotations.label_to_index.keys(), (
            f"ConceptSubset: {sorted(given - c.annotations.label_to_index.keys())} "
            f"are not concepts of the target {list(c.annotations.labels)}.")

        names = self.names
        if names is None:
            names = [n for n in c.annotations.labels if n not in self.exclude]

        sub = subset_output(input, names)
        if not sub.params:
            # None of this group's concepts was queried: it contributes nothing.
            reference = next(iter(input.params.values()), None)
            return torch.zeros((), device=None if reference is None else reference.device)

        # Only the concepts are narrowed: other target entries (e.g. sample
        # weights from `prepare_target`) still reach the wrapped loss.
        sub_target = {**target, 'c': c[names]} if isinstance(target, dict) else c[names]
        return self.loss(sub, sub_target, model)


class WeightedConceptLoss(CompositeLoss):
    """Concepts and tasks weighted separately.

    Weighted sum of two :class:`ConceptSubset` losses: one on the tasks and one on
    all the other concepts. Both use the same loss configuration.

    Args:
        concept_weight (float): Weight for the concept group.
        task_weight (float): Weight for the task group.
        task_names (List[str]): Names of the task concepts.
        **loss_kwargs: Passed to :class:`ConceptLoss` for both groups (``binary``,
            ``categorical``, ``continuous``, their ``*_weights`` and ``*_param``).

    Example:
        Binary concepts, tasks down-weighted relative to concepts:

        >>> from torch_concepts.nn import WeightedConceptLoss
        >>> from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
        >>> loss_fn = WeightedConceptLoss(
        ...     concept_weight=0.7, task_weight=0.3,
        ...     task_names=['task'], binary=BCEWithLogitsLoss()
        ... )
        >>> loss_fn
        WeightedConceptLoss(0.7*concepts + 0.3*tasks)

        Mixed concept types, with the task weighted twice as much as the
        concepts:

        >>> loss_fn = WeightedConceptLoss(
        ...     concept_weight=1.0, task_weight=2.0, task_names=['cancer'],
        ...     binary=BCEWithLogitsLoss(),
        ...     categorical=CrossEntropyLoss(),
        ...     continuous=MSELoss(),
        ... )
        >>> loss_fn
        WeightedConceptLoss(concepts + 2.0*tasks)
    """

    def __init__(
        self,
        concept_weight: float,
        task_weight: float,
        task_names: List[str],
        **loss_kwargs,
    ):
        task_names = list(task_names)
        concept_weight = float(concept_weight)
        task_weight = float(task_weight)
        super().__init__(
            terms=[
                ConceptSubset(ConceptLoss(**loss_kwargs), exclude=task_names),
                ConceptSubset(ConceptLoss(**loss_kwargs), names=task_names),
            ],
            weights=[concept_weight, task_weight],
            names=['concepts', 'tasks'],
        )
        self.concept_weight = concept_weight
        self.task_weight = task_weight
        self.task_names = task_names


class DepthWeightedConceptLoss(CompositeLoss):
    """Concepts weighted by their depth in a DAG.

    The concepts at depth ``d`` are scored by one :class:`ConceptSubset` with
    weight ``source_weight * depth_decay ** d``. The depth is the length of the
    shortest path from a root (see
    :meth:`~torch_concepts.ConceptGraph.get_levels`). Concepts
    absent from the graph are scored at depth 0.

    Args:
        graph (ConceptGraph): DAG defining structure among concepts.
        source_weight (float): Weight at depth 0 (the graph sources). Default ``1.0``.
        depth_decay (float): Factor applied per additional depth level. Values
            below 1 give less weight to deeper concepts, values above 1 give them
            more. Default ``0.5``.
        **loss_kwargs: Passed to :class:`ConceptLoss` for every level (``binary``,
            ``categorical``, ``continuous``, their ``*_weights`` and ``*_param``).

    Example:
        >>> import torch
        >>> from torch_concepts.nn import DepthWeightedConceptLoss
        >>> from torch_concepts import ConceptGraph
        >>>
        >>> adj = torch.tensor([[0., 1., 0.],
        ...                     [0., 0., 1.],
        ...                     [0., 0., 0.]])
        >>> graph = ConceptGraph(adj, node_names=['A', 'B', 'C'])
        >>>
        >>> # A -> B -> C, each level worth half the one above it.
        >>> loss_fn = DepthWeightedConceptLoss(
        ...     graph, source_weight=1.0, depth_decay=0.5,
        ...     binary=torch.nn.BCEWithLogitsLoss()
        ... )
        >>> loss_fn
        DepthWeightedConceptLoss(depth_0 + 0.5*depth_1 + 0.25*depth_2)

        A decay above 1 gives more weight to the downstream concepts:

        >>> loss_fn = DepthWeightedConceptLoss(
        ...     graph, source_weight=1.0, depth_decay=2.0,
        ...     binary=torch.nn.BCEWithLogitsLoss(),
        ...     categorical=torch.nn.CrossEntropyLoss(),
        ... )
        >>> loss_fn
        DepthWeightedConceptLoss(depth_0 + 2.0*depth_1 + 4.0*depth_2)
    """

    def __init__(
        self,
        graph: ConceptGraph,
        source_weight: float = 1.0,
        depth_decay: float = 0.5,
        **loss_kwargs,
    ):
        levels = {d: list(names) for d, names in enumerate(graph.get_levels()) if names}
        levels.setdefault(0, [])  # depth 0 always exists: it absorbs the rest

        terms, weights, names = [], [], []
        for d in sorted(levels):
            # Depth 0 is defined by exclusion, so it also picks up the concepts the
            # graph does not mention; every other level lists its nodes.
            deeper = [n for level, ns in levels.items() if level > 0 for n in ns]
            group = (ConceptSubset(ConceptLoss(**loss_kwargs), exclude=deeper) if d == 0
                     else ConceptSubset(ConceptLoss(**loss_kwargs), names=levels[d]))
            terms.append(group)
            weights.append(source_weight * (depth_decay ** d))
            names.append(f"depth_{d}")

        super().__init__(terms=terms, weights=weights, names=names)
        self.depths = sorted(levels)
        self.source_weight = source_weight
        self.depth_decay = depth_decay


class L1LogitRegularizer(nn.Module):
    """Penalise large logit magnitudes via L1 regularisation.

    Computes ``scale * mean(|input|)``. Use it as a term of :class:`ConceptLoss`
    for one concept type. For categorical concepts with different cardinalities,
    the padded positions are left out of the mean.

    Args:
        scale (float): Multiplicative factor applied to the L1 mean.
            Default ``1.0``.

    Returns:
        torch.Tensor: Scalar regularisation loss.

    Example:
        On the binary concepts, at half the weight of the supervision:

        >>> from torch.nn import BCEWithLogitsLoss
        >>> from torch_concepts.nn import ConceptLoss, L1LogitRegularizer
        >>> loss_fn = ConceptLoss(
        ...     binary=[BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
        ...     binary_weights=[1.0, 0.5],
        ... )
        >>> loss_fn
        ConceptLoss(binary=[BCEWithLogitsLoss + 0.5*L1LogitRegularizer])

        On both discrete types, with different scales and weights:

        >>> from torch.nn import CrossEntropyLoss
        >>> loss_fn = ConceptLoss(
        ...     binary=[BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.05)],
        ...     binary_weights=[1.0, 0.5],
        ...     categorical=[CrossEntropyLoss(), L1LogitRegularizer(scale=0.01)],
        ...     categorical_weights=[1.0, 0.3],
        ... )
    """
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def extra_repr(self) -> str:
        return f"scale={self.scale}"

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if padding_mask is not None:
            mask = padding_mask
        else:
            mask = torch.isfinite(input)
        if mask.any():
            return self.scale * input[mask].abs().mean()
        return torch.zeros((), device=input.device)
