"""
Base layer classes for concept-based neural networks.

This module provides abstract base classes for building concept layers,
including encoders and predictors.
"""
import inspect
from functools import lru_cache
from typing import Optional, Tuple, Union

import torch

from abc import ABC

from torch_concepts import Annotations, AnnotatedTensor
from torch_concepts.utils import _first_difference, _preview


@lru_cache(maxsize=None)
def _concepts_slot(cls) -> Tuple[Optional[int], bool]:
    """Position of ``concepts`` among ``cls.forward``'s arguments (``None`` if absent), and
    whether ``forward`` also takes ``embeddings``."""
    params = [p for p in inspect.signature(cls.forward).parameters if p != "self"]
    return (params.index("concepts") if "concepts" in params else None), "embeddings" in params


def _same_concepts(a: Annotations, b: Annotations) -> bool:
    """Whether two annotations describe the same concepts: same labels, types and cardinalities,
    in the same order. Cheaper than resolving the names again."""
    return a is b or (a.label_key == b.label_key and list(a.types) == list(b.types)
                      and list(a.cardinalities) == list(b.cardinalities))


def _concepts_by_name(layer: "ConceptLayer", args, kwargs):
    """Forward pre-hook reading an annotated ``concepts`` input by name, as described in
    :class:`ConceptLayer`; the layer then receives a plain tensor. The names are resolved
    and checked once per input annotation: a later call with the same annotation, or with
    one describing the same concepts, reuses the column selector."""
    names = layer.in_concepts
    if not isinstance(names, Annotations):  # e.g. pruned to a count
        return None
    position, paired = _concepts_slot(type(layer))
    if "concepts" in kwargs:
        x = kwargs["concepts"]
    elif position is not None and len(args) > position:
        x = args[position]
    else:
        return None
    if not isinstance(x, AnnotatedTensor):
        return None
    ann, cached = x.annotations, layer._names_read
    if cached is not None and _same_concepts(cached[0], ann):
        selector = cached[1]
    else:
        if paired and list(ann.labels) != list(names.labels):
            raise ValueError(
                f"{type(layer).__name__}: the input concepts are {_preview(ann.labels)}, but the layer was "
                f"built for {_preview(names.labels)}; they first differ at position "
                f"{_first_difference(ann.labels, names.labels)}. It pairs them with its embeddings by "
                "position, so it cannot realign them: pass them in the layer's order.")
        selector, selected = ann.resolve(names.label_key)
        for field in ("types", "cardinalities"):
            got, expected = list(getattr(selected, field)), list(getattr(names, field))
            if got != expected:  # same length: both list the layer's concepts
                i = _first_difference(got, expected)
                raise ValueError(f"{type(layer).__name__}: in the input's {field}, concept {names.labels[i]!r} "
                                 f"is {got[i]!r}, but the layer was built for {expected[i]!r}.")
    layer._names_read = (ann, selector)  # the latest, so that it is found by identity next time
    concepts = x.tensor[(..., selector) if x.axis == -1 else (slice(None), selector)]
    if "concepts" in kwargs:
        return args, {**kwargs, "concepts": concepts}
    return (*args[:position], concepts, *args[position + 1:]), kwargs


class ConceptLayer(ABC, torch.nn.Module):
    """
    Abstract base class for concept layers, such as encoders and predictors.

    A layer built with ``in_concepts`` as :class:`Annotations` reads an
    :class:`AnnotatedTensor` input by name. It selects its own concepts, in its
    own order, and ignores any other concept in the input. It raises an error if
    one of its concepts is missing or has another type or cardinality. A plain
    tensor is read by position.

    A layer whose ``forward`` also takes ``embeddings`` may pair them with the
    concepts by position. Its annotated input must therefore contain exactly the
    concepts of the layer, in the same order; otherwise an error is raised.

    The selection by name runs in a forward pre-hook. Another pre-hook registered
    on the layer receives the plain tensor, or the annotated one if it is
    registered with ``prepend=True``.

    Attributes:
        in_concepts (int or Annotations): Input concepts, as given.
        in_embeddings (int): Number of input embedding features.
        out_concepts (int or Annotations): Output concepts, as given.
        in_concepts_shape (int): Number of input concept columns.
        in_embeddings_shape (int): Same as ``in_embeddings``.
        out_concepts_shape (int): Number of output concept columns.

    Args:
        out_concepts: Number of output concept features, or their annotations.
        in_concepts: Number of input concept features, or their annotations (optional).
        in_embeddings: Number of input embedding features (optional).

    Example:
        >>> import torch
        >>> from torch_concepts.nn import ConceptLayer
        >>>
        >>> # Create a custom concept layer
        >>> class MyConceptLayer(ConceptLayer):
        ...     def __init__(self, out_concepts, in_concepts):
        ...         super().__init__(
        ...             out_concepts=out_concepts,
        ...             in_concepts=in_concepts
        ...         )
        ...         self.linear = torch.nn.Linear(self.in_concepts_shape, self.out_concepts_shape)
        ...
        ...     def forward(self, concepts):
        ...         return torch.sigmoid(self.linear(concepts))
        >>>
        >>> # Example usage
        >>> layer = MyConceptLayer(out_concepts=5, in_concepts=10)
        >>>
        >>> # Generate random input
        >>> concepts = torch.randn(2, 10)  # batch_size=2, in_concepts=10
        >>>
        >>> # Forward pass
        >>> output = layer(concepts)
        >>> print(output.shape)
        torch.Size([2, 5])
    """

    def __init__(
        self,
        out_concepts: Union[int, Annotations],
        in_concepts: Union[int, Annotations] = None,
        in_embeddings: int = None,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_concepts = in_concepts
        self.in_embeddings = in_embeddings
        self.out_concepts = out_concepts

        self.in_concepts_shape = None
        if in_concepts is not None:
            self.in_concepts_shape = in_concepts if isinstance(in_concepts, int) else in_concepts.size

        self.in_embeddings_shape = in_embeddings

        self.out_concepts_shape = out_concepts if isinstance(out_concepts, int) else out_concepts.size

        # Built with names: read an annotated input by name (see _concepts_by_name). A layer
        # built with a count gets no hook, so it pays nothing per call.
        if isinstance(in_concepts, Annotations):
            self._names_read = None  # (last input annotation found to match, its column selector)
            self.register_forward_pre_hook(_concepts_by_name, with_kwargs=True)

    def forward(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass through the concept layer.

        Must be implemented by subclasses.

        Returns:
            torch.Tensor: Output tensor.

        Raises:
            NotImplementedError: This is an abstract method.
        """
        raise NotImplementedError

    def annotate(self, x, out_concepts: Annotations = None) -> AnnotatedTensor:
        if out_concepts is None:
            if isinstance(self.out_concepts, Annotations):
                out_concepts = self.out_concepts
            else:
                return x
        return AnnotatedTensor(x, out_concepts)

    def prune(self, mask: torch.Tensor):
        """
        Remove input concepts from the layer according to a binary mask.

        Args:
            mask: Binary mask of shape (in_concepts,) indicating which input
                concepts to keep (1) or remove (0).

        Raises:
            NotImplementedError: If the layer does not support pruning.
        """
        raise NotImplementedError(f"Pruning is not yet supported for {self.__class__.__name__}.")


# Alias for the former name.
BaseConceptLayer = ConceptLayer
