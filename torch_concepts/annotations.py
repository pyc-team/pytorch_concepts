"""
Concept annotations for tensors.

This module provides annotation structures for concept-based tensors, allowing
semantic labeling of a tensor's concept axis and its components. It supports
concepts that take one column (binary or continuous) and concepts that take one
column per state (categorical).
"""

import warnings
import torch

from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, List, Tuple, Union, Optional, Any, Sequence

from .utils import _preview


#: The canonical concept-type vocabulary. A concept is exactly one of these.
_CONCEPT_TYPES = ('binary', 'categorical', 'continuous')


def _as_contiguous_slice(indices):
    """Turn an ascending run of consecutive indices into an equivalent ``slice``.

    Indexing with a list copies the data, while a ``slice`` returns a view.
    """
    if not isinstance(indices, list) or not indices:
        return indices
    start, stop = indices[0], indices[0] + len(indices)
    return slice(start, stop) if indices == list(range(start, stop)) else indices


@dataclass(frozen=True)
class Concept:
    """Read-only properties of one concept of an :class:`Annotations`.

    Returned by :meth:`Annotations.concept`, e.g.
    ``annotations.concept('color').cardinality``.

    Attributes:
        name (str): Concept label.
        index (int): Concept-level index within the axis.
        cardinality (int): Number of states (1 for binary/continuous scalars).
        type (str): Concept type, one of ``'binary'`` / ``'categorical'`` / ``'continuous'``.
        states (Optional[List[str]]): State labels for this concept.
        slice (slice): Columns of this concept in the annotated tensor.
    """
    name: str
    index: int
    cardinality: int
    type: str
    states: Optional[List[str]]
    slice: slice

    @property
    def is_continuous(self) -> bool:
        """Whether this concept is continuous."""
        return self.type == 'continuous'

    @property
    def is_binary(self) -> bool:
        """Whether this concept is a single binary value (cardinality 1)."""
        return self.type == 'binary'

    @property
    def is_categorical(self) -> bool:
        """Whether this concept is a multi-state (categorical) variable."""
        return self.type == 'categorical'


@dataclass
class Annotations:
    """
    Annotations for the concept axis of a tensor.

    Gives a name, a type and a number of columns (the cardinality) to each concept
    along one axis of a tensor. A binary or continuous concept has cardinality 1. A
    categorical concept has one column per state.

    Attributes:
        labels (list[str]): Ordered, unique concept labels.
        states (list[list[str]]): State labels of each concept.
        cardinalities (list[int]): Cardinality of each concept.
        types (list[str]): ``'binary'`` / ``'categorical'`` / ``'continuous'`` per concept.
        concept_space (bool): Whether each concept takes a single column; see
            :meth:`to_concept_space`.
        groups (Optional[Dict[str, list[str]]]): ``owner -> labels`` aliases; see :meth:`register_group`.
        is_nested (bool): Whether any concept has cardinality greater than 1.

    Args:
        labels: List of concept names.
        states: Optional list of state labels per concept. Defaults to
            ``'0', '1', ...`` for each concept.
        cardinalities: Optional list of cardinalities per concept. Defaults to the
            number of ``states``. If both are omitted, every cardinality is 1 and
            a warning is raised.
        types: Optional list of concept types. Defaults to ``'binary'`` for
            cardinality 1 and ``'categorical'`` otherwise, so continuous concepts
            must be declared.
        concept_space: Whether each concept takes a single column whatever its
            type, as in a tensor of ground-truth values. Default ``False``.
        groups: Optional ``owner -> member labels`` aliases, for a name that
            addresses several labels at once.

    Example:
        >>> from torch_concepts import Annotations
        >>>
        >>> # Simple binary concepts
        >>> ann_binary = Annotations(
        ...     labels=['has_wheels', 'has_windows', 'is_red']
        ... )
        >>> print(ann_binary.labels)
        ['has_wheels', 'has_windows', 'is_red']
        >>> print(ann_binary.is_nested)
        False
        >>> print(ann_binary.cardinalities)
        [1, 1, 1]
        >>> print(ann_binary.shape)
        (-1, 3)
        >>>
        >>> # Nested concepts with explicit states
        >>> ann_nested = Annotations(
        ...     labels=['color', 'shape'],
        ...     states=[['red', 'green', 'blue'], ['circle', 'square']],
        ... )
        >>> print(ann_nested.labels)
        ['color', 'shape']
        >>> print(ann_nested.is_nested)
        True
        >>> print(ann_nested.cardinalities)
        [3, 2]
        >>> print(ann_nested.states[0])
        ['red', 'green', 'blue']
        >>> print(ann_nested.shape)
        (-1, 5)
        >>>
        >>> # With cardinalities only (auto-generates state labels)
        >>> ann_cards = Annotations(
        ...     labels=['size', 'material'],
        ...     cardinalities=[3, 4]
        ... )
        >>> print(ann_cards.cardinalities)
        [3, 4]
        >>> print(ann_cards.states[0])
        ['0', '1', '2']
        >>>
        >>> # Access methods
        >>> idx = ann_binary.get_index('has_wheels')
        >>> print(idx)
        0
        >>> label = ann_binary.get_label(1)
        >>> print(label)
        has_windows
    """
    labels: List[str]
    states: Optional[List[List[str]]] = field(default=None)
    cardinalities: Optional[List[int]] = field(default=None)
    types: Optional[List[str]] = field(default=None)  # 'binary' | 'categorical' | 'continuous'
    # Concept space: each concept occupies a single column regardless of its type,
    # as in a ground-truth tensor (a categorical concept holds a class index).
    # When True, a categorical concept may have cardinality 1.
    concept_space: bool = field(default=False)
    #: ``owner name -> the labels it owns``, for a name that addresses several
    #: labels at once without being a label itself (a plate and its members).
    #: Register one with :meth:`register_group` (or
    #: ``AnnotatedTensor.register_plate_label``).
    groups: Optional[Dict[str, List[str]]] = field(default=None)

    #: Caches that carry ``groups`` into derived annotations, dropped whenever
    #: ``groups`` is reassigned. Everything else derives from the write-once
    #: structural fields, so only these need invalidating.
    _GROUP_DERIVED_CACHES = ('_subset_cache', '_slice_cache', '_concept_space_view', '_union_cache',
                             '_rename_cache')

    def __setattr__(self, key, value):
        # ``groups`` is the one field that may change after construction, so it is
        # freely reassignable; the structural fields (labels, states,
        # cardinalities, types) remain write-once.
        if key == 'groups':
            super().__setattr__(key, value)
            # Anything computed from the old value is now stale.
            for cache in self._GROUP_DERIVED_CACHES:
                self.__dict__.pop(cache, None)
            return
        if key in self.__dict__ and self.__dict__[key] is not None:
            raise AttributeError(f"'{key}' is write-once and already set")
        super().__setattr__(key, value)

    def __post_init__(self):
        """Fill in the omitted fields, set ``is_nested`` and validate consistency."""
        # Initialize states and cardinalities based on what's provided
        if self.states is not None and self.cardinalities is None:
            # Infer cardinalities from states
            self.cardinalities = [len(state_tuple) for state_tuple in self.states]
        elif self.states is None and self.cardinalities is not None:
            # Generate default state labels from cardinalities
            self.states = [
                [str(i) for i in range(card)] if card > 1 else ['0']
                for card in self.cardinalities
            ]
        elif self.states is None and self.cardinalities is None:
            # Neither provided - assume binary
            warnings.warn(
                "Annotations: neither 'states' nor 'cardinalities' provided; "
                "assuming all concepts are binary."
            )
            self.cardinalities = [1 for _ in self.labels]
            self.states = [['0'] for _ in self.labels]
        else:
            # Both provided - use as-is for now, will validate below
            pass

        # Validate consistency now that both are populated
        if len(self.states) != len(self.labels):
            raise ValueError(
                f"Number of state tuples ({len(self.states)}) must match "
                f"number of labels ({len(self.labels)})"
            )
        if len(self.cardinalities) != len(self.labels):
            raise ValueError(
                f"Number of cardinalities ({len(self.cardinalities)}) must match "
                f"number of labels ({len(self.labels)})"
            )

        # Verify states length matches cardinalities
        # does not break with tuple cardinalities
        inferred_cardinalities = [len(state_tuple) for state_tuple in self.states]
        if list(self.cardinalities) != inferred_cardinalities:
            raise ValueError(
                f"Provided cardinalities {self.cardinalities} don't match "
                f"inferred cardinalities {inferred_cardinalities} from states"
            )

        # Validate optional per-concept lists line up with the labels.
        if self.types is not None and len(self.types) != len(self.labels):
            raise ValueError(
                f"Number of types ({len(self.types)}) must match "
                f"number of labels ({len(self.labels)})"
            )

        # Canonicalise the concept type. It is one of 'binary' / 'categorical' /
        # 'continuous'. When omitted, default discrete concepts from cardinality
        # (binary if card==1 else categorical); 'continuous' must be declared
        # explicitly (it cannot be inferred). Then enforce the type<->cardinality
        # invariant so the two never drift.
        if self.types is None:
            resolved_types = [
                'binary' if card == 1 else 'categorical' for card in self.cardinalities
            ]
        else:
            resolved_types = list(self.types)
        for label, t, card in zip(self.labels, resolved_types, self.cardinalities):
            if t not in _CONCEPT_TYPES:
                raise ValueError(
                    f"Concept {label!r}: type must be one of {_CONCEPT_TYPES}, got {t!r}."
                )
            if t == 'binary' and card != 1:
                raise ValueError(
                    f"Concept {label!r}: 'binary' requires cardinality 1, got {card}."
                )
            # In concept-space every concept is a single integer-coded column, so a
            # categorical concept legitimately has cardinality 1 (the column holds a
            # class index); only enforce the >1 invariant in logit-space annotations.
            if t == 'categorical' and card <= 1 and not self.concept_space:
                raise ValueError(
                    f"Concept {label!r}: 'categorical' requires cardinality > 1, got {card}."
                )
        object.__setattr__(self, 'types', resolved_types)

        # Determine is_nested from cardinalities
        is_nested = any(card > 1 for card in self.cardinalities)

        object.__setattr__(self, 'is_nested', is_nested)

    @cached_property
    def size(self) -> int:
        """Size of the annotated axis: ``sum(cardinalities)``.

        Equals ``len(labels)`` when all cardinalities are 1.
        """
        return sum(self.cardinalities)

    @property
    def shape(self) -> Tuple[int, int]:
        """Annotated tensor shape ``(B, sum(cardinalities))``.

        Axis 0 is the unknown batch dimension B, returned as ``-1``; axis 1 is the
        flattened concept dimension :attr:`size`.
        """
        return (-1, self.size)

    def register_group(self, owner: str, members: Sequence[str]) -> None:
        """Make ``owner`` address ``members`` as one block.

        ``owner`` is an alias, for instance the name of a plate (a variable
        that holds several concepts). It adds no column. Label-based slicing
        expands it to ``members``, in the order given, and each member stays
        addressable on its own.

        Raises
        ------
        ValueError
            If ``members`` is empty or contains an unknown label, or if
            ``owner`` is itself a label.
        """
        members = list(members)
        if not members:
            raise ValueError(f"register_group({owner!r}): `members` must be non-empty.")
        if owner in self.label_to_index:
            raise ValueError(
                f"register_group({owner!r}): {owner!r} is already a label, so it "
                "addresses its own column and cannot alias a group."
            )
        unknown = [m for m in members if m not in self.label_to_index]
        if unknown:
            raise ValueError(
                f"register_group({owner!r}): unknown labels {_preview(unknown)}; "
                f"labels are {_preview(self.labels)}."
            )
        groups = dict(self.groups) if self.groups else {}
        groups[owner] = members
        self.groups = groups  # via __setattr__, which drops the derived caches

    def _carry_groups(self, source: Optional[Dict[str, List[str]]]) -> None:
        """Re-register ``source``'s groups on ``self``, keeping what still applies.

        A group keeps its surviving members, in registration order. It is dropped
        if no member survives, or if its owner is a label here.
        """
        if not source:
            return
        known = self.label_to_index
        for owner, members in source.items():
            if owner in known:
                continue
            kept = [m for m in members if m in known]
            if kept:
                self.register_group(owner, kept)

    @property
    def label_groups(self) -> Dict[str, List[str]]:
        """Every name that expands to several labels, ``owner -> labels``.

        The :attr:`groups` registered via :meth:`register_group`, or an empty
        dict when there are none.
        """
        return self.groups or {}

    def __len__(self) -> int:
        """Return number of labels."""
        return len(self.labels)

    def __getitem__(self, key: Union[int, str]) -> Union[str, "Concept"]:
        """
        Index by position or by name.
        - ``annotations[int]`` returns the label at that index (``str``).
        - ``annotations[str]`` returns the :class:`Concept` view for that label.
        """
        if isinstance(key, str):
            return self.concept(key)
        if not (0 <= key < len(self.labels)):
            raise IndexError(f"Index {key} out of range")
        return self.labels[key]

    @cached_property
    def label_to_index(self) -> Dict[str, int]:
        """Precomputed mapping from concept name to concept-level index.

        Provides O(1) lookup for concept indices, useful for efficient
        concept extraction operations.

        Example:
            >>> ann = Annotations(labels=['color', 'shape', 'size'])
            >>> ann.label_to_index['shape']
            1
        """
        return {name: i for i, name in enumerate(self.labels)}

    @cached_property
    def label_key(self) -> Tuple[str, ...]:
        """The labels as a tuple, used as a cache key."""
        return tuple(self.labels)

    def labels_in(self, other: "Annotations") -> Tuple[str, ...]:
        """This annotation's labels that ``other`` also has, in this order."""
        # each call hashes other's label tuple (O(N), in C); 
        # fingerprint it if that ever shows up.
        cache = self.__dict__.setdefault('_labels_in_cache', {})
        if other.label_key not in cache:
            known = other.label_to_index
            cache[other.label_key] = tuple(l for l in self.labels if l in known)
        return cache[other.label_key]

    def get_index(self, label: str) -> int:
        """Get index of a label."""
        try:
            return self.label_to_index[label]
        except KeyError:
            raise ValueError(f"Label {label!r} not found in labels {_preview(self.labels)}")

    def get_label(self, idx: int) -> str:
        """Get label at given index."""
        if not (0 <= idx < len(self.labels)):
            raise IndexError(f"Index {idx} out of range with {len(self.labels)} labels")
        return self.labels[idx]

    def get_total_cardinality(self) -> Optional[int]:
        """Get total cardinality for nested annotations, or number of labels otherwise."""
        if self.is_nested:
            if self.cardinalities is not None:
                return sum(self.cardinalities)
            else:
                raise ValueError("Cardinalities are not defined for this nested annotation")
        else:
            return len(self.labels)

    # =========================================================================
    # State navigation
    # =========================================================================

    def get_label_states(self, label: str) -> List[str]:
        """Get the ordered state labels of a concept."""
        return self.states[self.get_index(label)]

    def get_label_state(self, label: str, idx: int) -> str:
        """Get the state label at position ``idx`` of a concept."""
        return self.states[self.get_index(label)][idx]

    def get_state_index(self, label: str, state: str) -> int:
        """Get the index of a state label for a concept."""
        states = self.states[self.get_index(label)]
        try:
            return states.index(state)
        except ValueError:
            raise ValueError(f"State {state!r} not found for concept {label!r}")

    # =========================================================================
    # Cached index properties for efficient tensor slicing
    # =========================================================================

    @cached_property
    def cumulative_cardinalities(self) -> List[int]:
        """Precomputed cumulative cardinalities for O(1) slicing.

        Returns a list where cumulative_cardinalities[i] is the starting
        position of concept i in the flattened tensor, and
        cumulative_cardinalities[i+1] is the ending position (exclusive).

        Example:
            >>> ann = Annotations(labels=['color', 'shape', 'size'], cardinalities=[3, 2, 1])
            >>> ann.cumulative_cardinalities
            [0, 3, 5, 6]
        """
        cum = [0]
        for c in self.cardinalities:
            cum.append(cum[-1] + c)
        return cum

    @cached_property
    def concept_slices(self) -> Dict[str, slice]:
        """Precomputed mapping from concept name to slice in flattened tensor.

        Example:
            >>> ann = Annotations(labels=['color', 'shape', 'size'], cardinalities=[3, 2, 1])
            >>> ann.concept_slices['color']
            slice(0, 3, None)

        Raises:
            ValueError: If some labels are repeated.
        """
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Columns cannot be selected by name: some labels are repeated.")
        cum = self.cumulative_cardinalities
        return {name: slice(cum[i], cum[i+1])
                for i, name in enumerate(self.labels)}

    @cached_property
    def labels_by_type(self) -> Dict[str, List[str]]:
        """Mapping from concept type to the ordered list of labels of that type.

        Only non-empty types are included.

        Example:
            >>> ann = Annotations(
            ...     labels=['a', 'b', 'c'],
            ...     cardinalities=[1, 1, 3],
            ... )
            >>> ann.labels_by_type
            {'binary': ['a', 'b'], 'categorical': ['c']}
        """
        return {t: g['labels'] for t, g in self.type_groups.items() if g['labels']}

    @cached_property
    def type_groups(self) -> Dict[str, Dict[str, List]]:
        """Precomputed type-based groupings at both concept and logit levels.

        Returns a dict with keys 'binary', 'categorical', 'continuous', each
        containing:
            - 'labels': list of concept names
            - 'concept_idx': list of concept-level indices
            - 'logits_idx': list of logit-level indices

        Example:
            >>> ann = Annotations(
            ...     labels=['size', 'color', 'temp'],
            ...     cardinalities=[1, 3, 1],
            ...     types=['binary', 'categorical', 'continuous'],
            ... )
            >>> ann.type_groups['binary']['labels']
            ['size']
            >>> ann.type_groups['categorical']['logits_idx']
            [1, 2, 3]
        """
        cum = self.cumulative_cardinalities

        groups = {t: {'labels': [], 'concept_idx': [], 'logits_idx': []}
                  for t in _CONCEPT_TYPES}

        for i, label in enumerate(self.labels):
            group = groups[self.types[i]]
            group['labels'].append(label)
            group['concept_idx'].append(i)
            group['logits_idx'].extend(range(cum[i], cum[i + 1]))

        return groups

    def concept(self, name: str) -> "Concept":
        """Return a read-only :class:`Concept` view for ``name``.

        It holds the concept's index, cardinality, type, states and column slice, e.g.
        ``annotations.concept('color').cardinality``.
        """
        i = self.get_index(name)
        return Concept(
            name=name,
            index=i,
            cardinality=int(self.cardinalities[i]),
            type=self.types[i],
            states=self.states[i] if self.states is not None else None,
            slice=self.concept_slices[name],
        )

    @property
    def concepts(self) -> List["Concept"]:
        """All concepts as :class:`Concept` views, in axis order."""
        return [self.concept(name) for name in self.labels]

    def slice_tensor(self, tensor: torch.Tensor, concepts: List[str]) -> torch.Tensor:
        """Extract and concatenate columns for specified concepts.

        Args:
            tensor: Input tensor of shape (batch, total_logits)
            concepts: List of concept names to extract, in desired output order

        Returns:
            Tensor with columns for specified concepts concatenated

        Example:
            >>> import torch
            >>> ann = Annotations(labels=['color', 'shape'], cardinalities=[3, 2])
            >>> predictions = torch.rand(4, 5)
            >>> reordered = ann.slice_tensor(predictions, ann.labels)
            >>> reordered.shape
            torch.Size([4, 5])
        """
        pieces = [tensor[:, self.concept_slices[c]] for c in concepts]
        return torch.cat(pieces, dim=1)

    def get_slice(self, labels: Union[str, List[str]]) -> Union[slice, List[int]]:
        """Get slice or indices for concept(s) in the flattened tensor.

        Unified method for accessing concept positions:
        - Single concept name → returns slice object for tensor indexing
        - List of concept names → returns flattened list of indices

        Args:
            labels: Single concept name (str) or list of concept names.

        Returns:
            - slice: If labels is a single string
            - List[int]: If labels is a list of strings

        Raises:
            ValueError: If any label is not found in the axis labels.

        Example:
            >>> ann = Annotations(
            ...     labels=['color', 'shape', 'size'],
            ...     cardinalities=[3, 2, 1]
            ... )
            >>> # Single concept → slice
            >>> ann.get_slice('color')
            slice(0, 3, None)
            >>> # Multiple concepts → flattened indices
            >>> ann.get_slice(['color', 'size'])
            [0, 1, 2, 5]
        """
        slices = self.concept_slices  # Use cached property

        # Single concept → return slice directly
        if isinstance(labels, str):
            if labels not in slices:
                raise ValueError(f"Label '{labels}' not found in axis labels {_preview(self.labels)}")
            return slices[labels]

        # Multiple concepts → return flattened indices
        logits_indices = []
        for label in labels:
            if label not in slices:
                raise ValueError(f"Label '{label}' not found in axis labels {_preview(self.labels)}")
            s = slices[label]
            logits_indices.extend(range(s.start, s.stop))

        return logits_indices

    def get_logits_idx(self, labels: List[str]) -> List[int]:
        """Alias for get_slice(labels) when labels is a list.

        Deprecated: Use get_slice() instead.
        """
        return self.get_slice(labels)

    def _expand(self, keys) -> List[str]:
        """Expand plate/group names in ``keys`` to their member labels.

        A real label passes through unchanged; a registered group owner expands to
        its members (in registration order); anything else falls through as-is so
        the downstream lookup raises a clear error.
        """
        known = self.label_to_index
        groups = self.label_groups
        labels: List[str] = []
        for key in keys:
            if key in known:
                labels.append(key)
            else:
                labels.extend(groups.get(key, [key]))
        return labels

    def resolve(self, keys, cache_key=None) -> Tuple[Union[slice, List[int]], "Annotations"]:
        """Resolve concept or group names to ``(selector, sub_annotations)``.

        ``selector`` is a ``slice`` if the columns are contiguous (indexing with it
        returns a view) and a ``List[int]`` otherwise. ``sub_annotations`` is the
        matching :meth:`subset`. Results are cached under ``keys``, or under
        ``cache_key`` when given (a short constant is faster to hash).
        """
        cache = self.__dict__.setdefault('_slice_cache', {})
        ck = cache_key if cache_key is not None else tuple(keys)
        resolved = cache.get(ck)
        if resolved is None:
            labels = self._expand(keys)
            resolved = (_as_contiguous_slice(self.get_slice(labels)), self.subset(labels))
            cache[ck] = resolved
        return resolved

    @classmethod
    def empty(
            cls,
            n: int,
            cardinalities: Optional[Union[int, List[int]]] = None,
            types: Optional[Union[str, List[str]]] = None
    ) -> "Annotations":
        """Create an Annotations with *n* placeholder labels ``c_0 … c_{n-1}``.

        Args:
            n: Number of labels.
            cardinalities: Cardinality of each concept, or a single int for all of
                them. If omitted, every cardinality is 1.
            types: Type of each concept, or a single string for all of them. If
                omitted, inferred from the cardinalities as in :class:`Annotations`.

        Returns:
            A new :class:`Annotations` with labels ``['c_0', ..., 'c_{n-1}']``.

        Example:
            >>> ann = Annotations.empty(4)
            >>> ann.labels
            ['c_0', 'c_1', 'c_2', 'c_3']
        """
        cardinalities = [cardinalities] * n if isinstance(cardinalities, int) else cardinalities
        types = [types] * n if isinstance(types, str) else types  # broadcast single str to list
        return cls(
            labels=[f"c_{i}" for i in range(n)],
            cardinalities=cardinalities,
            types=types
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to JSON-serializable dictionary.

        Returns
        -------
        dict
            Dictionary with all attributes. :meth:`from_dict` reverses it.
        """
        result = {
            'labels': list(self.labels),
            'is_nested': self.is_nested,
            'states': [list(s) for s in self.states] if self.states else None,
            'cardinalities': list(self.cardinalities) if self.cardinalities else None,
            'types': list(self.types) if self.types else None,
            'concept_space': self.concept_space,
            'groups': {k: list(v) for k, v in self.groups.items()} if self.groups else None,
        }
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Annotations':
        """
        Create Annotations from dictionary.

        Parameters
        ----------
        data : dict
            Dictionary with serialized Annotations data.

        Returns
        -------
        Annotations
            Reconstructed Annotations object.
        """
        # Keep as lists (native format)
        labels = data['labels']
        states = [list(s) for s in data['states']] if data.get('states') else None
        cardinalities = data['cardinalities']

        result = cls(
            labels=labels,
            states=states,
            cardinalities=cardinalities,
            types=data.get('types'),
            concept_space=data.get('concept_space', False),
        )
        result._carry_groups(data.get('groups'))
        return result

    def subset(self, keep_labels: Sequence[str]) -> "Annotations":
        """
        Return a new Annotations restricted to `keep_labels`
        (order follows the order in `keep_labels`).

        The result is cached and shared between calls, so it must not be modified.

        Raises
        ------
        ValueError
            If any requested label is missing.
        """
        cache = self.__dict__.setdefault('_subset_cache', {})
        cache_key = tuple(keep_labels)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        # 1) validate + map to indices, preserving requested order
        label_set = set(self.labels)
        missing = [lab for lab in keep_labels if lab not in label_set]
        if missing:
            raise ValueError(f"Unknown labels for subset: {_preview(missing)}")

        idxs = [self.get_index(lab) for lab in keep_labels]

        # 2) slice labels / states / cardinalities / types
        new_labels = [self.labels[i] for i in idxs]

        if self.states is not None:
            new_states = [self.states[i] for i in idxs]
            new_cards = [len(s) for s in new_states]
        else:
            new_states = None
            new_cards = None

        new_types = [self.types[i] for i in idxs]

        # 3) build a fresh object, carrying over the groups that still apply
        result = Annotations(
            labels=new_labels,
            states=new_states,
            cardinalities=new_cards,
            types=new_types,
            concept_space=self.concept_space,
        )
        result._carry_groups(self.groups)
        cache[cache_key] = result
        return result

    def rename(self, mapping) -> "Annotations":
        """New annotations with labels and group names changed by ``mapping``.

        ``mapping`` is a dict or a callable from old to new name. Names missing
        from the dict are kept. With a dict, the result is cached and shared
        between calls.
        """
        key = tuple(mapping.items()) if isinstance(mapping, dict) else None
        cache = self.__dict__.setdefault('_rename_cache', {})
        if key in cache:
            return cache[key]
        fn = mapping.get if isinstance(mapping, dict) else mapping
        result = Annotations(
            labels=[fn(l) or l for l in self.labels],
            states=[list(s) for s in self.states],
            types=list(self.types),
            concept_space=self.concept_space,
        )
        result._carry_groups({fn(owner) or owner: [fn(m) or m for m in members]
                              for owner, members in self.label_groups.items()})
        if key is not None:
            cache[key] = result
        return result


    def to_concept_space(self) -> "Annotations":
        """Return the concept-space annotation, with one column per concept.

        Use it to annotate a ground-truth tensor of shape ``(batch, n_concepts)``,
        which holds a class index for a categorical concept, 0 or 1 for a binary
        one and the value for a continuous one. Labels, types and groups are
        preserved. All cardinalities become 1, and state labels are not kept.

        Returns ``self`` unchanged if this annotation is already concept-space.
        The result is cached and shared between calls.
        """
        if self.concept_space:
            return self
        cached = self.__dict__.get('_concept_space_view')
        if cached is not None:
            return cached
        result = Annotations(
            labels=list(self.labels),
            cardinalities=[1] * len(self.labels),
            types=list(self.types),
            concept_space=True,
        )
        # Same labels, only narrower columns -- every group carries over intact.
        result._carry_groups(self.groups)
        self.__dict__['_concept_space_view'] = result
        return result

    def union_with(self, other: "Annotations", strict: bool = True) -> "Annotations":
        """This annotation's labels followed by ``other``'s.

        By default a label present in both raises an error. With ``strict=False``
        it is kept once, with this annotation's states and type. If both define
        the same group, this annotation's group is kept.

        Raises:
            ValueError: With ``strict=True``, if a label of ``other`` is already present.
        """
        # The overlap test is one C-level isdisjoint over the cached label dict's keys, and
        # runs before the memo below: a cached merge of overlapping labels (made with
        # strict=False) must not be handed to a strict caller.
        if strict and not self.label_to_index.keys().isdisjoint(other.labels):
            repeated = [l for l in other.labels if l in self.label_to_index]
            raise ValueError(
                f"union_with: labels already present: {repeated}. A concept name must not "
                "appear twice; pass strict=False to merge sources that share concepts "
                "(this annotation's win)."
            )
        # Memoised per `other`: an engine reuses one annotation per query, so the
        # merge of successive queries is rebuilt once, not every forward, and the
        # caches downstream (slicing, per-type views) stay warm on the result.
        # ponytail: keeps `other` alive and misses a group registered on it later.
        cache = self.__dict__.setdefault('_union_cache', {})
        hit = cache.get(id(other))
        if hit is not None and hit[0] is other:
            return hit[1]
        left = list(self.labels)
        right_only = [l for l in other.labels if l not in self.label_to_index]
        labels = left + right_only
        right_index = other.label_to_index  # label -> position, built once: not a scan per label

        def _merge(left_values, right_values):
            """Left values + right-only values (left wins for overlapping labels)."""
            return list(left_values) + [right_values[right_index[l]] for l in right_only]

        # ``states`` / ``types`` are always populated after construction, so we
        # carry them through directly (cardinalities re-infer from states). This
        # keeps categorical concepts' cardinalities intact through a union.
        new_states = _merge(self.states, other.states)
        new_types = _merge(self.types, other.types)

        result = Annotations(
            labels=labels, states=new_states, cardinalities=None,
            types=new_types,
            concept_space=self.concept_space,
        )
        # Left wins on a clash.
        result._carry_groups(other.groups)
        result._carry_groups(self.groups)
        cache[id(other)] = (other, result)
        return result
