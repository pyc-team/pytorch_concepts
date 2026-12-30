"""
Annotated tensor for concept-based neural networks.

This module provides :class:`AnnotatedTensor`, a lightweight wrapper around a
:class:`torch.Tensor` that carries an :class:`~torch_concepts.Annotations`
for one of its axes (the last axis by default), enabling label-based column
slicing and annotation-preserving tensor operations.
"""
from typing import Optional, Union, Dict

import torch

from torch_concepts.annotations import Annotations, _as_contiguous_slice

_EMPTY_SELECTION = (
    "An empty list selects no concepts, and is not a valid label selection: indexed as a tensor "
    "it would select no rows and leave the labels as they were. Pass at least one label "
    "(use t[:0] to take no rows)."
)



class AnnotatedTensor:
    """
    A tensor annotated along one axis (the last axis by default).

    Wraps a :class:`torch.Tensor` together with an :class:`Annotations`
    that describes the semantics of the annotated axis.  Supports:

    * **Label-based slicing** — select columns by concept name::

        sliced = t["cat", "dog"]   # keeps only 'cat' and 'dog' columns
        sliced = t[["cat", "dog"]] # same via list syntax

    * **Annotation-preserving operations** — any tensor operation that leaves
      the annotated axis at the same size (and position) automatically returns
      a new ``AnnotatedTensor`` carrying the same (or a subset) annotation::

        t * 2                # elementwise → still annotated
        t[:2]                # batch subset → still annotated
        t.unsqueeze(0)       # extra leading dim → still annotated (axis=-1)

      Operations that resize the annotated axis, drop rank on a 3-D+ tensor, or
      move the annotated axis out of its slot (``transpose``/``permute``) drop
      the annotation and return a plain tensor.

    * **Transparent tensor proxy** — all tensor attributes and methods not
      defined on this class (``shape``, ``dtype``, ``.detach()``, ``.to()``,
      …) are forwarded to the underlying tensor via ``__getattr__``.

    * **``torch.*`` function protocol** — module-level functions such as
      ``torch.sum(t, dim=0)`` always drop the annotation and return a plain
      :class:`torch.Tensor`.

    Args:
        data: The underlying tensor. Must have at least 1 dimension when
            annotating the last axis, and at least 2 when ``axis == 1``.
        annotations: Annotations for the annotated axis. ``annotations.size``
            must equal ``data.shape[axis]``.
        axis: Which axis the annotation describes. ``-1`` annotates the **last**
            axis, so a tensor may carry any number of leading (batch) dimensions
            ``(*leading, concepts)``. ``1`` is the classic concept axis of a
            ``(batch, concepts)`` tensor and must be passed explicitly when
            annotating axis 1 of a 3-D+ tensor, such as the concept axis of a
            ``(batch, concepts, embedding)`` tensor. When omitted it defaults to
            ``-1``, but **only** for a 1-D/2-D tensor, where axis 1 and -1 are
            the same axis; for a 3-D+ tensor ``axis`` is required, so the
            annotation can never silently land on the wrong axis.

    Raises:
        ValueError: If ``data`` has too few dimensions, ``axis`` is omitted for a
            3-D+ tensor, ``axis`` is neither ``1`` nor ``-1``, or the annotation
            size does not match ``data.shape[axis]``.

    Example:
        >>> import torch
        >>> from torch_concepts import Annotations
        >>> from torch_concepts.tensor import AnnotatedTensor
        >>>
        >>> ann = Annotations(labels=["cat", "dog", "bird"])
        >>> t = AnnotatedTensor(torch.rand(4, 3), ann)
        >>>
        >>> # Label-based slicing
        >>> sliced = t["cat", "dog"]
        >>> sliced.annotations.labels
        ['cat', 'dog']
        >>> sliced.tensor.shape
        torch.Size([4, 2])
    """

    def __init__(self, data: torch.Tensor, annotations: Annotations, axis: Optional[int] = None):
        if axis is None:
            # The default is only well-defined where axis 1 and -1 coincide, i.e.
            # for a 1-D/2-D tensor. For a higher-rank tensor the two are different
            # axes, so the caller must say which one the annotation describes —
            # otherwise a (batch, concept, embedding)-style tensor would silently
            # get its embedding (last) axis labelled as concepts.
            if data.dim() > 2:
                raise ValueError(
                    "AnnotatedTensor: `axis` must be given explicitly for a tensor "
                    f"with more than 2 dimensions (got ndim={data.dim()}). The default "
                    "only covers 1-D/2-D tensors, where axis 1 and -1 are the same "
                    "axis. Pass axis=-1 to annotate the last (event) axis, or axis=1 "
                    "for the concept axis of a (batch, concept, ...) tensor."
                )
            axis = -1
        if axis not in (1, -1):
            raise ValueError(
                f"AnnotatedTensor: `axis` must be 1 or -1, got {axis!r}."
            )
        min_dim = 2 if axis == 1 else 1
        if data.dim() < min_dim:
            raise ValueError(
                f"AnnotatedTensor with axis={axis} requires a tensor with at least "
                f"{min_dim} dimensions, got ndim={data.dim()}."
            )
        ann_size = annotations.size
        if data.shape[axis] != ann_size:
            raise ValueError(
                f"Annotation size ({ann_size}) must match tensor axis-{axis} size "
                f"({data.shape[axis]})."
            )
        # Use object.__setattr__ to bypass any future __setattr__ overrides
        object.__setattr__(self, '_data', data)
        object.__setattr__(self, '_annotations', annotations)
        object.__setattr__(self, '_axis', axis)

    # ------------------------------------------------------------------ #
    # Core properties                                                      #
    # ------------------------------------------------------------------ #

    @property
    def tensor(self) -> torch.Tensor:
        """The underlying :class:`torch.Tensor`."""
        return self._data

    @property
    def annotations(self) -> Annotations:
        """The :class:`Annotations` describing the annotated axis."""
        return self._annotations

    @property
    def annotation(self) -> Annotations:
        """Deprecated: alias for the former name of :attr:`annotations`."""
        return self._annotations

    @property
    def axis(self) -> int:
        """Which axis the annotation describes (``1`` or ``-1``)."""
        return self._axis

    def _index(self, indices) -> tuple:
        """Index tuple selecting ``indices`` along the annotated axis."""
        if self._axis == -1:
            return (Ellipsis, indices)
        return (slice(None), indices)

    @property
    def device(self) -> torch.device:
        """Device of the underlying tensor.

        Defined on the class (not just proxied via ``__getattr__``) so that
        frameworks which detect movable batch elements by looking for ``to`` /
        ``device`` on the type (e.g. PyTorch Lightning's ``TransferableDataType``)
        recognise an :class:`AnnotatedTensor` and move it with the rest of the batch.
        """
        return self._data.device

    def to(self, *args, **kwargs) -> 'AnnotatedTensor':
        """Move/cast the underlying tensor, preserving the annotation.

        Mirrors :meth:`torch.Tensor.to` and returns a new ``AnnotatedTensor``
        wrapping the moved/cast data. Defined on the class so batch-transfer
        machinery (e.g. Lightning) treats this as a transferable element.
        """
        return AnnotatedTensor(self._data.to(*args, **kwargs), self._annotations, self._axis)

    # ------------------------------------------------------------------ #
    # Label-based slicing                                                  #
    # ------------------------------------------------------------------ #

    def __getitem__(self, key):
        """
        Select columns by label name or fall back to regular tensor indexing.

        Label-based access (all-string key):
            ``t["cat"]``            – single column  → ``AnnotatedTensor``
            ``t["cat", "dog"]``     – multiple cols  → ``AnnotatedTensor``
            ``t[["cat", "dog"]]``   – list syntax    → ``AnnotatedTensor``
            ``t[annotations]``      – another annotation's labels, in its order

        Any other key is forwarded to the underlying tensor; the annotation is
        preserved when the result's annotated-axis size equals the original. An
        empty list is neither: it raises ``ValueError`` (an empty selection of
        labels is almost always a bug, and as a tensor index it would silently
        select no rows).
        """
        if isinstance(key, Annotations):
            # Keyed by its label tuple: no per-call Python scan of the names, so
            # aligning a target to N predicted concepts every step costs one hash.
            return self._wrap_resolved(self._annotations.resolve(key.label_key))

        # Normalise to tuple-of-strings when possible, in a single all-string scan.
        is_name_key = False
        if isinstance(key, str):
            key = (key,)
            is_name_key = True
        elif isinstance(key, list):
            if not key:
                raise ValueError(_EMPTY_SELECTION)
            if all(isinstance(k, str) for k in key):
                key = tuple(key)
                is_name_key = True
        elif isinstance(key, tuple) and key and all(isinstance(k, str) for k in key):
            is_name_key = True

        if is_name_key:
            # Resolving a key to (columns, sub-annotation) is memoised on the
            # annotation (which is shared across every tensor carrying it, while
            # the tensor itself is rebuilt each batch), so a loop slicing the same
            # names every step resolves them exactly once. See Annotations.resolve.
            return self._wrap_resolved(self._annotations.resolve(key))

        # Regular tensor indexing; re-wrap if the annotated axis is unchanged
        return self._wrap(self._data[key])

    def _wrap_resolved(self, resolved) -> 'AnnotatedTensor':
        """Build the sub-tensor for a ``(selector, sub_annotations)`` from ``resolve``."""
        selector, sub_ann = resolved
        return AnnotatedTensor(self._data[self._index(selector)], sub_ann, self._axis)

    def __setitem__(self, key, value) -> None:
        """
        Assign into columns by label name, or fall back to regular tensor
        assignment.

        Mirrors :meth:`__getitem__`'s key handling: a label name (or list/tuple
        of names) resolves to the annotated axis's positions — the same
        memoised lookup, so assigning right after reading the same labels is a
        cache hit. Any other key (a slice, a boolean mask, positional indices,
        ...) is forwarded to the underlying tensor as-is. ``value`` is unwrapped
        first if it is itself an ``AnnotatedTensor``.

        Example::

            t["cat"] = new_cat_column
            t[:, 0] = 0  # regular tensor assignment still works
        """
        if isinstance(value, AnnotatedTensor):
            value = value._data

        is_name_key = False
        if isinstance(key, str):
            key = (key,)
            is_name_key = True
        elif isinstance(key, list):
            if not key:
                raise ValueError(_EMPTY_SELECTION)
            if all(isinstance(k, str) for k in key):
                key = tuple(key)
                is_name_key = True
        elif isinstance(key, tuple) and key and all(isinstance(k, str) for k in key):
            is_name_key = True

        if is_name_key:
            selector, _ = self._annotations.resolve(key)
            self._data[self._index(selector)] = value
            return

        self._data[key] = value

    def register_plate_label(self, owner: str, members) -> 'AnnotatedTensor':
        """Make ``owner`` select ``members``' columns as one block.

        ``owner`` adds no column of its own — it is an alias expanded at slice
        time, so ``t[owner]`` returns those members (in the order registered)
        while each member stays individually addressable::

            t.register_plate_label('concepts', ['A', 'B', 'C'])
            t['concepts']   # -> A|B|C
            t['B']          # -> just B

        The registration is stored on the **annotation**, not on this tensor:
        every derived tensor (``t * 2``, ``t[:2]``, ``t.to(...)``, and each new
        inference output built from the same annotation) is a fresh
        ``AnnotatedTensor`` carrying that same annotation, so keeping it here
        would lose it on the first operation. Registering through any one tensor
        therefore registers it for all of them.

        Returns ``self`` so registrations can be chained.
        """
        self._annotations.register_group(owner, members)
        return self

    # ------------------------------------------------------------------ #
    # Merging                                                              #
    # ------------------------------------------------------------------ #

    def union_with(self, *others: 'AnnotatedTensor', strict: bool = True) -> 'AnnotatedTensor':
        """
        Concatenate this tensor with one or more ``AnnotatedTensor`` instances
        along the annotated axis, merging their annotations.

        All tensors must share the same shape on every **other** axis, and must
        annotate the same axis. A concept name must not appear twice: by default
        a label of *others* that is already present (on the left, or in an
        earlier operand) raises, since a repeated name is almost always a bug
        and would otherwise be dropped silently. To merge two sources that
        deliberately share concepts, pass ``strict=False``: the merged
        annotation is then built by chaining
        :meth:`~torch_concepts.Annotations.union_with`, a repeated label is not
        duplicated (its columns are dropped from the right operand, so the
        left's values win), and groups are merged with left-wins semantics.

        Args:
            *others: One or more :class:`AnnotatedTensor` instances to merge in.
            strict: If ``True`` (the default), a repeated label raises. If
                ``False``, it is skipped, the left's columns winning.

        Returns:
            A new :class:`AnnotatedTensor` whose underlying tensor is the
            concatenation along the annotated axis and whose annotation is the
            union of all input annotations.

        Raises:
            TypeError:  If any element of *others* is not an
                        :class:`AnnotatedTensor`.
            ValueError: If any tensor annotates a different axis, or its shape
                        off the annotated axis differs from this tensor's, or,
                        with ``strict=True``, a label is already present.

        Example:
            >>> ann_a = Annotations(labels=["cat", "dog"])
            >>> ann_b = Annotations(labels=["bird", "fish"])
            >>> a = AnnotatedTensor(torch.rand(4, 2), ann_a)
            >>> b = AnnotatedTensor(torch.rand(4, 2), ann_b)
            >>> merged = a.union_with(b)
            >>> merged.annotations.labels
            ['cat', 'dog', 'bird', 'fish']
            >>> merged.tensor.shape
            torch.Size([4, 4])
        """
        ax = self._axis

        def _rest(shape):
            """Shape with the annotated axis removed."""
            dims = list(shape)
            del dims[ax]
            return dims

        for i, other in enumerate(others):
            if not isinstance(other, AnnotatedTensor):
                raise TypeError(
                    f"union_with expects AnnotatedTensor arguments, "
                    f"got {type(other).__name__} at position {i + 1}."
                )
            if other._axis % other._data.dim() != ax % self._data.dim():
                raise ValueError(
                    f"union_with: annotated axis mismatch at position {i + 1}: "
                    f"this tensor annotates axis {ax}, the other annotates {other._axis}."
                )
            if _rest(self._data.shape) != _rest(other._data.shape):
                expected = list(self._data.shape)
                expected[ax] = '*'
                raise ValueError(
                    f"Shape mismatch at position {i + 1}: expected "
                    f"non-axis-{ax} shape {expected}, got {list(other._data.shape)}."
                )

        pieces = [self._data]
        merged_ann = self._annotations
        if strict:
            # Every label must be new, so each operand contributes all its columns (no slicing),
            # and the overlap test is one C-level isdisjoint over the cached label dict's keys: no
            # set of the left labels is built per call, and nothing is looped over in Python. The
            # earlier operands are only tracked when there are several.
            left, taken, several = self._annotations.label_to_index.keys(), set(), len(others) > 1
            for other in others:
                labels = other._annotations.labels
                if not left.isdisjoint(labels) or (taken and not taken.isdisjoint(labels)):
                    repeated = [l for l in labels if l in left or l in taken]
                    raise ValueError(
                        f"union_with: labels already present: {repeated}. A concept name must "
                        "not appear twice; pass strict=False to merge sources that share "
                        "concepts (the left's columns win)."
                    )
                if several:
                    taken.update(labels)
                pieces.append(other._data)
                merged_ann = merged_ann.union_with(other._annotations, strict=False)  # checked above
            return AnnotatedTensor(torch.cat(pieces, dim=ax), merged_ann, ax)

        seen = set(self._annotations.labels)
        for other in others:
            new_labels = [l for l in other._annotations.labels if l not in seen]
            seen.update(new_labels)
            if new_labels:
                indices = _as_contiguous_slice(
                    other._annotations.get_slice(new_labels)
                )
                pieces.append(other._data[other._index(indices)])
            merged_ann = merged_ann.union_with(other._annotations, strict=False)  # repeats are skipped

        return AnnotatedTensor(torch.cat(pieces, dim=ax), merged_ann, ax)

    # ------------------------------------------------------------------ #
    # Type-based accessors                                                 #
    # ------------------------------------------------------------------ #

    def _by_type(self, concept_type: str) -> Optional['AnnotatedTensor']:
        """Sub-tensor of the concepts of ``concept_type``, or ``None`` if there are none.

        Resolution is memoised on the annotation under the (short) type string, so
        repeated calls each forward are O(1) and never hash the full label tuple.

        Example:
            >>> ann = Annotations(labels=['a', 'b', 'c'], cardinalities=[1, 3, 1])
            >>> t = AnnotatedTensor(torch.rand(4, 5), ann)
            >>> t.binary().annotations.labels
            ['a', 'c']
            >>> t.categorical().annotations.labels
            ['b']
            >>> t.continuous() is None
            True
        """
        labels = self._annotations.labels_by_type.get(concept_type)
        if not labels:
            return None
        return self._wrap_resolved(self._annotations.resolve(labels, cache_key=concept_type))

    def binary(self) -> Optional['AnnotatedTensor']:
        """Sub-tensor of binary concepts, or ``None`` if there are none."""
        return self._by_type('binary')

    def categorical(self) -> Optional['AnnotatedTensor']:
        """Sub-tensor of categorical concepts, or ``None`` if there are none."""
        return self._by_type('categorical')

    def continuous(self) -> Optional['AnnotatedTensor']:
        """Sub-tensor of continuous concepts, or ``None`` if there are none."""
        return self._by_type('continuous')

    # ------------------------------------------------------------------ #
    # torch.* function protocol                                            #
    # ------------------------------------------------------------------ #

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """
        Intercept ``torch.*`` calls and strip annotations.

        When an ``AnnotatedTensor`` is passed to any ``torch.*`` function or
        ``nn.Module``, the annotation is silently dropped and the result is a
        plain :class:`torch.Tensor`.  This prevents surprising behaviour inside
        module ``forward`` methods and avoids conflicts with operations that
        change the meaning of the annotated axis.

        Annotation-preserving behaviour is still available through direct
        method calls on the instance (e.g. ``t.sum(dim=0, keepdim=True)``).
        """
        if kwargs is None:
            kwargs = {}

        def _unwrap(a):
            if isinstance(a, AnnotatedTensor):
                return a._data
            if isinstance(a, (list, tuple)):
                unwrapped = [_unwrap(x) for x in a]
                return type(a)(unwrapped)
            return a

        new_args = tuple(_unwrap(a) for a in args)
        new_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}

        return func(*new_args, **new_kwargs)

    # ------------------------------------------------------------------ #
    # Transparent tensor proxy                                             #
    # ------------------------------------------------------------------ #

    #: Methods that reorder axes without changing rank. They keep the annotation
    #: only when the annotated axis stays put; ``_wrap`` sees only shapes and
    #: cannot make that call, so these route through :meth:`_wrap_moved`.
    _AXIS_MOVERS = frozenset(
        {"transpose", "swapaxes", "swapdims", "permute", "movedim", "moveaxis"}
    )

    def __getattr__(self, name: str):
        """Forward tensor attributes not defined here to the underlying tensor.

        A callable is wrapped so a result keeping the annotated-axis size stays
        an ``AnnotatedTensor`` (see :meth:`_wrap`); an axis-permuting method
        (:attr:`_AXIS_MOVERS`) keeps the annotation only if the annotated axis
        did not move (see :meth:`_wrap_moved`).
        """
        if name == '_data':  # not set yet, e.g. while unpickling
            raise AttributeError(name)
        attr = getattr(self._data, name)
        if callable(attr):
            if name in self._AXIS_MOVERS:
                return lambda *args, **kwargs: self._wrap_moved(attr(*args, **kwargs))
            def _wrapper(*args, **kwargs):
                return self._wrap(attr(*args, **kwargs))
            return _wrapper
        return attr

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _wrap_moved(self, result) -> Union['AnnotatedTensor', torch.Tensor]:
        """Re-wrap the result of an axis-permuting method iff the annotated axis
        stayed in place.

        These methods return views, so a permutation only reorders the axes'
        ``(size, stride)`` pairs. The annotated axis kept its slot iff the pair
        there is unchanged; otherwise a different axis now sits in it and the
        annotation is dropped (e.g. ``transpose(0, 1)`` on ``(R, N, K)`` keeps
        the last-axis labels, but ``transpose(1, 2)`` on ``(B, 3, 3)`` does not).
        """
        if (
            result.shape[self._axis] == self._data.shape[self._axis]
            and result.stride(self._axis) == self._data.stride(self._axis)
        ):
            return AnnotatedTensor(result, self._annotations, self._axis)
        return result

    def _wrap(self, result) -> Union['AnnotatedTensor', torch.Tensor]:
        """Re-wrap *result* iff its annotated axis is provably still the same axis.

        Keeps the annotation when the result has the annotated axis at the same
        size, but drops it on a rank *drop* from a ≥3-D source: there a reduction
        can slide a different, equal-sized axis into the annotated slot and
        silently mislabel it (e.g. ``(B, 3, 3)`` on axis 1, ``.sum(dim=1)`` →
        ``(B, 3)``). Rank-preserving axis moves (``transpose``/``permute``) are
        handled in :meth:`_wrap_moved`.
        """
        min_dim = 2 if self._axis == 1 else 1
        if (
            isinstance(result, torch.Tensor)
            and result.dim() >= min_dim
            and result.shape[self._axis] == self._data.shape[self._axis]
            and not (self._data.dim() >= 3 and result.dim() < self._data.dim())
        ):
            return AnnotatedTensor(result, self._annotations, self._axis)
        return result

    # ------------------------------------------------------------------ #
    # Standard dunder helpers                                              #
    # ------------------------------------------------------------------ #

    # All dunder methods below are looked up directly on the type by Python,
    # so __getattr__ is never triggered for them. Every tensor-returning dunder
    # goes through _wrap so the annotation is preserved when shape allows it.

    # --- Comparison ---
    def __gt__(self, other): return self._wrap(self._data.__gt__(other))
    def __lt__(self, other): return self._wrap(self._data.__lt__(other))
    def __ge__(self, other): return self._wrap(self._data.__ge__(other))
    def __le__(self, other): return self._wrap(self._data.__le__(other))
    def __eq__(self, other): return self._wrap(self._data.__eq__(other))
    def __ne__(self, other): return self._wrap(self._data.__ne__(other))

    #: ``__eq__`` is elementwise (it returns a mask, not a bool), so Python's
    #: default ``__hash__ = None`` would only make the type unusable as a dict
    #: key or set member. Hash by identity, like ``torch.Tensor`` does.
    __hash__ = object.__hash__

    # --- Arithmetic (binary) ---
    def __add__(self, other):       return self._wrap(self._data.__add__(other))
    def __radd__(self, other):      return self._wrap(self._data.__radd__(other))
    def __sub__(self, other):       return self._wrap(self._data.__sub__(other))
    def __rsub__(self, other):      return self._wrap(self._data.__rsub__(other))
    def __mul__(self, other):       return self._wrap(self._data.__mul__(other))
    def __rmul__(self, other):      return self._wrap(self._data.__rmul__(other))
    def __truediv__(self, other):   return self._wrap(self._data.__truediv__(other))
    def __rtruediv__(self, other):  return self._wrap(self._data.__rtruediv__(other))
    def __floordiv__(self, other):  return self._wrap(self._data.__floordiv__(other))
    def __rfloordiv__(self, other): return self._wrap(self._data.__rfloordiv__(other))
    def __mod__(self, other):       return self._wrap(self._data.__mod__(other))
    def __rmod__(self, other):      return self._wrap(self._data.__rmod__(other))
    def __pow__(self, other):       return self._wrap(self._data.__pow__(other))
    def __rpow__(self, other):      return self._wrap(self._data.__rpow__(other))
    def __matmul__(self, other):    return self._wrap(self._data.__matmul__(other))
    def __rmatmul__(self, other):   return self._wrap(self._data.__rmatmul__(other))

    # --- Unary ---
    def __neg__(self):    return self._wrap(self._data.__neg__())
    def __pos__(self):    return self._wrap(self._data.__pos__())
    def __abs__(self):    return self._wrap(self._data.__abs__())
    def __invert__(self): return self._wrap(self._data.__invert__())

    # --- Bitwise ---
    def __and__(self, other):  return self._wrap(self._data.__and__(other))
    def __rand__(self, other): return self._wrap(self._data.__rand__(other))
    def __or__(self, other):   return self._wrap(self._data.__or__(other))
    def __ror__(self, other):  return self._wrap(self._data.__ror__(other))
    def __xor__(self, other):  return self._wrap(self._data.__xor__(other))
    def __rxor__(self, other): return self._wrap(self._data.__rxor__(other))

    # --- In-place arithmetic (mutate _data, return self to keep annotation) ---
    def __iadd__(self, other):       self._data.__iadd__(other);       return self
    def __isub__(self, other):       self._data.__isub__(other);       return self
    def __imul__(self, other):       self._data.__imul__(other);       return self
    def __itruediv__(self, other):   self._data.__itruediv__(other);   return self
    def __ifloordiv__(self, other):  self._data.__ifloordiv__(other);  return self
    def __imod__(self, other):       self._data.__imod__(other);       return self
    def __ipow__(self, other):       self._data.__ipow__(other);       return self
    def __iand__(self, other):       self._data.__iand__(other);       return self
    def __ior__(self, other):        self._data.__ior__(other);        return self
    def __ixor__(self, other):       self._data.__ixor__(other);       return self

    # --- Scalar conversion (return plain Python scalar, no wrapping) ---
    def __bool__(self):  return self._data.__bool__()
    def __int__(self):   return self._data.__int__()
    def __float__(self): return self._data.__float__()
    def __index__(self): return self._data.__index__()

    def __repr__(self) -> str:
        return (
            repr(self._data)
            + f"\n# annotations(axis={self._axis}): {self._annotations.labels}"
        )

    def __len__(self) -> int:
        return self._data.shape[0]

    def __contains__(self, key) -> bool:
        """``'cat' in t`` tests for a *label*; anything else tests tensor values.

        Label membership is the question callers actually ask of an annotated
        tensor, and it mirrors ``__getitem__``, which also treats a string key as
        a label.
        """
        if isinstance(key, str):
            return (
                key in self._annotations.label_to_index
                or key in self._annotations.label_groups
            )
        return key in self._data
