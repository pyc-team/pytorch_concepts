"""
Abstract base class ``Variable`` and its concrete 
subclasses ``ConceptVariable`` and ``EmbeddingVariable``, 
which represent random variables in a Probabilistic Graphical Model.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch

from ....annotations import _CONCEPT_TYPES
from .distributions import spec_for_param


def _broadcast(value, n: int, name: str):
    """Return a list of length ``n``: broadcast scalar or check list length.
    
    This is used to construct multiple independent variables with a single constructor call.
    """
    if isinstance(value, list):
        if len(value) != n:
            raise ValueError(
                f"{name}: expected a single value or a list of length {n}, "
                f"got list of length {len(value)}."
            )
        return list(value)
    return [value] * n


class Variable:
    """Abstract random variable.

    Holds the node name (``name``), the values it can take (``type``) and its
    event ``shape``. The family of its distribution is set by each
    :class:`~torch_concepts.nn.ParametricCPD` of it, so a model and its
    variational guide can use different families.

    Passing a list of names to the constructor returns a list of independent
    ``Variable`` instances (one per name); ``type``, ``shape`` and ``size`` may
    then be a single value (broadcast) or a per-name list.

    Not instantiated directly: use :class:`ConceptVariable` or
    :class:`EmbeddingVariable`.

    Parameters
    ----------
    names : str or list of str
        A single name builds one variable. A **list** of names builds one
        independent variable per name and returns them as a list; the remaining
        arguments are then either a single value (broadcast to every name) or a
        per-name list of the same length.
    type : {'binary', 'categorical', 'continuous'}
        The values the variable can take, as in
        :class:`~torch_concepts.annotations.Annotations`:

        - ``'binary'``: ``size`` independent bits, each ``0.`` or ``1.``;
        - ``'categorical'``: one of ``size`` classes, as a one-hot row;
        - ``'continuous'``: ``size`` real numbers.

        Required for a :class:`ConceptVariable`; an :class:`EmbeddingVariable`
        is continuous unless told otherwise. It sets which families a CPD of
        this variable can use, and whether belief propagation can enumerate it.
    shape : int or tuple of int or torch.Size, optional
        Event shape of a single realisation, e.g. ``(n_concepts, emb_dim)``.
        Mutually exclusive with ``size``; defaults to ``(1,)``. Not allowed
        together with ``members``.
    size : int, optional
        Shorthand for ``shape=(size,)``. When ``members`` is given this is
        instead the **per-member** size (default ``1``), and the total event
        width becomes ``len(members) * size``.
    members : list of str, optional
        Turn this into a **plate**: one variable whose event stacks the named
        members along the last dimension, each still addressable by its own name
        for queries, evidence and interventions. Only valid with a single
        (string) ``names`` and mutually exclusive with ``shape``.
    """

    #: The default ``type``; ``None`` makes ``type`` required.
    _default_type: Optional[str] = None

    def __new__(
        cls,
        names: Union[str, List[str]],
        type: Optional[Union[str, List[str]]] = None,
        shape: Union[int, Tuple, "torch.Size", List] = None,
        size: Optional[Union[int, List[int]]] = None,
        members: Optional[List[str]] = None,
    ):
        if cls is Variable:
            raise TypeError(
                "Variable is abstract: use ConceptVariable or EmbeddingVariable."
            )
        if isinstance(names, str):
            # Single variable — possibly a plate of named ``members``.
            return super().__new__(cls)
        if members is not None:
            raise TypeError(
                "`members` is only valid with a single (string) name — it makes that "
                "variable a plate of named members. Pass a list of names to create "
                "several independent variables instead."
            )
        if not isinstance(names, list) or not all(
            isinstance(n, str) for n in names
        ):
            raise TypeError(
                "`names` must be a string or a list of strings, "
                f"got {names.__class__.__name__}."
            )
        n = len(names)
        types = _broadcast(type, n, "type")
        shapes = _broadcast(shape, n, "shape")
        sizes = _broadcast(size, n, "size")
        return [
            cls(name, type=types[i], shape=shapes[i], size=sizes[i])
            for i, name in enumerate(names)
        ]

    def __init__(
        self,
        names: Union[str, List[str]],
        type: Optional[Union[str, List[str]]] = None,
        shape: Union[int, Tuple, "torch.Size"] = None,
        size: Optional[Union[int, List[int]]] = None,
        members: Optional[List[str]] = None,
    ):
        if not isinstance(names, str):
            return
        self.name: str = names
        # NOTE: ``type`` is the argument here, not the builtin.
        context = f"{self.__class__.__name__}({names!r})"

        if type is None:
            type = self._default_type
        if type not in _CONCEPT_TYPES:
            raise ValueError(
                f"{context}: `type` must be one of {_CONCEPT_TYPES}, got {type!r}."
            )
        self.type: str = type

        # A variable IS a plate: ``members`` names them, and by default it has
        # exactly one, coinciding with the variable's own name. There is no
        # second kind of variable, so there is no second branch below.
        if members is None:
            members = [self.name]
        else:
            if shape is not None:
                raise ValueError(
                    f"{context}: `members` and `shape` are mutually "
                    "exclusive — use `size` for the per-member size."
                )
            if (not isinstance(members, (list, tuple)) or not members
                    or not all(isinstance(m, str) for m in members)):
                raise ValueError(
                    f"{context}: `members` must be a non-empty "
                    "list of strings."
                )
            if len(set(members)) != len(members):
                raise ValueError(
                    f"{context}: duplicate member names in {members}."
                )

        # The event of ONE member: ``size`` gives its width, ``shape`` its full
        # (possibly multi-dimensional) event. Together with ``members`` this is
        # the variable's entire structural state — ``shape``, ``size`` and
        # ``member_size`` are all derived from it.
        if shape is not None and size is not None:
            raise ValueError(
                f"{context}: `shape` and `size` are mutually "
                "exclusive — provide one or the other, not both."
            )
        if size is not None:
            if not isinstance(size, int) or size <= 0:
                raise ValueError(
                    f"{context}: `size` must be a positive int, "
                    f"got {size!r}."
                )
            member_shape = torch.Size([size])
        elif shape is None:
            member_shape = torch.Size([1])
        else:
            member_shape = torch.Size(
                [shape] if isinstance(shape, int) else shape
            )
            if len(member_shape) == 0:
                raise ValueError("shape must be non-empty.")
            if any(d <= 0 for d in member_shape):
                raise ValueError(
                    f"{context}: all shape dimensions must be "
                    f"positive, got {tuple(member_shape)}."
                )

        self.members: List[str] = list(members)
        self._member_shape: torch.Size = member_shape

        # Set on a member view returned by ``member()``; points back to the plate.
        self._plate: Optional["Variable"] = None
        # Set on the handle returned by ``previous()``; points back to the variable.
        self._previous_of: Optional["Variable"] = None

    @property
    def is_plate(self) -> bool:
        """Whether the members were named explicitly rather than defaulted.

        Note this is **not** ``n_members > 1``: a one-member plate is a real
        thing (the high level builds one for a lone concept), and its member
        carries its own name, distinct from the variable's.
        """
        return self.members != [self.name]

    @property
    def plate(self) -> "Variable":
        """The plate this variable belongs to.

        For a member handle (from :meth:`member`) this is the owning plate; an
        ordinary variable and a plate are their own, so ``v.plate is v`` is the
        test for "not a member handle".
        """
        return self._plate if self._plate is not None else self

    @property
    def member_shape(self) -> torch.Size:
        """Event shape of a *single* member.

        ``(member_size,)`` for a plate; the variable's own :attr:`shape` for an
        ordinary variable, which is its own single member. Together with
        :attr:`n_members` this fully describes the canonical member layout
        ``(*leading, n_members, *member_shape)``.
        """
        return self._member_shape

    @property
    def n_members(self) -> int:
        """Number of named members: ``k`` for a plate, ``1`` otherwise."""
        return len(self.members)

    @property
    def member_axis(self) -> int:
        """Negative index of the member axis in the canonical member layout.

        ``-1`` when a member is a scalar event, ``-2`` for the usual
        ``(*leading, k, m)`` plate, and further left for a multi-dimensional
        member event. Negative so it is independent of how many leading
        (batch-like) dimensions a caller uses.
        """
        return - 1 - len(self._member_shape)

    def param_trailing_shape(self, param: Optional[str] = None) -> Tuple[int, ...]:
        """Trailing shape of one tensor in the canonical member layout.

        ``(n_members, *member_shape)`` for a realisation or an ordinary
        parameter. A parameter declaring ``param_event_ndims`` carries extra
        rank on top of the member event — ``MultivariateNormal``'s
        ``scale_tril`` is an ``(n, n)`` matrix where the member event is
        ``(n,)`` — so those axes are appended.
        """
        extra = 0
        if param is not None:
            # Also checks that a variable of this type has such a parameter.
            spec = spec_for_param(
                self.type, param, f"{type(self).__name__}({self.name!r})"
            )
            extra = spec.param_event_ndims.get(param, 0)
        member = tuple(self._member_shape)
        return (self.n_members, *member, *member[len(member) - extra:])

    def _fit(
        self,
        tensor: torch.Tensor,
        trailing: Tuple[int, ...],
        event_layout: bool = False,
    ) -> torch.Tensor:
        """Reshape ``tensor`` so its last axes are exactly ``trailing``.

        Examples:
        (8, 3, 4)   -> (8, 3, 4)      case 1: no change
        (8, 12)     -> (8, 3, 4)      case 3: reshape of the last axis
        (12,)       -> (3, 4)         case 3: no leading dim, reshape of the last axis
        (2, 5, 12)  -> (2, 5, 3, 4)   case 3: arbitrary leading dims, reshape of the last axis
        (8, 7)      -> ValueError: cannot read a tensor of shape (8, 7) as (*leading, 3, 4)

        ``event_layout`` says ``tensor`` comes from outside the engine (see
        :meth:`from_event`). With one member, ``(5, 1, 3)`` then reads as leading
        ``(5, 1)`` rather than as an already-fitted ``(5,)``.
        """
        n = len(trailing)
        # Already fitted. Strict ``>`` keeps a non-empty leading shape when both
        # readings are possible, which is the convention every engine expects.
        # An event-layout tensor of a single-member variable never carries the
        # member axis, so there a trailing 1 is a leading dimension instead.
        fitted = tensor.dim() > n and tuple(tensor.shape[-n:]) == trailing
        if fitted and not (event_layout and trailing[0] == 1):
            return tensor
        # The event is ranked; only the member axis is missing.
        if trailing[0] == 1 and tensor.dim() >= n - 1 and tuple(tensor.shape[-(n - 1):]) == trailing[1:]:
            return tensor.unsqueeze(tensor.dim() - (n - 1))
        # Flat: peel the shortest non-empty suffix that makes up one event.
        target = math.prod(trailing)
        seen, split = 1, tensor.dim()
        while split > 0:
            split -= 1
            seen *= tensor.shape[split]
            if seen >= target:
                break
        if seen != target and target == 1:
            split, seen = tensor.dim(), 1  # a width-1 event squeezed off
        if seen != target:
            raise ValueError(
                f"{type(self).__name__}({self.name!r}): cannot read a tensor of shape "
                f"{tuple(tensor.shape)} as (*leading, {', '.join(map(str, trailing))})."
            )
        return tensor.reshape(*tensor.shape[:split], *trailing)

    def _require_member_layout(
        self, tensor: torch.Tensor, param: Optional[str] = None
    ) -> None:
        """Raise unless ``tensor`` is already in the member layout.

        For helpers that treat the last axis as *one member's* event: handed a
        flat ``(*leading, size)`` row instead, they would silently mix members
        (a categorical plate's softmax taken over every member's classes) or
        address the wrong axis. Unlike :meth:`to_member`, nothing is inferred —
        the caller converts explicitly.
        """
        trailing = self.param_trailing_shape(param)
        n = len(trailing)
        if tensor.dim() >= n and tuple(tensor.shape[-n:]) == trailing:
            return
        what = "a value" if param is None else f"parameter {param!r}"
        read = "to_member(tensor)" if param is None else f"to_member(tensor, {param!r})"
        raise ValueError(
            f"{type(self).__name__}({self.name!r}): expected {what} in member layout "
            f"(*leading, {', '.join(map(str, trailing))}), got shape "
            f"{tuple(tensor.shape)}. Read a flat (*leading, size) tensor with "
            f"`variable.{read}` first."
        )

    def to_member(self, tensor: torch.Tensor, param: Optional[str] = None) -> torch.Tensor:
        """Read ``tensor`` into the canonical ``(*leading, n_members, *member_shape)`` layout."""
        return self._fit(tensor, self.param_trailing_shape(param))

    def from_event(self, tensor: torch.Tensor, param: Optional[str] = None) -> torch.Tensor:
        """Read a tensor produced outside the engine into the member layout.

        Evidence, query targets and a parametrization's outputs come in event
        layout ``(*leading, *shape)`` — a plate may also come member by member,
        which is unambiguous with more than one member. :meth:`to_member` would
        read a single-member ``(5, 1, 3)`` as an already-fitted cache with
        leading ``(5,)``; here it is leading ``(5, 1)``.

        PLAIN x: shape=(3,)
        (5, 1, 3)      -> (5, 1, 1, 3)   leading (5, 1)
        (5, 3)         -> (5, 1, 3)
        """
        return self._fit(tensor, self.param_trailing_shape(param), event_layout=True)

    def to_event(
        self, tensor: torch.Tensor, param: Optional[str] = None
    ) -> torch.Tensor:
        """Inverse of :meth:`to_member`: fold the member axis back into the event.

        PLATE c: 3 members x 4 states,  shape=(12,)
        (8, 3, 4)      -> (8, 12)
        (3, 4)         -> (12,)          empty leading
        (2, 5, 3, 4)   -> (2, 5, 12)     arbitrary leading
        (8, 12)        -> (8, 12)        already folded: no-op
        """
        trailing = self.param_trailing_shape(param)
        axis = tensor.dim() - len(trailing)
        if axis < 0 or tuple(tensor.shape[axis:]) != tuple(trailing):
            return tensor  # already folded: idempotent, like ``to_member``
        return tensor.flatten(axis, axis + 1)

    def leading_of(
        self, tensor: torch.Tensor, member: Optional[str] = None
    ) -> torch.Size:
        """Return the leading shape of ``tensor``, read as :meth:`from_event` reads it."""
        trailing = (1 if member is not None else self.n_members, *self._member_shape)
        fitted = self._fit(tensor, trailing, event_layout=True)
        return fitted.shape[: fitted.dim() - len(trailing)]
    
    def as_event(
        self, tensor: torch.Tensor, param: Optional[str] = None
    ) -> torch.Tensor:
        """Read ``tensor`` in whatever layout it has and return it in event layout."""
        return self.to_event(self.to_member(tensor, param), param)

    def to_flat(self, tensor: torch.Tensor) -> torch.Tensor:
        """A realisation as one flat row: ``(*leading, size)``.

        The layout realisations are reported in, so that a variable with a
        multi-dimensional event sits on the same annotated axis as every other.
        :meth:`to_event` keeps the event's own rank instead, which is what a
        parametrization module and a reported *parameter* want.
        """
        leading = tensor.shape[: tensor.dim() + self.member_axis]
        return tensor.reshape(*leading, self.size)

    def index_of(self, member: str) -> int:
        """Position of ``member`` along the member axis."""
        try:
            return self.members.index(member)
        except ValueError:
            raise KeyError(
                f"{type(self).__name__}({self.name!r}) has no member {member!r}; "
                f"members are {self.members}."
            ) from None

    def flat_columns(self, members: Union[str, List[str]]) -> List[int]:
        """Column indices of ``members`` in the *flat* ``(*leading, size)`` event.

        The flat layout is what leaves the mid level — the annotated output axis,
        and the ``[B, F]` tensors the low-level intervention modules index — so
        this is a boundary helper rather than the way members are addressed
        internally (that is ``tensor.select(member_axis, index_of(name))``).
        """
        if isinstance(members, str):
            members = [members]
        width = self.member_size
        return [
            i * width + offset
            for i in map(self.index_of, members)
            for offset in range(width)
        ]

    def member(self, name: str) -> "Variable":
        """A handle to a single member.

        The handle carries the member's name, per-member size and the plate's type,
        plus a back-reference to the owning plate so the graph routes the edge from it.
        """
        self.index_of(name)  # rejects a name that is not one of ours
        view = type(self)(name, type=self.type, size=self.member_size)
        # Set the back-reference to the owning plate.
        view._plate = self
        return view

    def previous(self) -> "Variable":
        """A handle to this variable at the time step before.

        In a transition CPD of a :class:`~torch_concepts.nn.DynamicBayesianNetwork`,
        for this variable ``z``, ``parents=[z.previous()]`` is the arc from ``z``
        at step ``t - 1`` to the child at step ``t``. The handle has the name,
        type and members of this variable; for a single member, take it
        from the handle, as in ``z.previous().member("z1")``.
        """
        # --- Checks ---
        # Only a variable or a plate has a step before.
        # A member takes it from its plate, and a handle cannot go one more step back.
        if self._plate is not None or self._previous_of is not None:
            raise ValueError(
                f"{type(self).__name__}({self.name!r}): previous() takes a variable "
                "or a plate, not a member or a handle from previous(). For a member "
                "at the step before, use plate.previous().member(name)."
            )

        # --- Handle ---
        # A copy of this variable, with the same name, type and members.
        layout = (
            {"size": self.member_size, "members": self.members}
            if self.is_plate else {"shape": self.member_shape}
        )
        view = type(self)(self.name, type=self.type, **layout)
        # Set the back-reference to the variable, which the DBN reads at the step before.
        view._previous_of = self
        return view

    @property
    def shape(self) -> torch.Size:
        """Event shape of the whole variable: the members stacked on one axis."""
        first, *rest = self._member_shape
        return torch.Size([self.n_members * first, *rest])

    @property
    def member_size(self) -> int:
        """Number of scalar elements in *one* member's event."""
        return math.prod(self._member_shape)

    @property
    def size(self) -> int:
        """Total number of scalar elements: ``math.prod(self.shape)``."""
        return self.n_members * self.member_size

    def member_of(
        self, tensor: torch.Tensor, member: str, param: Optional[str] = None
    ) -> torch.Tensor:
        """One member's slice of ``tensor``, in event layout — a view, no copy.

        ``tensor`` may be in either layout; it is read into the member layout
        first, so a caller holding a flat row and one holding a cached value
        get the same answer.
        """
        trailing = self.param_trailing_shape(param)
        fitted = self._fit(tensor, trailing)
        return fitted.select(fitted.dim() - len(trailing), self.index_of(member))

    def clamp_members(
        self, value: torch.Tensor, observed: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Overwrite observed members with their observed values.

        Evidence may cover only some of a variable's members, so this splices
        the observed ones into a value the model produced for all of them. Both
        sides are in member layout, so it is one masked write over the member
        axis rather than a per-member column assignment.

        The result is a fresh tensor: the caller caches ``value`` and reuses it
        as a parent input downstream, so writing in place would corrupt that
        cache and break autograd on the tensor the CPD produced.

        Raises
        ------
        ValueError
            If ``value`` is not in member layout. A flat ``(*leading, size)``
            row would put the member axis on a batch axis and overwrite rows
            instead of members.
        """
        self._require_member_layout(value)
        if not observed:
            return value
        stacked = value.clone()
        axis = value.dim() + self.member_axis
        for member, obs in observed.items():
            index = self.index_of(member)
            slot = stacked.select(axis, index)
            slot.copy_(obs.to(value.dtype).reshape(slot.shape))
        return stacked

    def __repr__(self) -> str:
        s = (
            f"{type(self).__name__}(name={self.name!r}, "
            f"type={self.type!r}, shape={tuple(self.shape)}"
        )
        # Show members only when they differ from the variable name (a plate).
        if self.members != [self.name]:
            s += f", members={self.members}"
        return s + ")"


class ConceptVariable(Variable):
    """An interpretable random variable.

    May be observed, latent, or deterministic (with a ``Delta`` CPD).
    """


class EmbeddingVariable(Variable):
    """A non-interpretable embedding variable, continuous by default.

    May be observed, latent, or deterministic (with a ``Delta`` CPD).
    """

    _default_type = "continuous"
