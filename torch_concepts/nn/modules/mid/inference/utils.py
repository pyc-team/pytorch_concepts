"""Distribution utilities shared across all inference backends.

Backend-agnostic helpers used by every engine, whichever backend it runs on:
temperature schedules, event reshaping, exact distribution construction,
teacher forcing, the discrete-state count and factor-table enumeration an
enumeration-based engine needs, and plate unpacking for the engines that would
rather not know about plates.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Optional, Union

import torch
import torch.distributions as dist
import torch.nn as nn

from ..distributions import spec_for
from ..factors.cpd import ParametricCPD
from ..graph.probabilistic_model import ProbabilisticModel
from ..variable import Variable


# ---------------------------------------------------------------------------
# Teacher forcing
# ---------------------------------------------------------------------------
# Shared by both backends: ``ForwardInference`` applies it to the value it
# propagates, ``PyroBaseInference.model_fn`` to the value a sample site caches.
# See ``BaseInference``'s ``p_int`` for what the rate means.

def _align_gt(
    gt: torch.Tensor, ref: torch.Tensor, name: Optional[str] = None
) -> torch.Tensor:
    """Cast and reshape ground-truth tensor to match the dtype and shape of ref.

    Step-by-step:
    1. Cast ``gt`` to ``ref``'s dtype so arithmetic ops don't raise type errors
       (e.g. LongTensor label vs FloatTensor network output).
    2. If shapes already match after the cast, return immediately.
    3. Handle the common "extra trailing 1" mismatches that arise when some
       code paths squeeze scalars and others don't:
       - ``gt`` has one more dim than ``ref`` and its last dim is 1 → squeeze it off.
       - ``gt`` has one fewer dim than ``ref`` and ``ref``'s last dim is 1 → unsqueeze.
    4. Finally, broadcast ``gt`` to exactly ``ref``'s shape so downstream ops
       (e.g. per-element masking) can use ``gt`` in place of ``ref``.

    Step 4 also silently rescues genuinely wrong targets — e.g. a ``(B,)`` label
    stretched across a ``(B, k)`` output — so a broadcast that is not one of the
    trailing-1 cases warns once per (name, shape) pair.
    """
    aligned = gt.to(ref.dtype) if gt.dtype != ref.dtype else gt
    if aligned.shape == ref.shape:
        return aligned

    original_shape = tuple(aligned.shape)
    if aligned.dim() == ref.dim() + 1 and aligned.shape[-1] == 1:
        aligned = aligned.squeeze(-1)
    elif aligned.dim() + 1 == ref.dim() and ref.shape[-1] == 1:
        aligned = aligned.unsqueeze(-1)
    if aligned.shape == ref.shape:
        return aligned

    _warn_broadcast(name, original_shape, tuple(ref.shape))
    return aligned.expand_as(ref)


# (name, target shape, reference shape) triples already warned about, so a
# training loop reports a suspicious target once rather than every step.
_BROADCAST_WARNED: set = set()


def _warn_broadcast(name: Optional[str], gt_shape: tuple, ref_shape: tuple) -> None:
    key = (name, gt_shape, ref_shape)
    if key in _BROADCAST_WARNED:
        return
    _BROADCAST_WARNED.add(key)
    target = f"for {name!r}" if name else "for a query variable"
    warnings.warn(
        f"Teacher forcing {target}: the target of shape {gt_shape} does not match "
        f"the predicted shape {ref_shape} and is being broadcast to fit. This is "
        "usually a mis-shaped label (e.g. class indices where a one-hot or "
        "per-element target is expected); pass a target of shape "
        f"{ref_shape} to silence this.",
        UserWarning,
        stacklevel=3,
    )


def teacher_force(
    nn_value: torch.Tensor,
    gt: torch.Tensor,
    p_int: float,
    n_leading: int,
    name: Optional[str] = None,
) -> torch.Tensor:
    """Stochastically replace nn_value with ground truth at rate p_int.

    The draw is per leading (batch-like) element: ``n_leading`` says how many of
    ``nn_value``'s dimensions are leading, so a variable is forced or not as a
    whole, whatever its event shape and however many batch axes there are.

    A rate strictly between 0 and 1 is CEM's **RandInt**; see
    :class:`~torch_concepts.nn.modules.mid.inference.base.BaseInference`'s
    ``p_int``.
    """
    aligned = _align_gt(gt, nn_value, name)
    if p_int >= 1.0:
        return aligned
    if p_int <= 0.0:
        return nn_value
    mask_shape = nn_value.shape[:n_leading] + (1,) * (nn_value.dim() - n_leading)
    mask = (torch.rand(mask_shape, device=nn_value.device) < p_int).to(nn_value.dtype)
    return mask * aligned + (1.0 - mask) * nn_value


def enumerable_cardinality(variable: Variable) -> int:
    """Number of discrete states of ``variable``.

    Used by the enumeration-based engines
    (:class:`~torch_concepts.nn.BeliefPropagation`,
    :class:`~torch_concepts.nn.PgmpyVariableElimination`) to size the state axis
    of a variable's messages and to build a factor's log-potential table.

    - ``'binary'`` with ``size == 1`` -> ``2`` (states ``0`` and ``1``).
    - ``'categorical'`` -> ``variable.size`` (one state per class).

    Read off the variable's type, for Bayesian and Markov networks alike.

    Parameters
    ----------
    variable : Variable
        The variable whose discrete states are being counted.

    Returns
    -------
    int
        The number of states.

    Raises
    ------
    ValueError
        If the variable cannot be enumerated — either a ``size > 1`` binary
        variable (a set of independent bits, not one variable) or a continuous
        one.
    """
    if variable.type == "categorical":
        return variable.size
    if variable.type == "binary":
        if variable.size == 1:
            return 2
        raise ValueError(
            f"Variable {variable.name!r}: a size>1 binary variable is a set of "
            "independent bits, not a single enumerable variable. Model each bit "
            "as its own binary variable, or use a categorical one."
        )
    raise ValueError(
        f"Variable {variable.name!r}: a continuous variable is not discretely "
        "enumerable, so it cannot be a free (queried/latent) variable under an "
        "enumeration-based engine (belief propagation, variable elimination). "
        "Observe it as evidence, or declare it binary or categorical."
    )


# ---------------------------------------------------------------------------
# Factor enumeration
# ---------------------------------------------------------------------------
# How an enumeration-based engine turns a *parametrized* factor into a plain
# table of numbers. Shared by every such engine — ``BeliefPropagation`` runs the
# tables through message passing, ``PgmpyVariableElimination`` hands them to
# pgmpy — so the enumeration itself lives here, next to its collaborator
# ``enumerable_cardinality`` and to ``unpack_plates``.


def encode_states(
    variable: Variable,
    states: torch.Tensor,
    leading: torch.Size,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Value tensor for a whole *grid* of discrete states of ``variable``.

    ``states`` is a ``(grid,)`` vector of state indices; the result is
    ``(grid, *leading, width)`` — scalar ``{0., 1.}`` for a binary variable,
    one-hot otherwise — broadcast (as a view) over the leading dimensions.
    Batching the grid into a leading axis is what lets a factor's whole
    table come out of a *single* ``log_potential`` call instead of one call
    per cell.
    """
    card = enumerable_cardinality(variable)
    if card == 2 and variable.size == 1:
        width = 1
        flat = states.to(dtype).unsqueeze(-1)
    else:
        width = variable.size
        flat = torch.nn.functional.one_hot(states, variable.size).to(dtype)
    grid = int(states.shape[0])
    return flat.reshape(grid, *([1] * len(leading)), width).expand(
        grid, *leading, width
    )


def factor_table(
    factor,
    free_variables: List[str],
    handles: Dict[str, Variable],
    member_blocks: Dict[str, torch.Tensor],
    leading: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Log-potential table over ``free_variables`` (axis order preserved).

    The free grid is enumerated into a **leading** axis and scored in one
    ``factor.log_potential`` call — uniform for CPDs and energy-based
    potentials alike, since both accept any number of leading dimensions.
    Observed variables read their value from ``member_blocks`` and are baked
    in (factor reduction), which is also how *continuous* evidence enters.
    Returns ``None`` when the factor has no free variable: it is then a
    constant w.r.t. the active variables and contributes nothing.

    The result is shaped ``(*leading, *free_cards)`` — the state axes are
    appended after however many leading dimensions the query carries.

    NOTE: folding the grid into the batch is transparent to any module that
    acts **per element**, including ``nn.Dropout`` — its mask has the shape
    of its input, so every cell of the table still gets an independent mask,
    exactly as when the cells were scored one call at a time. What *does*
    change is a module that couples across the batch (``BatchNorm`` in
    training mode, or anything reducing over the batch axis): its statistics
    are now taken over ``grid * leading`` rows rather than ``leading``. Such
    a module makes ``log_potential`` batch-dependent, which is outside the
    factor contract to begin with.

    """
    free_cards = [enumerable_cardinality(handles[m]) for m in free_variables]
    if not free_cards:
        return None
    grid = math.prod(free_cards)

    # ``cartesian_prod`` enumerates in C order (last slot varies fastest),
    # which is what makes the final reshape map axis ``a`` to slot ``a``.
    states = torch.cartesian_prod(
        *[torch.arange(c, device=device) for c in free_cards]
    ).reshape(grid, len(free_cards))
    blocks: Dict[str, torch.Tensor] = {
        m: encode_states(handles[m], states[:, a], leading, dtype)
        for a, m in enumerate(free_variables)
    }

    def block(name: str) -> torch.Tensor:
        """This variable's ``(grid, *leading, width)`` value: enumerated or observed."""
        if name in blocks:
            return blocks[name]
        observed = member_blocks[name]
        return observed.unsqueeze(0).expand(grid, *observed.shape)

    assignment = {v: block(v.name) for v in factor.scope}

    logp = factor.log_potential(assignment).reshape(grid, *leading)
    # (grid, *leading) -> (*leading, grid) -> (*leading, *free_cards)
    return torch.movedim(logp, 0, -1).reshape(*leading, *free_cards)


def query_targets(
    engine,
    query: Dict[str, Optional[torch.Tensor]],
    member_blocks: Dict[str, torch.Tensor],
    model: ProbabilisticModel,
    dtype: torch.dtype,
) -> Optional[Dict[str, torch.Tensor]]:
    """In an enumeration engine (:class:`~torch_concepts.nn.BeliefPropagation`,
    :class:`~torch_concepts.nn.PgmpyVariableElimination`) a tensor in the query
    is a **target**: the value ``q`` whose probability ``P(Q=q | E)`` the engine
    reports in ``out.probabilities``. This
    function turns those values into the same per-member layout as the evidence,
    so the engine can read a marginal at the target (BP) or clamp the target
    next to the evidence (VE).

    In order, it:

    1. Returns ``None`` unless *every* query entry carries a tensor. 
       In a mixed query (``{"a": t, "b": None}``) the given values 
       are ignored, unchecked, and ``out.probabilities`` stays ``None``.
    2. Encodes the values with ``engine.member_evidence``, exactly as evidence
       is encoded: a variable, a plate and a single member all become one
       ``(*leading, width)`` block per member.
    3. Raises if a target member is also observed in ``member_blocks``: a
       variable is either queried or observed, not both.
    4. Raises if a target member is in no factor: the model gives it no
       distribution to take a probability from.
    5. Raises if a target is not a discrete state: a binary member (two
       states, size 1) needs a 0/1 column, a categorical one a one-hot row. A
       continuous variable has no states and fails in
       :func:`enumerable_cardinality`.
    """
    if not query or any(v is None for v in query.values()):
        return None
    targets = engine.member_evidence(query, dtype)
    observed = sorted(targets.keys() & member_blocks.keys())
    if observed:
        raise ValueError(
            f"{engine.name}: variables {observed} appear in both query and "
            "evidence; a variable is either queried or observed, not both."
        )
    for member, t in targets.items():
        if not model.factor_names_of(member):
            raise ValueError(
                f"{engine.name}: query variable {member!r} is in no factor, so the "
                "model assigns it no distribution."
            )
        variable = model.variables[member]
        # A binary member is one 0/1 column, a categorical one a one-hot row.
        binary = enumerable_cardinality(variable) == 2 and variable.size == 1
        valid = ((t == 0) | (t == 1)).all()
        if not binary:
            valid = valid & (t.sum(-1) == 1).all()
        if not valid:
            raise ValueError(
                f"{engine.name}: query target for {member!r} must be "
                + ("0 or 1." if binary else "one-hot.")
            )
    return targets


def make_temperature_schedule(
    initial_temperature: float,
    annealing: Union[str, Callable[[int], float]],
    annealing_rate: float,
    final_temperature: float = 1e-6,
) -> Callable[[int], float]:
    """Build a ``step -> temperature`` schedule.

    ``annealing`` may be ``'constant'``, ``'exponential'`` (decays as
    ``T0 * exp(-rate * step)``), ``'linear'`` (decays as ``T0 - rate * step``),
    or a user-supplied callable.

    Both decays are clamped below at ``final_temperature``, so the schedule
    reaches a floor and stays there rather than sliding towards zero: a relaxed
    sample is only useful while its gradient is, and a temperature that keeps
    shrinking eventually makes every draw a one-hot with a vanishing gradient.
    Around ``0.1`` a Concrete draw already puts ~94% of its mass on one state.
    A user-supplied callable is returned untouched and is responsible for its
    own floor.
    """
    if callable(annealing):
        return annealing
    floor = float(final_temperature)
    if annealing == "constant":
        return lambda step: float(initial_temperature)
    if annealing == "exponential":
        return lambda step: max(
            floor, float(initial_temperature) * math.exp(-annealing_rate * step)
        )
    if annealing == "linear":
        return lambda step: max(
            floor, float(initial_temperature) - annealing_rate * step
        )
    raise ValueError(
        f"Unknown annealing schedule {annealing!r}. Use "
        "'constant', 'exponential', 'linear', or pass a callable."
    )


#: Hard counterpart of each relaxed family. The estimators draw *exact*
#: samples so that equality matching works, even from a CPD given a
#: Concrete/relaxed family for gradient flow.
EXACT_FAMILY: Dict[type, type] = {
    dist.RelaxedBernoulli: dist.Bernoulli,
    dist.RelaxedOneHotCategorical: dist.OneHotCategorical,
}

# The straight-through families are looked up by exact key too, so they need
# their own entries — a subclass of RelaxedBernoulli does not match it here.
try:
    import pyro.distributions as _pyro_dist
except ImportError:  # pragma: no cover - pyro not installed
    pass
else:
    EXACT_FAMILY[_pyro_dist.RelaxedBernoulliStraightThrough] = dist.Bernoulli
    EXACT_FAMILY[_pyro_dist.RelaxedOneHotCategoricalStraightThrough] = dist.OneHotCategorical


def build_in_member_layout(
    variable: Variable,
    spec,
    params: Dict[str, torch.Tensor],
    make: Callable[[Dict[str, torch.Tensor]], dist.Distribution],
) -> dist.Distribution:
    """Build ``make(params)`` over the canonical member layout.

    Parameters are reshaped to ``(*leading, n_members, *member_shape)``, so the
    family sees **one member per batch row**: ``k`` members of ``m`` classes are
    ``k`` independent categoricals rather than one distribution over ``k*m``
    classes, and that now falls out of the layout instead of needing a fold,
    build, wrap and reshape-back round trip.

    The member axis and the member's own event are then reinterpreted as the
    event, leaving ``batch_shape == (*leading,)`` — what a ``pyro.plate`` over
    the batch needs, and what makes ``log_prob`` return one score per leading
    element. ``spec.event_ndims`` is subtracted because a family such as
    ``OneHotCategorical`` already claims its trailing class axis as its event.
    """
    member = {name: variable.to_member(t, name) for name, t in params.items()}
    return dist.Independent(
        make(member), 1 + len(variable.member_shape) - spec.event_ndims
    )


def build_distribution(
    cpd: ParametricCPD,
    params: Dict[str, torch.Tensor],
    family: Optional[type] = None,
) -> dist.Distribution:
    """Build the exact distribution of ``cpd``'s variable, given ``params``.

    ``family`` overrides which distribution class is built — how an estimator
    asks for a *hard* draw from a CPD with a relaxed family (see
    :data:`EXACT_FAMILY`). ``cpd.dist_kwargs`` (a Concrete family's
    temperature) belongs to the CPD's own family, so it is dropped when the
    family is overridden.

    The result always has ``batch_shape == (*leading,)`` and
    ``event_shape == (n_members, *member_shape)``, so ``log_prob`` returns one
    score per leading element and a draw comes back in the member layout.
    """
    D = family if family is not None else cpd.distribution
    dist_kwargs = {} if family is not None else cpd.dist_kwargs
    spec = spec_for(D, f"Variable {cpd.variable.name!r}")
    return build_in_member_layout(
        cpd.variable, spec, params, lambda p: D(**p, **dist_kwargs)
    )


# ---------------------------------------------------------------------------
# Plates
# ---------------------------------------------------------------------------

class _MemberSlice(nn.Module):
    """One plate member's columns out of the plate's shared parametrization head.

    A plate's head emits all ``k`` members' parameters in one flat row; an
    unpacked member variable wants only its own. The head object itself is
    shared by all ``k`` slices, so the unpacked model trains the same weights as
    the packed one.
    """

    def __init__(self, head: nn.Module, cols: slice):
        super().__init__()
        self.head = head
        self.cols = cols

    def forward(self, *args, **kwargs):
        return self.head(*args, **kwargs)[..., self.cols]


def unpack_plates(pgm: ProbabilisticModel) -> ProbabilisticModel:
    """A copy of ``pgm`` with one ordinary variable per plate member.

    For an engine that has no reason to know what a plate is — belief
    propagation, say — this removes the concept entirely: every variable has one
    member, so every factor scope entry is a single variable. Returns ``pgm``
    itself when it holds no plate. The copy of a subclass of
    ``BayesianNetwork``, such as a ``DynamicBayesianNetwork``, is a plain
    ``BayesianNetwork``.

    A plate's CPD becomes ``k`` CPDs, one per member, sharing the plate's head
    through :class:`_MemberSlice`. That is exact: a plate's members are
    conditionally independent given the parents, so ``log p(c_1..c_k | pa)``
    equals ``sum_i log p(c_i | pa)``. Every other factor keeps its identity and
    only has its plate inputs replaced by the members, in order — which is the
    same concatenated row the plate produced.

    The result is a **separate** model sharing the original's modules. Callers
    must not register it as a submodule: ``state_dict`` does not deduplicate
    shared modules, so doing so would double the checkpoint and rename its keys.

    Raises
    ------
    ValueError
        If a plate appears in a :class:`ParametricPotential`'s scope. An energy
        module ties its whole scope together, so those members are not
        separable; declare them as individual variables instead.
    """
    from ..factors.potential import ParametricPotential
    from ..graph.bayesian_network import BayesianNetwork

    if not any(v.is_plate for v in pgm.variables.values()):
        return pgm

    # Every plate expands to its members; everything else is reused as-is, so a
    # factor that touches no plate keeps working on the very same objects.
    by_name: Dict[str, Variable] = {}
    for var in pgm.variables.values():
        if not var.is_plate:
            by_name[var.name] = var
            continue
        for name in var.members:
            handle = var.member(name)
            # A member handle points back at its plate, and the adjacency map is
            # keyed by that plate — which is not a registered variable here.
            handle._plate = None
            by_name[name] = handle

    def unpacked(v: Variable) -> List[Variable]:
        """``v``'s stand-ins: a plate's members, anything else just itself."""
        return [by_name[m] for m in (v.members if v.plate is v else [v.name])]

    factors: List = []
    for factor in pgm.factors.values():
        if isinstance(factor, ParametricPotential):
            if any(v.is_plate for v in factor.scope):
                plates = [v.name for v in factor.scope if v.is_plate]
                raise ValueError(
                    f"unpack_plates: potential {factor.name!r} has plates {plates} in "
                    "its scope. An energy module ties its whole scope together, so a "
                    "plate's members are not separable there — declare them as "
                    "individual variables instead."
                )
            scope = [by_name[v.name] for v in factor.scope]
            factors.append(
                factor if scope == factor.scope else ParametricPotential(
                    scope=scope,
                    parametrization=dict(factor.parametrization),
                    name=factor.name,
                    aggregate=factor._aggregate_arg,
                )
            )
            continue

        parents = [p for v in factor.parents for p in unpacked(v)]
        child = factor.variable
        if not child.is_plate:
            # Compare the whole scope, not just the parents: a *member handle*
            # keeps a back-reference to its plate, which the graph rejects as
            # "not the registered variable", so it has to be swapped out too.
            scope = [by_name[child.name], *parents]
            factors.append(
                factor if scope == factor.scope else ParametricCPD(
                    scope[0],
                    parametrization=dict(factor.parametrization),
                    parents=parents,
                    aggregate=factor._aggregate_arg,
                    trunk=factor.trunk,
                    distribution=factor.distribution,
                    dist_kwargs=factor.dist_kwargs,
                )
            )
            continue

        width = child.member_size
        for name in child.members:
            start = child.index_of(name) * width
            cols = slice(start, start + width)
            factors.append(ParametricCPD(
                by_name[name],
                parametrization={
                    p: _MemberSlice(mod, cols)
                    for p, mod in factor.parametrization.items()
                },
                parents=parents,
                aggregate=factor._aggregate_arg,
                trunk=factor.trunk,
                distribution=factor.distribution,
                dist_kwargs=factor.dist_kwargs,
            ))

    # A subclass, such as DynamicBayesianNetwork, may take other arguments: rebuild the base class.
    cls = BayesianNetwork if isinstance(pgm, BayesianNetwork) else type(pgm)
    return cls(variables=list(by_name.values()), factors=factors)
