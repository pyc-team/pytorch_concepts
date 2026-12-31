"""ForwardInference — pytorch forward pass through a :class:`BayesianNetwork`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch

from ...factors.cpd import ParametricCPD
from ...graph.bayesian_network import BayesianNetwork
from ...variable import Variable
from ..utils import teacher_force
from ....outputs import InferenceOutput
from .base import TorchBaseInference


class ForwardInference(TorchBaseInference, ABC):
    """Abstract base class for torch based, forward-pass inference engines.

    The pass visits the variables in topological order and computes a value for
    each of them from its CPD, which its children then read. Concrete subclasses
    implement :meth:`_resolve`, which computes this value:
    :class:`DeterministicInference` takes the primary parameter of the
    distribution, :class:`AncestralSamplingInference` a sample, and
    :class:`MAPForwardInference` the mode.

    An observed variable takes its given value and its CPD is skipped, so
    evidence changes only the descendants of the variable, as an intervention
    does. To condition on evidence, use e.g. :class:`BeliefPropagation`.

    Subclasses declare their behaviour with two class attributes:

    - :attr:`is_stochastic` — whether :meth:`_resolve` produces a *realisation*
      (a sample or a mode) rather than a propagated parameter. Realisations are
      reported in ``out.samples``. It also sets the default :attr:`mode`.
    - :attr:`name` — the engine name used in messages and ``repr``.

    Parameters
    ----------
    pgm : BayesianNetwork
        The model to query. Must be directed: the pass walks ``pgm.levels`` in
        topological order, which only a ``BayesianNetwork`` provides.
    p_int : float, optional
        Teacher-forcing probability in ``[0, 1]``; see
        :class:`~torch_concepts.nn.modules.mid.inference.base.BaseInference`.
        ``1.0`` recovers independent CBM training, ``0.0`` joint training, and
        an intermediate value the CEM-style random-intervention (RandInt)
        regime. A variable, plate or plate member is forced only if the query holds
        its ground truth, as ``{"c": target}``; with ``{"c": None}`` its predicted value
        is propagated. If ``p_int > 0.0``, a query without any target raises an error.
    initial_temperature : float, optional
        Starting temperature of the relaxed-discrete distributions. Ignored by
        the deterministic engines, which never sample.
    annealing : str or callable, optional
        Temperature schedule: ``'constant'``, ``'exponential'``, ``'linear'``,
        or a custom ``f(step) -> float``. Advanced by :meth:`temperature_step`.
    annealing_rate : float, optional
        Decay rate consumed by the built-in ``annealing`` schedules.
    final_temperature : float, optional
        Lower bound of the built-in ``annealing`` schedules.
    parallelize_levels : bool, optional
        Dispatch the variables of one topological level with ``torch.jit.fork``.
        This currently gives no speed-up; see :meth:`predict_level`.

    Raises
    ------
    ValueError
        If ``p_int`` falls outside ``[0, 1]``.
    TypeError
        If ``pgm`` is not a directed :class:`BayesianNetwork`.
    """

    name = "ForwardInference"

    #: Whether :meth:`_resolve` produces realisations, reported in ``out.samples``.
    is_stochastic: bool = False

    def __init__(
        self,
        pgm: BayesianNetwork,
        p_int: float = 0.0,
        initial_temperature: float = 1.0,
        annealing: Union[str, Callable[[int], float]] = "constant",
        annealing_rate: float = 0.0,
        final_temperature: float = 1e-6,
        parallelize_levels: bool = False,
    ):
        super().__init__(
            pgm,
            initial_temperature=initial_temperature,
            annealing=annealing,
            annealing_rate=annealing_rate,
            final_temperature=final_temperature,
            p_int=p_int,
        )
        self._require_directed()
        # When True, variables in the same topological level (conditionally
        # independent given the previous levels) go through torch.jit.fork.
        self.parallelize_levels = bool(parallelize_levels)
        # Memoized required-variable sets, keyed by the (query, evidence) name
        # signature. The DAG is immutable, so a given signature always yields
        # the same set — for a training loop the signature is constant.
        self._required_cache: Dict[Tuple[frozenset, frozenset], set] = {}

    def __repr__(self) -> str:
        return self._format_repr(
            mode=self.mode,
            p_int=self.p_int,
            initial_temperature=self.initial_temperature,
            annealing=self.annealing,
            annealing_rate=self.annealing_rate,
            final_temperature=self.final_temperature,
            parallelize_levels=self.parallelize_levels,
        )

    @property
    def mode(self) -> str:
        """``"ancestral"`` if :attr:`is_stochastic`, ``"deterministic"`` otherwise."""
        return "ancestral" if self.is_stochastic else "deterministic"

    # ------------------------------------------------------------------
    # Per-variable and per-level prediction
    # ------------------------------------------------------------------

    def _format_evidence(
        self, variable: Variable, value: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Cast and reshape an observed value to the cached-value contract.

        Evidence bypasses the CPD, so there is no network output to align
        against: the value is cast to ``dtype``, the PGM's parameter dtype (what
        child CPDs expect as input), and read into the member layout the cache
        holds. A numel mismatch raises instead of silently broadcasting.
        """
        if value.is_floating_point():
            value = value.to(dtype)
        return variable.from_event(value)

    def _required_variables(self, query_names: set, evidence_names: set) -> set:
        """Variables whose value must be resolved to answer the query.

        Ancestral closure of the variables behind the queried names, walking
        parent -> variable and halting at a fully-observed variable (its value is
        clamped, so its parents are unreachable). A plate is a single variable, so
        the closure is O(number of CPDs), not O(members). Names that are plate
        members resolve to their owning variable. Memoized per name signature.
        """
        key = (frozenset(query_names), frozenset(evidence_names))
        cached = self._required_cache.get(key)
        if cached is not None:
            return cached

        resolve = self.pgm.resolve
        required: set = set()
        stack = [resolve(name) for name in query_names]
        while stack:
            var = stack.pop()
            if var in required:
                continue
            required.add(var)
            if var.name in evidence_names:
                continue  # whole-variable evidence clamps it; its parents are unreachable
            cpd = self.pgm.factors[var.name]
            stack.extend(resolve(p.name) for p in cpd.parents)

        self._required_cache[key] = required
        return required

    def _check_leading(
        self,
        variable: Variable,
        params: Dict[str, torch.Tensor],
        leading: torch.Size,
    ) -> None:
        """Raise unless every parameter the CPD returned carries the query's
        leading shape.

        A parametrization written for one batch axis (``x[:, -1]``, or most
        sequence layers) silently drops or folds the others; without this the
        engine would report that output as the variable's value.
        """
        for pname, t in params.items():
            got = t.shape[: t.dim() - len(variable.param_trailing_shape(pname))]
            if got != leading:
                if not leading:
                    raise ValueError(
                        f"{self.name}: the tensors of the query have no batch dimension. "
                        "For a single example, add one with x[None]."
                    )
                raise ValueError(
                    f"{self.name}: the CPD of {variable.name!r} returned {pname!r} "
                    f"with leading shape {tuple(got)}, but the query's is "
                    f"{tuple(leading)}. Its parametrization must keep every leading "
                    "dimension; a module that accepts a single batch axis needs them "
                    "flattened before the call and restored after."
                )

    def predict_variable(
        self,
        variable: Variable,
        cache: Dict[str, torch.Tensor],
        leading: torch.Size,
        temperature: torch.Tensor,
        evidence: Dict[str, torch.Tensor],
        query: Dict[str, torch.Tensor],
        evidence_names: set,
        layer_kwargs: Dict,
        member_evidence: Dict[str, torch.Tensor],
        member_query: Dict[str, torch.Tensor],
    ) -> Tuple[str, Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        """Evaluate one variable's CPD, applying evidence / teacher forcing.

        A fully-observed variable is clamped and its CPD is skipped (``params``
        is ``None``). ``member_evidence`` carries any individually-observed plate
        members (precomputed by the caller), which are spliced over the computed
        value (partial observation). ``member_query`` holds the targets of single
        plate members. Returns ``(name, params, value)``.
        """
        name = variable.name
        if name in evidence_names:
            # Pure (whole-variable) evidence: clamp to the observed value, skip the
            # CPD. ``_run`` has already formatted it.
            return name, None, evidence[name]

        cpd = self.pgm.factors[name]
        if cpd.is_root:
            params = cpd.root_params(leading)
        else:
            # ``cache`` is keyed by whole-variable names; the CPD resolves each
            # parent (slicing member-handle parents out of their plate's value).
            params = cpd(parent_values=cache, **layer_kwargs)
            self._check_leading(variable, params, leading)

        value = self._propagate(cpd, params, temperature)
        target = query.get(name)
        if target is not None:
            # A caller supplies the target in whatever layout it has — the high
            # level builds flat rows — so read it into the member layout
            # ``value`` is in. Without this a categorical plate would fall into
            # ``_align_gt``'s broadcast path and force the wrong values silently.
            value = teacher_force(
                value, variable.from_event(target), self.p_int, len(leading), name
            )
        if member_query:
            # Only the members with a target are forced.
            forced = cpd.clamp_members(value, member_query)
            value = teacher_force(value, forced, self.p_int, len(leading), name)
        # Partial-plate observation: splice the observed members over the computed
        # value (the CPD owns the column write). ``member_evidence`` is {} unless
        # this variable has individually-observed members.
        value = cpd.clamp_members(value, member_evidence)
        return name, params, value

    def predict_level(
        self,
        level: List[Variable],
        cache: Dict[str, torch.Tensor],
        leading: torch.Size,
        temperature: torch.Tensor,
        evidence: Dict[str, torch.Tensor],
        query: Dict[str, torch.Tensor],
        evidence_names: set,
        layer_kwargs: Dict[str, Dict],
        member_evidence: Dict[str, Dict[str, torch.Tensor]],
        member_query: Dict[str, Dict[str, torch.Tensor]],
    ) -> List[Tuple[str, Optional[Dict[str, torch.Tensor]], torch.Tensor]]:
        """Evaluate every variable in a topological level.

        Returns one ``(name, params, value)`` tuple per variable; ``params`` is
        ``None`` for fully-observed variables (their CPD is skipped).
        ``member_evidence`` and ``member_query`` map the name of a plate to the
        observed values and to the targets of its members.

        When :attr:`parallelize_levels` is enabled and the level holds more than
        one variable, each call is dispatched with :func:`torch.jit.fork`.
        Outside TorchScript, ``fork`` runs each call synchronously on the calling
        thread, so the results and the running time are those of the sequential
        path.
        """
        if not self.parallelize_levels or len(level) == 1:
            return [
                self.predict_variable(
                    var, cache, leading, temperature, evidence, query,
                    evidence_names, layer_kwargs.get(var.name, {}),
                    member_evidence.get(var.name, {}), member_query.get(var.name, {}),
                )
                for var in level
            ]

        futures = [
            torch.jit.fork(
                self.predict_variable,
                var, cache, leading, temperature, evidence, query,
                evidence_names, layer_kwargs.get(var.name, {}),
                member_evidence.get(var.name, {}), member_query.get(var.name, {}),
            )
            for var in level
        ]
        return [torch.jit.wait(f) for f in futures]

    def query(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
        evidence: Dict[str, torch.Tensor],
        layer_kwargs: Optional[Dict[str, Dict]] = None,
        n_samples: Optional[int] = None,
    ) -> InferenceOutput:
        """Run a forward pass in topological order, looping over variables.

        Only the queried variables and their ancestors are computed, up to the
        observed ones. A plate is a single variable, computed by one forward of
        its CPD; its members can also be queried and observed by name.

        In the output, ``params`` holds the distribution parameters of the
        queried variables, except the fully observed ones, whose CPD is skipped.
        ``samples``, for the engines that produce realisations, holds the value
        of every variable whose CPD was evaluated, queried or not.

        A name should appear in either ``query`` or ``evidence``, not both.

        Evidence on a plate member is **value forcing**: the CPD of the plate is
        evaluated, the value of the member is overwritten, and the descendants
        read the given value.

        Every tensor may carry any number of leading (batch-like) dimensions —
        ``(*leading, *event)`` — and the results come back with that same leading
        shape. The event always lives on the last axis.

        ``n_samples`` sets the batch size for an **unconditional** pass, where
        neither the evidence nor the query carries a tensor. It is ignored
        otherwise, since the supplied tensors already fix the leading shape. To
        sample a generative model, query the variables of interest, supply no
        evidence, and ask for ``n_samples`` draws.
        """
        query_names, cache, computed = self._run(
            query, evidence, layer_kwargs, n_samples
        )
        # Assemble once. ``params`` covers the queried names; ``samples`` covers
        # every variable the pass actually realised, queried or not — an ancestor
        # resolved only to reach the query is still a value the caller may want.
        return InferenceOutput(
            params=self._assemble_params(computed, query_names),
            samples=(
                self._assemble_samples(
                    {name: cache[name] for name in computed}, list(computed)
                )
                if self.is_stochastic else None
            ),
        )

    def _run(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
        evidence: Dict[str, torch.Tensor],
        layer_kwargs: Optional[Dict[str, Dict]] = None,
        n_samples: Optional[int] = None,
    ) -> Tuple[List[str], Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        """The pass itself, unassembled: ``(query_names, cache, computed)``.
        Split off :meth:`query` for ``RejectionSampling``, which needs the raw
        per-variable values rather than an :class:`InferenceOutput`."""
        query = self._normalize_query(query)
        query, evidence = self._validate_containers(query, evidence)
        layer_kwargs = layer_kwargs or {}

        query_names = list(query)
        leading = self._query_leading_shape(query, evidence, default=n_samples)

        # Whole-variable evidence clamps-and-skips its CPD; member evidence is
        # threaded to ``clamp_members`` (a no-op for the empty dict).
        evidence, member_evidence = self._split_evidence(evidence)
        query, member_query = self._split_query(query) if self.p_int > 0.0 else ({}, {})
        evidence_names = set(evidence)

        required = self._required_variables(set(query_names), evidence_names)
        # Formatted up front, and only where the pass reads it: the dtype lookup
        # walks the module tree, so it runs once per query rather than once per
        # evidence tensor.
        dtype = self._dtype()
        variables = self.pgm.variables
        evidence = {
            name: self._format_evidence(variables[name], value, dtype)
            for name, value in evidence.items()
            if variables[name] in required
        }
        temperature = self.temperature

        cache: Dict[str, torch.Tensor] = {}
        computed: Dict[str, Dict[str, torch.Tensor]] = {}
        for level in self.pgm.levels:
            active = [var for var in level if var in required]
            if not active:
                continue
            for name, params, value in self.predict_level(
                active, cache, leading, temperature, evidence, query,
                evidence_names, layer_kwargs, member_evidence, member_query,
            ):
                cache[name] = value
                if params is None:
                    continue  # fully-observed variable: clamped, no params emitted
                computed[name] = params

        return query_names, cache, computed

    @abstractmethod
    def _resolve(
        self,
        cpd: ParametricCPD,
        params: Dict[str, torch.Tensor],
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        """Turn a CPD's parameters into a ``(*leading, n_members, *member_shape)`` realisation.

        The one behavioural difference between the forward engines: a point
        estimate (:class:`DeterministicInference`), a reparameterised draw
        (:class:`AncestralSamplingInference`), or the CPD's mode
        (:class:`MAPForwardInference`).
        """

    def _propagate(
        self,
        cpd: ParametricCPD,
        params: Dict[str, torch.Tensor],
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        # Every resolver already works in the member layout the CPD's
        # parameters arrive in, so the realisation is cached as-is; the
        # conversion for downstream CPDs happens once, in ``resolve_value``.
        return self._resolve(cpd, params, temperature)