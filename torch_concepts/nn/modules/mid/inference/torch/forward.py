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

    Concrete subclasses (:class:`DeterministicInference`,
    :class:`AncestralSamplingInference`,
    :class:`~.map_forward.MAPForwardInference`) implement :meth:`_resolve` to
    decide how each variable is realised — by propagating its canonical
    parameter, by ancestral sampling, or by taking the CPD's mode — and declare
    their behaviour with the class attributes below. All shared logic
    (topological traversal, evidence clamping, teacher forcing, temperature
    schedule) lives here.

    Subclasses declare their behaviour with two class attributes:

    - :attr:`is_stochastic` — whether :meth:`_resolve` produces a *realisation*
      rather than a propagated parameter. Controls whether realisations are
      reported in ``out.samples``, the reported :attr:`mode`, and whether
      :meth:`temperature_step` advances the temperature schedule. Set by the
      sampling engines and by :class:`~.map_forward.MAPForwardInference`, whose
      hard modes are realisations too (it overrides :attr:`mode` and ignores the
      temperature).
    - :attr:`name` — the engine name used in messages and ``repr``.

    Parameters
    ----------
    pgm : BayesianNetwork
        The model to query. Must be directed: the pass walks ``pgm.levels`` in
        topological order, which only a ``BayesianNetwork`` provides.
    p_int : float, optional
        Teacher-forcing probability in ``[0, 1]``; see
        :class:`~torch_concepts.nn.modules.mid.inference.base.BaseInference`.
        ``1.0`` recovers sequential/independent CBM training, ``0.0`` joint
        training, and an intermediate value the CEM-style random-intervention
        (RandInt) regime. Only applies to query entries that carry a target.
    initial_temperature : float, optional
        Starting temperature of the relaxed-discrete distributions. Ignored by
        the deterministic engines, which never sample.
    annealing : str or callable, optional
        Temperature schedule: ``'constant'``, ``'exponential'``, ``'linear'``,
        or a custom ``f(step) -> float``. Advanced by :meth:`step`.
    annealing_rate : float, optional
        Decay rate consumed by the built-in ``annealing`` schedules.
    parallelize_levels : bool, optional
        Evaluate the conditionally independent variables of one topological
        level concurrently via ``torch.jit.fork``. For a stochastic engine this
        makes the RNG draw order non-deterministic, trading reproducibility for
        speed.

    Raises
    ------
    ValueError
        If ``p_int`` falls outside ``[0, 1]``.
    TypeError
        If ``pgm`` is not a directed :class:`BayesianNetwork`.
    """

    name = "ForwardInference"

    #: Whether :meth:`_propagate` draws samples (vs. propagating a point estimate).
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
        # independent given the previous levels) are evaluated concurrently.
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
        """``"ancestral"`` for a sampling engine, ``"deterministic"`` otherwise.

        Derived from :attr:`is_stochastic` — the engine's behaviour is fixed by
        its class, not by a constructor flag.
        """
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
        query: Dict[str, Optional[torch.Tensor]],
        evidence_names: set,
        layer_kwargs: Dict,
        member_evidence: Dict[str, torch.Tensor],
    ) -> Tuple[str, Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        """Evaluate one variable's CPD, applying evidence / teacher forcing.

        A fully-observed variable is clamped and its CPD is skipped (``params``
        is ``None``). ``member_evidence`` carries any individually-observed plate
        members (precomputed by the caller), which are spliced over the computed
        value (partial observation). Returns ``(name, params, value)``.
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
        query: Dict[str, Optional[torch.Tensor]],
        evidence_names: set,
        layer_kwargs: Dict[str, Dict],
        observed_members: Dict[str, Dict[str, torch.Tensor]],
    ) -> List[Tuple[str, Optional[Dict[str, torch.Tensor]], torch.Tensor]]:
        """Evaluate every variable in a topological level.

        Returns one ``(name, params, value)`` tuple per variable; ``params`` is
        ``None`` for fully-observed variables (their CPD is skipped).
        ``observed_members`` maps a variable name to its individually-observed
        plate members (precomputed once per query).

        When :attr:`parallelize_levels` is enabled and the level holds more than
        one variable, each call is dispatched with :func:`torch.jit.fork` (real
        interop-thread parallelism, autograd-aware); otherwise they run
        sequentially. For a stochastic engine the per-thread RNG order is not
        deterministic, so parallelism trades reproducibility for speed.
        """
        if not self.parallelize_levels or len(level) == 1:
            return [
                self.predict_variable(
                    var, cache, leading, temperature, evidence, query,
                    evidence_names, layer_kwargs.get(var.name, {}),
                    observed_members.get(var.name, {}),
                )
                for var in level
            ]

        futures = [
            torch.jit.fork(
                self.predict_variable,
                var, cache, leading, temperature, evidence, query,
                evidence_names, layer_kwargs.get(var.name, {}),
                observed_members.get(var.name, {}),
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

        A plate is a single variable: one forward produces all its members'
        parameters stacked together. Each queried name reads its result from the
        owning variable — the whole stacked output for the variable/plate name, or
        a column slice for an individual member. Only variables in the ancestral
        closure of the query run (evidence halts the upward walk), so the pass is
        O(number of CPDs), independent of how many members a plate has.

        A name should appear in either ``query`` or ``evidence``, not both.

        Member (partial-plate) evidence is **value forcing**: the member's column
        is overwritten after the plate is produced and the forced value propagates
        to descendants, contributing no likelihood of its own.

        Every tensor may carry any number of leading (batch-like) dimensions —
        ``(*leading, *event)`` — and the results come back with that same leading
        shape. The event always lives on the last axis.

        ``n_samples`` sets the batch size for an **unconditional** pass, where
        neither the evidence nor the query carries a tensor to read one from —
        i.e. every root is drawn from its own prior. Ignored otherwise, since the
        supplied tensors already fix the leading shape. This is how a generative
        model is sampled: query the variables of interest, supply no evidence,
        and ask for ``n_samples`` draws.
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
        evidence, observed_members = self._split_evidence(evidence)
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
                evidence_names, layer_kwargs, observed_members,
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
        (:class:`~.map_forward.MAPForwardInference`).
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