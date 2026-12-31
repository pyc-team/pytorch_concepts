"""BeliefPropagation — loopy sum-product inference over a :class:`ProbabilisticModel`."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch

from ...graph.probabilistic_model import ProbabilisticModel
from ...variable import Variable
from ....outputs import InferenceOutput
from ..utils import (
    enumerable_cardinality, factor_table, query_targets, require_exact_families,
    unpack_plates,
)
from .base import TorchBaseInference


#: A numerically safe stand-in for ``log 0`` in float32. Real ``-inf`` poisons
#: the "total minus self" exclusive sums with ``nan`` (``-inf - -inf``); ``-1e4``
#: is small enough that ``exp`` of it underflows to ``0`` in every ``logsumexp``
#: while staying finite under subtraction.
LOG0 = -1e4

#: One compiled bucket: ``(cardinalities, log-potential stack, edge ids)``.
#: The arity is ``len(cardinalities)`` — never stored twice.
_Bucket = Tuple[Tuple[int, ...], torch.Tensor, torch.Tensor]


class BeliefPropagation(TorchBaseInference):
    """Loopy belief propagation (sum-product) over a :class:`ProbabilisticModel`.

    Computes the marginal of one variable (or plate member) given the evidence,
    on a directed (:class:`BayesianNetwork`), undirected (:class:`MarkovNetwork`)
    or mixed graph.

    On a tree, enough iterations make BP exact; with loops it is the
    standard approximation.
    
    The whole pass is differentiable (unrolled message passing), so gradients
    flow from a marginal loss into every factor/CPD parametrization.
    
    NOTE: Every **free** (non-evidence) variable must be
    discrete with finite cardinality; continuous variables are supported as
    **observed evidence** feeding the factors' energies (the CRF case).
    A discrete variable needs a CPD with an exact family, ``Bernoulli`` or
    ``OneHotCategorical``. Relaxed families are not supported yet and raise an
    error.

    Parameters
    ----------
    pgm : ProbabilisticModel
        Any factor graph (directed, undirected, or mixed).
    iters : int, default 5
        Maximum number of synchronous (flooding) message-passing rounds.
    damping : float, default 0.0
        Weight in ``[0, 1)`` given to the *previous* factor->variable message. 
        ``0`` is no damping; larger values trade convergence speed for stability 
        on loopy graphs.
    tol : float, optional
        If set, stop early once the max absolute change in factor->variable
        messages drops below ``tol``.
    check_every : int, default 1
        How many rounds between convergence tests. Ignored when ``tol`` is 
        ``None`` (no test, no sync).
    init_noise : float, default 0.0
        Standard deviation of the perturbation applied to the initial
        factor->variable messages. ``0`` gives the classic uniform start.
    """

    name = "BeliefPropagation"

    def __init__(
        self,
        pgm: ProbabilisticModel,
        iters: int = 5,
        damping: float = 0.0,
        tol: Optional[float] = None,
        check_every: int = 1,
        init_noise: float = 0.0,
    ):
        if not isinstance(pgm, ProbabilisticModel):
            raise TypeError(
                f"BeliefPropagation requires a ProbabilisticModel, got {type(pgm).__name__}."
            )
        require_exact_families(pgm, self.name)
        super().__init__(pgm)
        if int(iters) < 1:
            raise ValueError(f"iters must be >= 1, got {iters!r}.")
        if not 0.0 <= float(damping) < 1.0:
            raise ValueError(f"damping must be in [0, 1), got {damping!r}.")
        if int(check_every) < 1:
            raise ValueError(f"check_every must be >= 1, got {check_every!r}.")
        if float(init_noise) < 0.0:
            raise ValueError(f"init_noise must be >= 0, got {init_noise!r}.")
        self.iters = int(iters)
        self.damping = float(damping)
        self.tol = None if tol is None else float(tol)
        self.check_every = int(check_every)
        self.init_noise = float(init_noise)

    def __repr__(self) -> str:
        return self._format_repr(
            iters=self.iters,
            damping=self.damping,
            tol=self.tol,
            check_every=self.check_every,
            init_noise=self.init_noise,
        )

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _norm(v: torch.Tensor) -> torch.Tensor:
        """normalize by subtracting the log-partition of the state axis."""
        return v - torch.logsumexp(v, dim=-1, keepdim=True)

    @staticmethod
    def _pad_states(v: torch.Tensor, card: int, states: int) -> torch.Tensor:
        """Widen a ``(..., card)`` block to ``(..., states)``, padding with :data:`LOG0`."""
        if card == states:
            return v
        pad = torch.full(
            (*v.shape[:-1], states - card), LOG0, dtype=v.dtype, device=v.device
        )
        return torch.cat([v, pad], dim=-1)

    @staticmethod
    def _on_state_axis(msg: torch.Tensor, a: int, arity: int) -> torch.Tensor:
        """``(..., card)`` -> ``(..., 1, …, card, …, 1)`` with ``card`` on state axis ``a``.

        How a message is broadcast onto its own axis of a factor's table.
        """
        block = [1] * arity
        block[a] = msg.shape[-1]
        return msg.reshape(*msg.shape[:-1], *block)

    # ------------------------------------------------------------------ query
    def query(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
        evidence: Dict[str, torch.Tensor],
    ) -> InferenceOutput:
        """Run loopy BP and return the queried variable's marginal in ``out.probs``
        (and, if the query carries a value, its probability in
        ``out.probabilities``).

        The marginal of a binary variable is ``P(x=1)``. A query with several
        variables or plate members raises ``ValueError``.
        """
        
        query = self._normalize_query(query)
        query, evidence = self._validate_containers(query, evidence)
        query_names = list(query)

        # One variable per query: a plate counts once per member, since BP
        # unpacks it into one node each.
        resolve = self.pgm.resolve
        n_vars = sum(
            1 if name != resolve(name).name else len(resolve(name).members)
            for name in query_names
        )
        if n_vars > 1:
            raise ValueError(
                f"{self.name}: query {query_names} names {n_vars} variables, but "
                "BeliefPropagation computes the marginal of a single variable. Query "
                "one variable (or plate member) at a time. For the joint of several, "
                "use PgmpyVariableElimination (exact, in `out.probabilities`) or the "
                "chain rule P(a, b | e) = P(a | e) * P(b | a, e): two queries, the "
                "second with `a` as evidence."
            )

        tensors = list(evidence.values()) + [v for v in query.values() if v is not None]
        leading = self._query_leading_shape(query, evidence)
        dtype = self._dtype()
        device = tensors[0].device if tensors else torch.device("cpu")

        # BP has no use for plates: it runs on a model where every member is its
        # own variable, so every factor scope entry is a single variable and the
        # enumeration is per member. Local, never a submodule — see unpack_plates.
        model = unpack_plates(self.pgm)
        member_blocks = self.member_evidence(evidence, dtype)
        targets = query_targets(self, query, member_blocks, model, dtype)

        # Active = free variables that participate in some factor. Model order,
        # so the node axis is deterministic across queries.
        nodes: List[Variable] = [
            v for v in model.variables.values()
            if model.factor_names_of(v.name) and v.name not in member_blocks
        ]
        if not nodes:
            return InferenceOutput(params=self._assemble_params({}, query_names))
        # Enumerability precondition: raises a clear error for a continuous free
        # variable. One unpacked member of a Bernoulli plate is one bit (2
        # states), which is exactly what makes this well defined.
        cards = [enumerable_cardinality(n) for n in nodes]

        bias, vid, pad, buckets = self._compile(
            model, nodes, cards, member_blocks, leading, dtype, device
        )

        # ══ R. READOUT ═════════════════════════════════════════════════════
        # No normalisation here: ``_marginal``'s softmax normalises anyway.
        # Every factor being degree-1 leaves no edges, and the bias is the answer.
        belief = bias
        if vid.numel():
            m_fv = self._run_message_passing(bias, vid, pad, buckets)
            belief = bias.index_add(-2, vid, m_fv)

        marginals = {
            n.name: self._marginal(n, belief[..., i, : cards[i]])
            for i, n in enumerate(nodes)
        }
        probabilities = None
        if targets is not None:
            # A single variable, so its target is a single member block.
            (member, target), = targets.items()
            probabilities = self._probability_at(marginals[member], target)
        return InferenceOutput(
            params=self._assemble_params(
                self.regroup_members(marginals, member_blocks), query_names
            ),
            probabilities=probabilities,
        )

    # ---------------------------------------------------------------- compile
    def _compile(
        self,
        model: "ProbabilisticModel",
        nodes: List[Variable],
        cards: List[int],
        member_blocks: Dict[str, torch.Tensor],
        leading: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[_Bucket]]:
        """Precompute stage ``P`` — everything the message loop reads.

        Returns ``(bias, vid, pad, buckets)``:

        - ``bias`` ``(*leading, V, n_states)`` — padding mask (:data:`LOG0` on
          states a variable does not have) plus every degree-1 factor's
          normalised table. Absorbing the unaries here removes them from the
          edge list entirely, so the loop has no "is this factor unary" branch.
        - ``vid`` ``(E,)`` — the node index of each edge.
        - ``pad`` ``(E, n_states)`` — which message entries are padding.
        - ``buckets`` — one entry per ``(arity, cardinalities)`` signature,
          holding the stacked log-potentials ``(*leading, n_b, *cards)`` and the
          edge ids ``(n_b, arity)`` of each factor's slots.
        """
        n_states = max(cards)
        vindex = {n.name: i for i, n in enumerate(nodes)}
        handles = {n.name: n for n in nodes}
        unary: List[List[torch.Tensor]] = [[] for _ in nodes]
        edge_var: List[int] = []
        raw: Dict[Tuple[int, ...], Tuple[List[torch.Tensor], List[List[int]]]] = {}

        for f in model.factors.values():
            # Free scope entries in scope order; ``fromkeys`` dedupes a
            # variable named twice (e.g. a plate and one of its members).
            free_vars = list(dict.fromkeys(
                v.name for v in f.scope if v.name in vindex
            ))
            table = factor_table(
                f, free_vars, handles, member_blocks, leading, dtype, device
            )
            if table is None:
                continue
            if len(free_vars) == 1:
                # A degree-1 factor's outgoing message is constant.
                unary[vindex[free_vars[0]]].append(self._norm(table))
                continue
            # Signature = the cardinality tuple; its length is the arity.
            tables, idx = raw.setdefault(
                tuple(cards[vindex[m]] for m in free_vars), ([], [])
            )
            tables.append(table)
            idx.append(list(range(len(edge_var), len(edge_var) + len(free_vars))))
            edge_var.extend(vindex[m] for m in free_vars)

        # One padded, unary-loaded row per variable.
        bias = torch.stack(
            [
                self._pad_states(
                    torch.stack(rows, dim=0).sum(dim=0) if rows
                    else torch.zeros(*leading, card, dtype=dtype, device=device),
                    card, n_states,
                )
                for card, rows in zip(cards, unary)
            ],
            dim=-2,
        )

        vid = torch.tensor(edge_var, dtype=torch.long, device=device)
        # Which message entries are states their variable does not have. Built
        # from the Python edge list rather than from ``vid``, so no device
        # round-trip is needed to know it.
        edge_cards = torch.tensor(
            [cards[i] for i in edge_var], dtype=torch.long, device=device
        )
        pad = torch.arange(n_states, device=device) >= edge_cards.unsqueeze(-1)
        buckets: List[_Bucket] = [
            (
                bcards,
                torch.stack(tables, dim=-len(bcards) - 1),
                torch.tensor(idx, dtype=torch.long, device=device),
            )
            for bcards, (tables, idx) in raw.items()
        ]
        return bias, vid, pad, buckets

    # --------------------------------------------------------- message passing
    def _run_message_passing(
        self,
        bias: torch.Tensor,
        vid: torch.Tensor,
        pad: torch.Tensor,
        buckets: List[_Bucket],
    ) -> torch.Tensor:
        """Synchronous (flooding) log-domain sum-product; returns the final
        factor->variable messages, shaped ``(*leading, E, n_states)``.

        The two half-steps have disjoint read/write sets — the factor half reads
        only the ``m_vf`` written by the variable half — so a whole round is one
        parallel update and no message is read "fresh" within its own round.

        Every axis is addressed from the *right*: the edge axis is always ``-2``
        and a bucket's ``d`` state axes are always the last ``d``. That is why
        the number of leading (batch-like) dimensions never appears here.
        """
        n_states = int(pad.shape[-1])
        lam = 1.0 - self.damping
        # The previous message is only needed to damp with or to measure
        # convergence against. On the defaults neither is asked for, so it is
        # not gathered at all.
        need_old = self.damping > 0.0 or self.tol is not None

        # Uniform (log 1 == 0) start, optionally perturbed, with the
        # padded states pinned at LOG0 so they stay inert for the whole run.
        m_fv = torch.zeros(
            *bias.shape[:-2], *pad.shape, dtype=bias.dtype, device=bias.device
        )
        if self.init_noise:
            m_fv = m_fv + self.init_noise * torch.randn_like(m_fv)
        m_fv = m_fv.masked_fill(pad, LOG0)

        # On-device residual — a Python float would force a host sync per round.
        residual = torch.zeros((), dtype=bias.dtype, device=bias.device)

        for step in range(self.iters):
            residual = torch.zeros_like(residual)

            # ─ variable -> factor: exclusive sum as total minus self ─────────
            # No clamp is needed on the subtraction. Padding is applied *last*
            # when a row is built, so a padded state holds exactly LOG0 in both
            # operands and never a finite value plus LOG0 — there is nothing to
            # cancel catastrophically. Those states stay hugely negative (so
            # every logsumexp ignores them) and are never read back anyway:
            # each gather below slices to its slot's own cardinality.
            total = bias.index_add(-2, vid, m_fv)
            m_vf = self._norm(total.index_select(-2, vid) - m_fv)

            # ─ factor -> variable: one batched logsumexp per bucket ──────────
            edge_ids: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            for bcards, phi, idx in buckets:
                arity = len(bcards)
                gathered = m_vf.index_select(-2, idx.reshape(-1)).reshape(
                    *m_vf.shape[:-2], idx.shape[0], arity, n_states
                )
                slots = [
                    self._on_state_axis(gathered[..., a, :card], a, arity)
                    for a, card in enumerate(bcards)
                ]

                # The full theta, built once per bucket.
                theta = phi
                for slot in slots:
                    theta = theta + slot

                # Exclusive by subtraction, marginalise the other slots.
                for a, card in enumerate(bcards):
                    new = torch.logsumexp(
                        theta - slots[a],
                        dim=[j - arity for j in range(arity) if j != a],
                    )
                    eid = idx[:, a]
                    old = m_fv.index_select(-2, eid)[..., :card] if need_old else None
                    if lam != 1.0:
                        new = lam * new + self.damping * old
                    new = self._norm(new)
                    if old is not None:
                        residual = torch.maximum(residual, (new - old).abs().amax())
                    edge_ids.append(eid)
                    values.append(self._pad_states(new, card, n_states))

            # Every edge is written by exactly one (bucket, slot) pair, so the
            # concatenated indices are a permutation of ``0..E-1`` and this is a
            # single out-of-place scatter (in-place would break autograd).
            m_fv = m_fv.index_copy(-2, torch.cat(edge_ids), torch.cat(values, dim=-2))

            # The only host sync, and only when a tolerance is asked for.
            if (
                self.tol is not None
                and (step + 1) % self.check_every == 0
                and residual.item() < self.tol
            ):
                break

        return m_fv

    @staticmethod
    def _marginal(variable: Variable, belief: torch.Tensor) -> torch.Tensor:
        """The marginal ``P(x)`` as ``probs``, shaped by ``variable``'s type.

        ``belief`` is the un-normalised log-belief over the variable's discrete
        states, shape ``(*leading, cardinality)``. A ``k``-way categorical gets
        the full ``(*leading, k)`` distribution, and a binary variable gets
        ``P(x=1)`` at ``(*leading, 1)``.
        """
        probs = torch.softmax(belief, dim=-1)
        if enumerable_cardinality(variable) == 2 and variable.size == 1:
            return probs[..., 1:2]
        return probs

    @staticmethod
    def _probability_at(marginal: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``P(x = target)`` from a :meth:`_marginal`, shaped ``(*leading,)``.

        A binary marginal is the width-1 ``P(x=1)``, matched by a 0/1 target; a
        categorical one the full distribution, matched by a one-hot target.
        """
        if target.shape[-1] == 1:
            return (target * marginal + (1 - target) * (1 - marginal)).squeeze(-1)
        return (target * marginal).sum(-1)
