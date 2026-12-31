"""BaseProposal — modular proposal distribution for importance sampling.

An importance-sampling proposal is a *joint* distribution
:math:`q_\\phi(z \\mid e)` over all the **non-evidence** variables ``z`` of a
:class:`BayesianNetwork`, conditioned on the evidence ``e`` of the query. It is
factorised autoregressively along the network's topological order::

    q_phi(z | e) = prod_i  q_phi( x_i | PA_i, e )         (i ranges over non-evidence vars)

It has two properties:

* **Evidence-awareness.** Every factor receives the evidence on all the observed
  variables, so a root may condition on the observation of a leaf. Ancestral
  sampling only uses the evidence on the ancestors of a variable.
* **Clamping.** Evidence variables are clamped to their observed value and are
  *not* sampled, so they contribute no proposal density.

Subclassing
-----------
The common case only requires implementing :meth:`propose`, which returns the
*distribution parameters* (the same ``{param_name: tensor}`` schema a
:class:`ParametricCPD` produces) for one non-evidence variable. The base
:meth:`sample` then handles the topological traversal, evidence clamping,
reparameterised sampling, and ``log q`` accumulation — building the relaxed
distribution from those parameters so the proposal stays in the *same family*
as the variable's model CPD (which keeps the ``p / q`` density ratio well
defined). For full control over the joint (e.g. a non-model proposal family or
a non-BN factorisation), override :meth:`sample` directly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Set, Tuple

import torch
import torch.nn as nn

import torch.distributions as dist

from ....graph.bayesian_network import BayesianNetwork
from ....variable import Variable
from ..utils import build_relaxed_distribution


_BERNOULLI = (dist.Bernoulli, dist.RelaxedBernoulli)
_ONEHOT = (dist.OneHotCategorical, dist.RelaxedOneHotCategorical)


def _stabilize_relaxed(family: type, sample: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Nudge a relaxed discrete draw off the support boundary.

    At low temperature a Gumbel-Softmax / Concrete sample underflows to exact
    0 / 1, where ``log_prob`` evaluates ``log(0) = -inf``. Clamping (and, for the
    one-hot family, renormalising back onto the simplex) keeps ``log q`` and the
    model ``log p`` finite. Both score the *same* stabilised sample, so
    the importance ratio is unaffected if the proposal has the parameters of the
    model, and biased at low temperature otherwise. Continuous families are
    returned untouched (their support is unbounded).
    """
    if issubclass(family, _BERNOULLI):
        return sample.clamp(eps, 1.0 - eps)
    if issubclass(family, _ONEHOT):
        # NOTE: ``sample`` must be in the **member layout**
        # ``(*leading, n_members, *member_shape)``, where the last axis is the
        # simplex of *one* member, so that each member is renormalised on its own.
        s = sample.clamp_min(eps)
        return s / s.sum(dim=-1, keepdim=True)
    return sample


class BaseProposal(nn.Module, ABC):
    """Abstract proposal :math:`q_\\phi(z \\mid e)` for importance sampling.

    This is an abstract base class: it cannot be instantiated directly. Concrete
    proposals must subclass it and implement :meth:`propose` (or override
    :meth:`sample` for full control). See :class:`MutilatedNetworkProposal` for a
    parameter-free reference implementation (likelihood weighting).

    Parameters
    ----------
    pgm : BayesianNetwork
        The network whose joint the proposal approximates. It is stored as a
        *non-registered* reference (wrapped in a tuple) so that the proposal's
        own learnable parameters — and only those — are exposed through
        ``proposal.parameters()``; the PGM's parameters are owned by the
        inference engine, avoiding double registration in an optimizer.
    """

    name: str = "BaseProposal"

    def __init__(self, pgm: BayesianNetwork) -> None:
        super().__init__()
        # Hide the PGM from nn.Module's submodule registration (a tuple is not a
        # Module), so its parameters are not double-counted by the engine.
        self._pgm_ref: Tuple[BayesianNetwork] = (pgm,)

    @property
    def pgm(self) -> BayesianNetwork:
        return self._pgm_ref[0]

    # ------------------------------------------------------------------
    # Primary extension hook
    # ------------------------------------------------------------------
    @abstractmethod
    def propose(
        self,
        variable: Variable,
        parent_values: Dict[str, torch.Tensor],
        evidence: Dict[str, torch.Tensor],
        batch_size: int,
        temperature: torch.Tensor,
        layer_kwargs: Dict,
    ) -> Dict[str, torch.Tensor]:
        """Return the proposal-distribution parameters for one variable.

        Implementations return a ``{param_name: tensor}`` dict using the same
        schema as the family of the variable's model CPD (e.g. ``{'probs': ...}``
        for Bernoulli / OneHotCategorical, ``{'loc': ..., 'scale': ...}`` for
        Normal), with a leading batch dimension of ``batch_size``.

        Parameters
        ----------
        variable : Variable
            The (non-evidence) variable to propose.
        parent_values : dict[str, Tensor]
            The sampler's whole value cache, keyed by whole-variable name (both
            clamped evidence and previously sampled variables). Pass it straight
            to ``cpd(parent_values=...)``; the CPD resolves each parent (slicing
            member-handle parents out of their plate's value). Empty for the first
            (root) variable.
        evidence : dict[str, Tensor]
            The observed value of every fully observed variable, each shaped
            ``(batch_size, *var.shape)``. Available to *every* factor so a root
            proposal may condition on a leaf observation. Evidence on a single
            plate member is not included.
        batch_size : int
            Leading batch dimension the returned parameters must carry; needed
            e.g. to broadcast an unbatched root parameter to all rows.
        temperature : Tensor
            Current relaxation temperature (scalar buffer).
        layer_kwargs : dict
            Per-variable extra keyword arguments forwarded to any module.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Joint sampling (overridable template)
    # ------------------------------------------------------------------
    def sample(
        self,
        query_names: Set[str],
        evidence: Dict[str, torch.Tensor],
        batch_size: int,
        temperature: torch.Tensor,
        layer_kwargs: Dict[str, Dict] = {},
        member_evidence: Dict[str, Dict[str, torch.Tensor]] = {},
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Sample the joint :math:`q_\\phi(z \\mid e)` and accumulate ``log q``.

        Traverses ``self.pgm.sorted_variables`` in topological order. Evidence
        variables are clamped to their observed value (no density contribution);
        every other variable is proposed via :meth:`propose`, sampled with a
        reparameterised (differentiable) draw, and scored under the *same*
        relaxed distribution.

        Parameters
        ----------
        query_names : set[str]
            Names of the query variables. Provided for proposals that wish to
            special-case query nodes; the default template treats query and
            hidden variables identically (both are non-evidence, hence sampled).
        evidence : dict[str, Tensor]
            Evidence values, each shaped ``(batch_size, *var.shape)``.
        batch_size : int
            Number of independent rows to draw (the engine packs
            ``n_samples * B`` importance draws into this single leading axis).
        temperature : Tensor
            Relaxation temperature.
        layer_kwargs : dict[str, dict]
            Per-variable extra module kwargs.
        member_evidence : dict[str, dict[str, Tensor]]
            Individually-observed plate members grouped by owner; forced onto the
            drawn plate value (value forcing), scored identically by the model.

        Returns
        -------
        samples : dict[str, Tensor]
            One entry per variable (clamped evidence included), each shaped
            ``(batch_size, *var.shape)``.
        log_q : Tensor
            ``(batch_size,)`` joint log-density of the sampled (non-evidence)
            variables under the proposal.
        """
        pgm = self.pgm
        device = temperature.device
        log_q = torch.zeros(batch_size, device=device)
        samples: Dict[str, torch.Tensor] = {}

        for var in pgm.sorted_variables:
            name = var.name
            if name in evidence:
                # Clamped observation: carry the value forward, no q-density.
                samples[name] = var.as_event(evidence[name])
                continue

            cpd = pgm.factors[name]
            params = self.propose(
                var, samples, evidence, batch_size, temperature,
                layer_kwargs.get(name, {}),
            )
            # validate_args=False: at low temperature a relaxed draw lands on
            # the simplex / unit-interval boundary, which torch rejects in
            # log_prob even though it is expected here.
            d = build_relaxed_distribution(cpd, params, temperature, validate_args=False)
            # Force observed plate members onto the draw before stabilising and
            # scoring, so the proposal and the model score the same value.
            s = cpd.clamp_members(d.rsample(), member_evidence.get(name, {}))
            s = _stabilize_relaxed(cpd.distribution, s)
            log_q = log_q + d.log_prob(s)
            samples[name] = var.as_event(s)

        return samples, log_q
