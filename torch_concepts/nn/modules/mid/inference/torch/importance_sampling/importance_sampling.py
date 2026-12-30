"""ImportanceSampling — approximate conditional inference via importance sampling.

Estimates ``P(Q=q | E=e)`` for a :class:`BayesianNetwork` using a modular,
user-defined proposal :math:`q_\\phi(z \\mid e)` (see :class:`BaseProposal`).
The non-evidence variables are drawn from the proposal, which can depend on the
evidence, and importance weights correct for its difference from the model. It is
suited to evidence on the leaves with query variables near the roots, where
:class:`RejectionSampling` may reject most samples.

Algorithm
---------
For a batch of ``B`` observations, draw ``N`` importance samples each.
Let ``z`` denote the non-evidence variables (query ``Q`` and hidden ``H``).

1. Sample ``z ~ q_phi(z | e)`` from the proposal (evidence ``e`` clamped),
   obtaining values for every variable and the joint log-density ``log q``.
2. Score the model joint with the evidence clamped::

       log p(z, e) = sum_{i in E} log p(e_i | PA_i)        # distribution of the CPD
                   + sum_{i in z} log p(x_i | PA_i)        # relaxed distribution

3. Importance log-weight ``log w = log p(z, e) - log q``.
4. Self-normalised weights ``w_tilde = softmax(log w)`` over the ``N`` axis.
5. Differentiable soft indicator ``match in [0, 1]`` that the relaxed query
   samples equal the target ``q`` (exact as temperature -> 0).
6. ``P(Q=q | E=e) ~= sum_n w_tilde_n * match_n``.

Inputs / Outputs
----------------
``query`` maps each query variable to its **target** tensor ``q`` (shape
``(*leading, *event)``, with at least one leading batch-like dimension);
``evidence`` maps each observed variable to ``e``. Query variables must be
binary or categorical. Evidence may be continuous. ``out.probabilities`` is a
``(*leading,)`` tensor of ``P(Q=q | E=e)``.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Set, Union

import torch

from ....graph.bayesian_network import BayesianNetwork
from ...utils import build_distribution
from .....outputs import InferenceOutput
from ..base import TorchBaseInference
from ..utils import build_relaxed_distribution
from .base_proposal import BaseProposal


def _soft_match(
    variable, sample: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Differentiable membership of a relaxed ``sample`` in the target value.

    ``sample`` and ``target`` are shaped ``(N, B, *event)``; the return is
    ``(N, B)`` in ``[0, 1]`` and converges to the hard indicator
    ``1[sample == target]`` as the relaxation temperature goes to zero.

    * Binary variable: ``prod_d  s_d if t_d == 1 else (1 - s_d)``.
    * Categorical variable: ``<s, t>`` over one member's class axis, then
      the product over members.
    """
    s = sample
    t = target.to(s.dtype)
    if variable.type == "binary":
        m = t * s + (1.0 - t) * (1.0 - s)
        return m.flatten(2).prod(dim=-1)
    if variable.type == "categorical":
        # Read into member layout first. The event of a k-member plate is flat
        # (k * width), so contracting it whole would *sum* the per-member inner
        # products where the joint match is their *product* — which on a plate
        # reports a "probability" of up to k. One member's classes contract;
        # the members multiply.
        m = (variable.to_member(s) * variable.to_member(t)).sum(dim=-1)
        while m.dim() > 2:       # product over members and any further axes
            m = m.prod(dim=-1)
        return m
    raise ValueError(
        f"ImportanceSampling: query variable {variable.name!r} is "
        f"{variable.type}, which has no soft match. Query variables must be "
        "binary or categorical."
    )


class ImportanceSampling(TorchBaseInference):
    """Importance-sampling estimator of ``P(Q=q | E=e)``.

    The samples are drawn from a proposal and weighted by the model. They are
    relaxed, so the estimate, returned in ``out.probabilities``, is differentiable.
    With :class:`MutilatedNetworkProposal` it approaches the exact value as the
    temperature goes to zero and ``n_samples`` grows. With a proposal that differs
    from the model, a very low temperature biases the estimate.

    Parameters
    ----------
    pgm : BayesianNetwork
        The probabilistic graphical model to query.
    proposal : BaseProposal
        The modular proposal :math:`q_\\phi(z \\mid e)`. Its learnable
        parameters are registered with this engine (and therefore trainable),
        while the PGM is shared by reference.
    n_samples : int
        Number of importance samples drawn per observation (default ``1000``).
    initial_temperature, annealing, annealing_rate, final_temperature
        Relaxation-temperature schedule for the differentiable discrete
        distributions; see
        :func:`~torch_concepts.nn.modules.mid.inference.utils.make_temperature_schedule`.
    warn_low_ess : float
        Warn when the effective sample size drops below this fraction of
        ``n_samples`` (default ``0.01``); a symptom of a poor proposal.
    """

    name = "ImportanceSampling"

    def __init__(
        self,
        pgm: BayesianNetwork,
        proposal: BaseProposal,
        n_samples: int = 1_000,
        initial_temperature: float = 1.0,
        annealing: Union[str, Callable[[int], float]] = "constant",
        annealing_rate: float = 0.0,
        final_temperature: float = 1e-6,
        warn_low_ess: float = 0.01,
    ) -> None:
        super().__init__(
            pgm,
            initial_temperature=initial_temperature,
            annealing=annealing,
            annealing_rate=annealing_rate,
            final_temperature=final_temperature,
        )
        self._require_directed()
        if not isinstance(proposal, BaseProposal):
            raise TypeError(
                f"{self.name}: `proposal` must be a BaseProposal subclass, "
                f"got {type(proposal).__name__}."
            )
        if int(n_samples) < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        self.proposal = proposal
        self.n_samples = int(n_samples)
        self.warn_low_ess = float(warn_low_ess)

    def __repr__(self) -> str:
        return self._format_repr(
            proposal=self.proposal,
            n_samples=self.n_samples,
            initial_temperature=self.initial_temperature,
            annealing=self.annealing,
            annealing_rate=self.annealing_rate,
            final_temperature=self.final_temperature,
            warn_low_ess=self.warn_low_ess,
        )

    # ------------------------------------------------------------------
    def _model_log_joint(
        self,
        samples: Dict[str, torch.Tensor],
        evidence_names: Set[str],
        temperature: torch.Tensor,
        batch_size: int,
        layer_kwargs: Dict[str, Dict],
    ) -> torch.Tensor:
        """``log p(z, e)`` over all variables, evidence clamped.

        Evidence variables are scored with the distribution of their CPD, which
        should be an exact family: with a relaxed one the score is a density and
        not the likelihood that the weight requires. Non-evidence variables are scored with the **relaxed**
        distribution, matching the proposal's family so the ``p / q`` ratio is
        consistent. Returns a ``(batch_size,)`` tensor.
        """
        pgm = self.pgm
        log_p = torch.zeros(batch_size, device=temperature.device)
        for var in pgm.sorted_variables:
            name = var.name
            cpd = pgm.factors[name]
            if cpd.is_root:
                params = cpd(parent_values={})
                params = {
                    k: v.unsqueeze(0).expand(batch_size, *v.shape)
                    for k, v in params.items()
                }
            else:
                # ``samples`` (whole-variable keyed, member columns already forced)
                # is passed straight through; the CPD resolves each parent.
                params = cpd(parent_values=samples, **layer_kwargs.get(name, {}))

            # Member layout: both builders below lay a plate out as one
            # distribution per member, so the value must carry the member
            # axis too — a flat (batch, size) row would not broadcast.
            value = var.to_member(samples[name])
            if name in evidence_names:
                d = build_distribution(cpd, params)
            else:
                # validate_args=False: relaxed samples may sit on the support
                # boundary at low temperature (see build_relaxed_distribution).
                d = build_relaxed_distribution(cpd, params, temperature, validate_args=False)
            log_p = log_p + d.log_prob(value)
        return log_p

    # ------------------------------------------------------------------
    def query(
        self,
        query: Dict[str, torch.Tensor],
        evidence: Dict[str, torch.Tensor] = None,
        layer_kwargs: Dict[str, Dict] = {},
    ) -> InferenceOutput:
        """Estimate ``P(Q=q | E=e)`` for a batch via importance sampling.

        Query and evidence accept plate-member names. The estimate conditions on
        the evidence on whole variables only. Evidence on a plate member is
        **value forcing**: it overwrites the value of the member in every sample.
        With :class:`MutilatedNetworkProposal` it has no effect on the weights, so
        it acts as an intervention. With another proposal it also changes the
        weights, and the estimate is neither an intervention nor a conditional. To
        condition on a member, use :class:`RejectionSampling`,
        :class:`BeliefPropagation` or :class:`PgmpyVariableElimination`.

        Tensors may carry any number of leading (batch-like) dimensions. The
        estimator packs samples and observations into a single axis, so those
        dimensions are collapsed for the run and restored on
        ``out.probabilities``, which comes back shaped ``(*leading,)``.
        """
        if evidence is None:
            evidence = {}
        self._validate(query, evidence)
        leading = self._query_leading_shape(query, evidence)
        query = self._collapse_leading(query, leading)
        evidence = self._collapse_leading(evidence, leading)
        B = math.prod(leading)

        N = self.n_samples
        M = N * B
        temperature = self.temperature
        query_names: Set[str] = set(query.keys())

        # Pack the N importance draws and the B observations into one leading
        # axis of size M = N * B (row m corresponds to sample n = m // B,
        # observation b = m % B), so every CPD / distribution call sees a single
        # batch dimension. Reshape to (N, B) only for the final reductions.
        def _expand(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(0).expand(N, *t.shape).reshape(M, *t.shape[1:])

        # Whole-variable evidence is conditioned (scored exactly); member evidence
        # is forced onto the plate value in both proposal and model (value forcing).
        evidence, member_evidence = self._split_evidence(evidence)
        evidence_M = {name: _expand(val) for name, val in evidence.items()}
        member_evidence_M = {
            owner: {m: _expand(v) for m, v in members.items()}
            for owner, members in member_evidence.items()
        }

        samples, log_q = self.proposal.sample(
            query_names, evidence_M, M, temperature, layer_kwargs, member_evidence_M
        )
        log_p = self._model_log_joint(
            samples, set(evidence), temperature, M, layer_kwargs
        )

        log_w = (log_p - log_q).reshape(N, B)
        w_tilde = torch.softmax(log_w, dim=0)  # self-normalised over samples

        match = torch.ones(N, B, device=temperature.device)
        for name, target in query.items():
            sample = self.pgm.extract(name, samples)  # (M, k): k = member or full size
            sample_nb = sample.reshape(N, B, *sample.shape[1:])
            target_nb = _expand(target).reshape(N, B, *sample.shape[1:])
            match = match * _soft_match(self.pgm.resolve(name), sample_nb, target_nb)

        prob = (w_tilde * match).sum(dim=0)  # (B,)

        self._warn_ess(w_tilde)

        return InferenceOutput(probabilities=self._restore_leading(prob, leading))

    # ------------------------------------------------------------------
    def _warn_ess(self, w_tilde: torch.Tensor) -> None:
        """Warn per row when the effective sample size is low."""
        ess = 1.0 / (w_tilde.pow(2).sum(dim=0).clamp(min=1e-12))  # (B,)
        threshold = self.warn_low_ess * self.n_samples
        low = (ess < threshold).nonzero(as_tuple=False).flatten().tolist()
        for b in low:
            warnings.warn(
                f"{self.name} [row {b}]: low effective sample size "
                f"(ESS = {float(ess[b]):.1f} of {self.n_samples}). The proposal "
                "poorly approximates the posterior; refine it or increase n_samples.",
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    def _validate(
        self,
        query: Dict[str, torch.Tensor],
        evidence: Dict[str, torch.Tensor],
    ) -> None:
        """Validate the query/evidence containers."""
        if not isinstance(query, dict) or not query:
            raise ValueError(
                f"{self.name}.query() requires a non-empty 'query' dict mapping "
                "query variable names to their target Tensor values with a leading "
                "batch dimension, e.g. {'Y': torch.tensor([[1.], [0.]])}."
            )
        for role, d in (("query", query), ("evidence", evidence)):
            for vname, val in d.items():
                if not isinstance(val, torch.Tensor):
                    raise ValueError(
                        f"{self.name}: {role}[{vname!r}] must be a Tensor, "
                        f"got {type(val).__name__}."
                    )

        overlap = query.keys() & evidence.keys()
        if overlap:
            raise ValueError(
                f"{self.name}: variables {sorted(overlap)} appear in both query "
                "and evidence; a variable is either queried or observed, not both."
            )

        all_tensors = {**query, **evidence}

        unknown = set(all_tensors.keys()) - self.pgm.queryable_names
        if unknown:
            raise ValueError(f"{self.name}: unknown variable names {sorted(unknown)}.")

        for vname, val in all_tensors.items():
            if val.dim() < 2:
                raise ValueError(
                    f"{self.name}: tensor for '{vname}' has shape {tuple(val.shape)} "
                    "but at least one leading batch dimension is required, e.g. "
                    "(*leading, *event). Use tensor.unsqueeze(0) for a single observation."
                )

        leadings = {
            name: tuple(self._leading_shape(name, v)) for name, v in all_tensors.items()
        }
        if len(set(leadings.values())) > 1:
            raise ValueError(
                f"{self.name}: mismatched leading (batch) dimensions {leadings}."
            )

        self._require_discrete(list(query.keys()))

    def _require_discrete(self, names: List[str]) -> None:
        for name in names:
            if self.pgm.resolve(name).type == "continuous":
                raise ValueError(
                    f"{self.name}: query variable {name!r} is continuous, not discrete. Only "
                    "binary or categorical query variables are supported (the "
                    "soft indicator needs a discrete target)."
                )
