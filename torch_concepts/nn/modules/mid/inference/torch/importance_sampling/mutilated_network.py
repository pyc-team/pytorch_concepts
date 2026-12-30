r"""MutilatedNetworkProposal — likelihood weighting as an importance proposal.

The *mutilated network* is obtained from a Bayesian network by removing the
incoming arcs of every evidence variable :math:`E_k` and fixing it to its observed
value :math:`e_k`. Every other node keeps its original CPD. Sampling the
non-evidence variables :math:`z` from their **own model CPDs** (evidence clamped)
and correcting with importance weights against the true joint is *likelihood
weighting*.

Why this proposal needs no parameters
-------------------------------------
:class:`ImportanceSampling` forms the log-weight as
:math:`\log w = \log p(z, e) - \log q(z \mid e)`. The mutilated-network proposal
samples each non-evidence node :math:`X_j` from the model itself, so

.. math::

    \log q(z \mid e) = \sum_{j \notin E} \log P(x_j \mid \mathrm{PA}_j),

while the model target is :math:`\log p = \sum_{i} \log P(x_i \mid \mathrm{PA}_i)`.
The non-evidence terms cancel and only the evidence likelihood survives:

.. math::

    w = \frac{\prod_i P(x_i \mid \mathrm{PA}_i)}
             {\prod_{j \notin E} P(x_j \mid \mathrm{PA}_j)}
      = \prod_{k} P(e_k \mid \mathrm{PA}(E_k)),

i.e. each sample is weighted by the product of the CPDs of the evidence
variables, evaluated at the evidence.

The proposal therefore has no learnable parameters of its own, and is a baseline
for custom, evidence-aware proposals. It works well when the evidence is near the
roots, and degrades (low effective sample size) when the evidence is on the
leaves.
"""
from __future__ import annotations

from typing import Dict

import torch

from ....variable import Variable
from .base_proposal import BaseProposal


class MutilatedNetworkProposal(BaseProposal):
    """Likelihood-weighting proposal: sample non-evidence nodes from the model.

    Parameters
    ----------
    pgm : BayesianNetwork
        The network whose CPDs are reused as the proposal.
    """

    name = "MutilatedNetworkProposal"

    def propose(
        self,
        variable: Variable,
        parent_values: Dict[str, torch.Tensor],
        evidence: Dict[str, torch.Tensor],
        batch_size: int,
        temperature: torch.Tensor,
        layer_kwargs: Dict,
    ) -> Dict[str, torch.Tensor]:
        """Return the variable's **model** CPD parameters (no evidence conditioning).

        Roots return an unbatched parameter from the model CPD, broadcast here to
        the requested ``batch_size``; non-roots are evaluated on the already
        sampled / clamped parent values, exactly as the generative model would.
        """
        cpd = self.pgm.factors[variable.name]
        if cpd.is_root:
            params = cpd(parent_values={})
            return {
                key: value.unsqueeze(0).expand(batch_size, *value.shape)
                for key, value in params.items()
            }
        return cpd(parent_values=parent_values, **layer_kwargs)
