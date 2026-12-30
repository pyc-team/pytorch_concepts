"""DeterministicInference — forward inference that propagates distribution parameters."""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional

import torch

from ...distributions import spec_for
from ...factors.cpd import ParametricCPD
from ...graph.bayesian_network import BayesianNetwork
from .forward import ForwardInference
from .utils import propagated_value


class DeterministicInference(ForwardInference):
    """Forward inference engine that propagates distribution parameters.

    Each variable passes its primary parameter on to its children: a discrete
    variable its probabilities, a continuous one its location (e.g. a Normal's
    ``loc``).  No sampling is performed.  To propagate the most likely value of
    each variable instead, use :class:`MAPForwardInference`.

    Evidence on a variable changes only its descendants, never its parents; to
    condition on it, use e.g. :class:`BeliefPropagation`.

    Parameters
    ----------
    pgm : BayesianNetwork
        The probabilistic graphical model to query.
    p_int : float
        Teacher-forcing probability used when a query variable has a known
        ground-truth value.  Defaults to ``0.0`` (never teacher-force).
    parallelize_levels : bool
        Dispatch the variables of a topological level with ``torch.jit.fork``,
        which currently gives no speed-up (see
        :meth:`ForwardInference.predict_level`).  Defaults to ``False``.
    activations : dict, optional
        ``{variable name: callable}`` overriding the default activation that
        maps a ``logits``-parametrized variable to its primary parameter before
        propagation. Logits variables left out get the default, with a warning.
    """

    name = "DeterministicInference"
    is_stochastic = False

    #: Map a variable parametrized by ``logits`` through its default activation
    #: (see :attr:`~torch_concepts.nn.modules.mid.distributions.DistributionSpec.param_activations`)
    #: before feeding it to child CPDs, so it propagates *probabilities*
    #: downstream; ``out.params`` still reports the raw values.
    activate_before_propagation = True

    def __init__(
            self,
            pgm: BayesianNetwork,
            p_int: float = 0.,
            parallelize_levels: bool = False,
            activations: Optional[Dict[str, Callable[[torch.Tensor], torch.Tensor]]] = None,
            **temperature_kwargs,
    ):
        # Accepted and ignored: this engine never samples, but a config that
        # sets a schedule must not break when it swaps the engine out.
        super().__init__(
            pgm,
            p_int=p_int,
            parallelize_levels=parallelize_levels,
            **temperature_kwargs,
        )
        self.activations = dict(activations or {})
        if self.activate_before_propagation:
            defaults = {}
            for name, cpd in pgm.factors.items():
                if "logits" not in cpd.parametrization or name in self.activations:
                    continue
                v, spec = cpd.variable, spec_for(cpd.distribution)
                factory = spec.param_activations.get(spec.primary_param)
                if factory is not None:
                    defaults[cpd.distribution.__name__] = factory(v.member_size, v.member_size)
            if defaults:
                warnings.warn(
                    f"{self.name}: logits are activated internally before propagation "
                    f"({', '.join(f'{d} -> {a}' for d, a in defaults.items())}). "
                    "Pass `activations={variable_name: fn}` to override.",
                    stacklevel=2,
                )

    def _resolve(
        self,
        cpd: ParametricCPD,
        params: Dict[str, torch.Tensor],
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        """The family's canonical parameter — no sampling (``temperature`` unused)."""
        fn = self.activations.get(cpd.variable.name)
        if fn is not None and self.activate_before_propagation and "logits" in params:
            cpd.variable._require_member_layout(params["logits"], "logits")
            return fn(params["logits"])
        return propagated_value(
            cpd,
            params,
            activate=self.activate_before_propagation,
        )
