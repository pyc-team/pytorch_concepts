"""MarkovNetwork: an undirected probabilistic graphical model (Markov random field)."""

from __future__ import annotations

from typing import List

from ..factors.potential import ParametricPotential
from .probabilistic_model import ProbabilisticModel
from ..variable import Variable


class MarkovNetwork(ProbabilisticModel):
    """Undirected graphical model (Markov random field) over energy-based potentials.

    The variables are coupled by undirected :class:`ParametricPotential` factors,
    and the joint is ``p(x) ∝ exp(-Σ_f E_f(scope_f))``. There is no topological
    order, and a variable may appear in any number of potentials.

    The engines that query it are :class:`BeliefPropagation` and
    :class:`PgmpyVariableElimination`. They do not accept a plate in the scope of a
    potential. Use :class:`BayesianNetwork` for directed models and a subclass of
    :class:`ProbabilisticModel` for mixed (partially-directed / chain) graphs.

    Parameters
    ----------
    variables : list of Variable
        All random variables in the model. Names must be unique.
    factors : list of ParametricPotential
        The undirected potentials. Every variable in a potential's ``scope`` must
        be one of ``variables`` (the same object). An input that conditions the
        model (e.g. an embedding) is also part of the scope, and is given as
        evidence in every query.
    """

    def __init__(
        self,
        variables: List[Variable],
        factors: List[ParametricPotential],
    ):
        factors = list(factors)
        for f in factors:
            if not isinstance(f, ParametricPotential):
                raise TypeError(
                    "MarkovNetwork factors must be ParametricPotential instances "
                    f"(got {type(f).__name__}). Use a BayesianNetwork for directed "
                    "models."
                )
        super().__init__(variables, factors)
