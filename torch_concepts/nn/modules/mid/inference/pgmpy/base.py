"""PgmpyBaseInference — base class for pgmpy-backed inference engines."""

from __future__ import annotations

from ..base import BaseInference


def _import_pgmpy():
    """Lazily import the pgmpy pieces the engines build their models out of.

    The import is deferred because it is slow, and :mod:`torch_concepts.nn`
    imports all the engines eagerly.

    The undirected model class was renamed in pgmpy 1.0: ``DiscreteMarkovNetwork``
    there, ``MarkovNetwork`` before. 1.x still exports a ``MarkovNetwork`` shim,
    but it raises on construction, so the new name must be tried first.
    """
    try:
        from pgmpy.factors.discrete import DiscreteFactor
        from pgmpy.inference import VariableElimination
    except ImportError as exc:  # pragma: no cover - pgmpy not installed
        raise ImportError(
            "pgmpy-based inference requires the `pgmpy` package. "
            "Install it with: pip install pgmpy"
        ) from exc
    try:
        from pgmpy.models import DiscreteMarkovNetwork as MarkovNetwork  # pgmpy >= 1.0
    except ImportError:  # pragma: no cover - depends on the installed pgmpy
        from pgmpy.models import MarkovNetwork  # pgmpy < 1.0
    return MarkovNetwork, DiscreteFactor, VariableElimination


class PgmpyBaseInference(BaseInference):
    """Marker base for pgmpy-backed inference engines.

    A pgmpy engine answers a query by **exporting** the model rather than by
    running the algorithm itself: it enumerates each factor into a static table
    for the observation at hand (see
    :func:`~torch_concepts.nn.modules.mid.inference.utils.factor_table`) and
    hands those tables to pgmpy, which is a NumPy library.

    Two consequences follow from that boundary and hold for every engine here:

    - **No gradients.** The tables cross into NumPy, so nothing downstream of
      the export is differentiable. These engines are for evaluating a model
      that has already been trained; train with a pure-PyTorch engine
      (:class:`~torch_concepts.nn.BeliefPropagation` for a factor graph) and
      evaluate with these.
    - **One pgmpy model per observation.** A factor here is parametrized by an
      ``nn.Module``, so its table depends on the input and every element of the
      batch gets its own. The batch is therefore a Python loop, not a tensor
      axis.

    Parameter sharing with the wrapped PGM is inherited from
    :class:`BaseInference`.
    """

    name = "PgmpyBaseInference"
