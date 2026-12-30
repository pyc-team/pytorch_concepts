"""build_relaxed_pyro_distribution: family dispatch, and the clear error for a
family Pyro cannot sample unobserved."""
import pyro
import pyro.distributions as pyro_dist
import pytest
import torch
import torch.distributions as td
import torch.nn as nn

from torch_concepts.nn.modules.mid.inference.pyro.utils import (
    build_relaxed_pyro_distribution,
)
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.mid.variable import ConceptVariable

T = torch.tensor(1.0)


def _cpd(family, type, size):
    """A CPD of ``family`` over a fresh variable."""
    return ParametricCPD(ConceptVariable("v", type=type, size=size), family, nn.Identity())


def _base(d):
    """The family under Pyro's ``.to_event`` wrapper."""
    return d.base_dist if isinstance(d, td.Independent) else d


class TestFamilyDispatch:
    def test_soft_bernoulli_is_a_pyro_relaxed_bernoulli(self):
        cpd = _cpd(td.Bernoulli, "binary", size=3)
        d = build_relaxed_pyro_distribution(cpd, {"probs": torch.full((5, 3), 0.5)}, T)
        base = _base(d)
        assert isinstance(base, pyro_dist.RelaxedBernoulli)
        assert not isinstance(base, pyro_dist.RelaxedBernoulliStraightThrough)
        assert d.batch_shape == (5,)

    def test_straight_through_is_picked_before_its_soft_base(self):
        """The ST class subclasses the soft one, so dispatch order matters."""
        cpd = _cpd(pyro_dist.RelaxedBernoulliStraightThrough, "binary", size=3)
        d = build_relaxed_pyro_distribution(cpd, {"probs": torch.full((5, 3), 0.5)}, T)
        assert isinstance(_base(d), pyro_dist.RelaxedBernoulliStraightThrough)

    def test_result_is_samplable_unobserved(self):
        """The reason this builder exists: a plain torch distribution is not
        callable, so ``pyro.sample`` rejects it on an unobserved site."""
        cpd = _cpd(td.OneHotCategorical, "categorical", size=4)
        d = build_relaxed_pyro_distribution(cpd, {"probs": torch.full((5, 4), 0.25)}, T)
        assert pyro.sample("o", d).shape == (5, 1, 4)


class TestUnsamplableFamily:
    def test_plain_categorical_raises_the_registry_reason(self):
        """Used to return a plain torch distribution, which failed later inside
        ``pyro.sample`` as an opaque "object is not callable"."""
        cpd = _cpd(td.Categorical, "categorical", size=4)
        with pytest.raises(ValueError, match="Use OneHotCategorical instead"):
            build_relaxed_pyro_distribution(cpd, {"probs": torch.full((5, 4), 0.25)}, T)
