"""Tests for DefaultActivation (torch_concepts.nn.modules.mid.activations).

A ``ParametricCPD`` applies no activation, so a head must already emit a value in
its parameter's domain. ``DefaultActivation`` reads the standard mapping off the
registry instead of making the caller remember it. It is built from the variable
it parametrizes, which supplies the type, the event width and — for a plate — the
per-member width.
"""
import pytest
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal, OneHotCategorical

from torch_concepts.distributions import Delta
from torch_concepts.nn import (
    BayesianNetwork,
    ConceptVariable,
    DefaultActivation,
    EmbeddingVariable,
    LearnablePrior,
    ParametricCPD,
    Sequential,
    TrilActivation,
)
from torch_concepts.nn.modules.mid.distributions import SPECS
from torch_concepts.nn.modules.mid.inference.utils import build_distribution


def _var(type, size=3, members=None):
    return ConceptVariable("v", members=members, type=type, size=size)


class TestResolution:
    """Which module each (type, parameter) pair resolves to."""

    @pytest.mark.parametrize(
        "param, type, expected",
        [
            ("probs", "binary", nn.Sigmoid),
            ("logits", "binary", nn.Identity),
            ("probs", "categorical", nn.Softmax),
            ("logits", "categorical", nn.Identity),
            ("loc", "continuous", nn.Identity),
            ("scale", "continuous", nn.Softplus),
            ("value", "continuous", nn.Identity),
        ],
    )
    def test_resolves_the_standard_activation(self, param, type, expected):
        assert isinstance(DefaultActivation(_var(type), param).activation, expected)

    def test_scale_tril_resolves_to_the_cholesky_assembly(self):
        act = DefaultActivation(_var("continuous"), "scale_tril")
        assert isinstance(act.activation, TrilActivation)
        tril = act(torch.randn(8, 6))
        assert tril.shape == (8, 3, 3)
        assert bool((tril.diagonal(dim1=-2, dim2=-1) > 0).all())

    @pytest.mark.parametrize("type", ["binary", "categorical", "continuous"])
    def test_families_of_a_type_agree_on_each_parameter(self, type):
        # The activation and layout are looked up by (type, parameter), so every
        # family of a type must size and activate a shared parameter the same way.
        specs = [spec for spec in SPECS.values() if type in spec.types]
        for param in {p for spec in specs for p in spec.param_sizes}:
            views = {
                (
                    spec.param_sizes[param](3),
                    spec.param_event_ndims.get(param, 0),
                    spec.param_activations[param](3, 3).__class__
                    if param in spec.param_activations else None,
                )
                for spec in specs if param in spec.param_sizes
            }
            assert len(views) == 1, (param, views)

    def test_an_unconstrained_parameter_is_a_no_op(self):
        raw = torch.randn(8, 3)
        assert torch.equal(DefaultActivation(_var("binary"), "logits")(raw), raw)


class TestDomains:
    """The output really does land in the parameter's domain."""

    def test_bernoulli_probs_are_in_the_unit_interval(self):
        probs = DefaultActivation(_var("binary", size=5), "probs")(torch.randn(8, 5) * 10)
        assert bool(((probs >= 0) & (probs <= 1)).all())

    def test_normal_scale_is_positive(self):
        scale = DefaultActivation(_var("continuous", size=5), "scale")(torch.randn(8, 5) * 10)
        assert bool((scale > 0).all())

    def test_a_lone_categorical_normalises_over_the_whole_row(self):
        act = DefaultActivation(_var("categorical", size=4), "probs")
        probs = act(torch.randn(8, 4))
        assert probs.shape == (8, 4)
        assert torch.allclose(probs.sum(-1), torch.ones(8))

    def test_a_categorical_plate_normalises_per_member(self):
        # 2 members x 3 states: each member's block sums to 1, not the whole row.
        act = DefaultActivation(_var("categorical", size=3, members=["a", "b"]), "probs")
        probs = act(torch.randn(8, 6))
        assert probs.shape == (8, 6)  # stays flat
        assert torch.allclose(probs.reshape(8, 2, 3).sum(-1), torch.ones(8, 2))
        # The naive whole-row softmax would have made this sum to 1, not 2.
        assert torch.allclose(probs.sum(-1), torch.full((8,), 2.0))

    def test_leading_dimensions_are_preserved(self):
        act = DefaultActivation(_var("categorical", size=3, members=["a", "b"]), "probs")
        probs = act(torch.randn(4, 5, 6))
        assert probs.shape == (4, 5, 6)
        assert torch.allclose(probs.reshape(4, 5, 2, 3).sum(-1), torch.ones(4, 5, 2))


class TestPlates:
    """A plate's per-member width comes off the variable, so it cannot be forgotten."""

    def test_plate_of_bernoullis(self):
        v = ConceptVariable("c", members=["c1", "c2", "c3"], type="binary")
        assert isinstance(DefaultActivation(v, "probs").activation, nn.Sigmoid)

    def test_plate_of_categoricals_normalises_per_member(self):
        v = ConceptVariable("c", members=["c1", "c2"], type="categorical", size=3)
        probs = DefaultActivation(v, "probs")(torch.randn(8, v.size))
        assert torch.allclose(probs.reshape(8, 2, 3).sum(-1), torch.ones(8, 2))

    def test_a_lone_categorical_is_one_member_wide(self):
        v = ConceptVariable("c", type="categorical", size=5)
        probs = DefaultActivation(v, "probs")(torch.randn(8, 5))
        assert torch.allclose(probs.sum(-1), torch.ones(8))

    def test_supplies_the_size_scale_tril_needs(self):
        v = ConceptVariable("c", type="continuous", size=3)
        assert DefaultActivation(v, "scale_tril")(torch.randn(8, 6)).shape == (8, 3, 3)


class TestErrors:
    def test_a_parameter_the_family_does_not_have_is_rejected(self):
        with pytest.raises(ValueError, match=r"continuous variable has no parameter 'probs'"):
            DefaultActivation(_var("continuous"), "probs")

    def test_the_error_lists_the_valid_parameter_names(self):
        with pytest.raises(ValueError, match=r"\['logits', 'probs'\]"):
            DefaultActivation(_var("binary"), "loc")


class TestModuleHygiene:
    def test_the_activation_is_a_child_module(self):
        act = DefaultActivation(_var("continuous"), "scale_tril")
        assert "activation" in dict(act.named_children())

    def test_buffers_travel_with_the_module(self):
        act = DefaultActivation(_var("continuous"), "scale_tril")
        # TrilActivation's index buffers are non-persistent, so they stay out of
        # state_dict but must still follow a dtype/device cast.
        act = act.to(torch.float64)
        assert act(torch.randn(8, 6, dtype=torch.float64)).dtype == torch.float64

    def test_repr_names_the_parameter_and_the_type(self):
        text = repr(DefaultActivation(_var("binary"), "probs"))
        assert "param='probs'" in text and "type='binary'" in text


class TestInsideACPD:
    """The whole point: composing a raw head into a valid parametrization."""

    def test_a_plain_sequential_head_parametrizes_its_variable(self):
        x = EmbeddingVariable("x", size=4)
        c = ConceptVariable("c", members=["c1", "c2"], type="categorical", size=3)
        cpd = ParametricCPD(
            c,
            OneHotCategorical,
            parents=[x],
            parametrization={
                "probs": nn.Sequential(nn.Linear(4, c.size), DefaultActivation(c, "probs"))
            },
        )
        params = cpd(parent_values={"x": torch.randn(8, 4)})
        # build_distribution would reject probs that do not normalise per member.
        build_distribution(cpd, params)
        assert torch.allclose(params["probs"].reshape(8, 2, 3).sum(-1), torch.ones(8, 2))

    def test_a_pyc_sequential_head_works_the_same(self):
        x = EmbeddingVariable("x", size=4)
        c = ConceptVariable("c", type="binary", size=3)
        cpd = ParametricCPD(
            c,
            Bernoulli,
            parents=[x],
            parametrization=Sequential(nn.Linear(4, 3), DefaultActivation(c, "probs")),
        )
        probs = cpd(parent_values={"x": torch.randn(8, 4)})["probs"]
        assert bool(((probs >= 0) & (probs <= 1)).all())

    def test_a_normal_cpd_gets_a_positive_scale(self):
        x = EmbeddingVariable("x", size=4)
        z = ConceptVariable("z", type="continuous", size=2)
        cpd = ParametricCPD(
            z,
            Normal,
            parents=[x],
            parametrization={
                "loc": nn.Linear(4, 2),
                "scale": nn.Sequential(nn.Linear(4, 2), DefaultActivation(z, "scale")),
            },
        )
        params = cpd(parent_values={"x": torch.randn(8, 4)})
        assert bool((params["scale"] > 0).all())
        build_distribution(cpd, params)

    def test_gradients_flow_through_the_activation(self):
        c = ConceptVariable("c", type="binary", size=3)
        head = nn.Sequential(nn.Linear(4, 3), DefaultActivation(c, "probs"))
        head(torch.randn(8, 4)).sum().backward()
        assert head[0].weight.grad is not None

    def test_it_survives_the_deepcopy_of_a_broadcast_parametrization(self):
        # ParametricCPD.__new__ deep-copies one parametrization per variable.
        x = EmbeddingVariable("x", size=4)
        cs = ConceptVariable(["c1", "c2"], type="binary")
        cpds = ParametricCPD(
            cs,
            Bernoulli,
            parents=[x],
            parametrization=nn.Sequential(nn.Linear(4, 1), DefaultActivation(cs[0], "probs")),
        )
        assert len(cpds) == 2
        model = BayesianNetwork(variables=[x, *cs], factors=[
            ParametricCPD(x, Delta, parametrization=LearnablePrior(4)), *cpds
        ])
        # The copies must not share weights.
        assert cpds[0].parametrization["probs"][0].weight is not cpds[1].parametrization["probs"][0].weight
        for cpd in cpds:
            probs = cpd(parent_values={"x": torch.randn(8, 4)})["probs"]
            assert bool(((probs >= 0) & (probs <= 1)).all())
        assert model is not None
