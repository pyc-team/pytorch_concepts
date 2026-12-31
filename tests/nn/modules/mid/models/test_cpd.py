"""Comprehensive tests for ParametricCPD."""
import copy
import pytest
import torch
import torch.nn as nn
import torch.distributions as dist

from torch_concepts.nn.modules.mid.variable import ConceptVariable, EmbeddingVariable
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.low.priors import LearnablePrior, FixedPrior, TiedPrior
from torch_concepts.distributions import Delta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bernoulli_var(name="c", size=1):
    return ConceptVariable(name, type="binary", size=size)

def _delta_var(name="x", size=4):
    return ConceptVariable(name, type="continuous", size=size)

def _normal_var(name="n", size=2):
    return ConceptVariable(name, type="continuous", size=size)

def _cat_var(name="k", size=3):
    return ConceptVariable(name, type="categorical", size=size)

def _plate_var(name="concepts", members=None, size=1):
    members = members or ["c1", "c2", "c3"]
    return ConceptVariable(name, members=members, type="binary", size=size)


# ===========================================================================
# 1. Construction: single Variable path
# ===========================================================================

class TestParametricCPDConstruction:
    def test_module_shorthand_bernoulli(self):
        v = _bernoulli_var()
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization=nn.Sigmoid())
        assert isinstance(cpd, ParametricCPD)
        assert "probs" in cpd.parametrization

    def test_module_shorthand_delta(self):
        v = _delta_var()
        cpd = ParametricCPD(variable=v, distribution=Delta, parametrization=nn.Identity())
        assert "value" in cpd.parametrization

    def test_dict_parametrization(self):
        v = _normal_var()
        cpd = ParametricCPD(
            variable=v,
            distribution=dist.Normal,
            parametrization={"loc": nn.Linear(4, 2), "scale": nn.Softplus()},
        )
        assert set(cpd.parametrization.keys()) == {"loc", "scale"}

    def test_dict_logits_for_bernoulli(self):
        v = _bernoulli_var()
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(4, 1)})
        assert "logits" in cpd.parametrization

    def test_variable_stored(self):
        v = _bernoulli_var("x")
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": nn.Sigmoid()})
        assert cpd.variable is v

    def test_parents_stored(self):
        p = _delta_var()
        c = _bernoulli_var()
        cpd = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Linear(4, 1), parents=[p])
        assert cpd.parents == [p]

    def test_parents_default_empty(self):
        v = _bernoulli_var()
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"logits": LearnablePrior(1)})
        assert cpd.parents == []

    def test_is_root_true_when_no_parents(self):
        v = _bernoulli_var()
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"logits": LearnablePrior(1)})
        assert cpd.is_root is True

    def test_is_root_false_when_parents(self):
        p = _delta_var()
        c = _bernoulli_var()
        cpd = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Linear(4, 1), parents=[p])
        assert cpd.is_root is False

    def test_parametrization_is_nn_moduledict(self):
        v = _bernoulli_var()
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": nn.Sigmoid()})
        # parametrization stored as an nn.ModuleDict (from ParametricFactor)
        assert hasattr(cpd, "parametrization")

    def test_parametrization_none_raises(self):
        v = _bernoulli_var()
        with pytest.raises(ValueError, match="parametrization.*required"):
            ParametricCPD(variable=v, distribution=dist.Bernoulli)

    def test_invalid_param_keys_raise(self):
        v = _bernoulli_var()
        with pytest.raises(ValueError, match="invalid parametrization keys"):
            ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"invalid_key": nn.Linear(4, 1)})

    def test_empty_param_dict_raises(self):
        v = _bernoulli_var()
        with pytest.raises(ValueError, match="must not be empty"):
            ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={})

    def test_parametrization_value_must_be_module(self):
        v = _bernoulli_var()
        with pytest.raises(TypeError):
            ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": "not_a_module"})

    def test_parent_must_be_variable(self):
        v = _bernoulli_var()
        with pytest.raises(TypeError):
            ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization=nn.Linear(4, 1), parents=["not_a_var"])

    def test_multi_param_module_shorthand_raises_for_normal(self):
        v = _normal_var()
        with pytest.raises(ValueError, match="multiple parameters"):
            ParametricCPD(variable=v, distribution=dist.Normal, parametrization=nn.Linear(4, 2))

    def test_plate_variable_accepted(self):
        plate = _plate_var()
        cpd = ParametricCPD(
            variable=plate,
            distribution=dist.Bernoulli,
            parametrization={"probs": LearnablePrior(plate.size)},
        )
        assert cpd.variable is plate

    def test_distribution_and_dist_kwargs_stored(self):
        cpd = ParametricCPD(
            _bernoulli_var(),
            dist.RelaxedBernoulli,
            nn.Identity(),
            dist_kwargs={"temperature": 0.5},
        )
        assert cpd.distribution is dist.RelaxedBernoulli
        assert cpd.dist_kwargs == {"temperature": 0.5}

    def test_distribution_must_be_a_class(self):
        with pytest.raises(TypeError, match="must be a distribution class"):
            ParametricCPD(_bernoulli_var(), dist.Bernoulli(probs=0.5), nn.Identity())

    def test_unsupported_family_raises(self):
        with pytest.raises(ValueError, match="not a supported family"):
            ParametricCPD(_bernoulli_var(), object, nn.Identity())

    def test_plain_categorical_raises(self):
        with pytest.raises(ValueError, match="'Categorical' is not a supported family.*OneHotCategorical"):
            ParametricCPD(_cat_var(), dist.Categorical, nn.Identity())

    @pytest.mark.parametrize(
        "make_var, family",
        [(_bernoulli_var, Delta), (_cat_var, dist.Bernoulli), (_normal_var, dist.Bernoulli)],
    )
    def test_family_must_describe_the_variable_type(self, make_var, family):
        with pytest.raises(ValueError, match="cannot describe"):
            ParametricCPD(make_var(), family, nn.Identity())


# ===========================================================================
# 2. Construction: list-of-Variables path
# ===========================================================================

class TestParametricCPDListPath:
    def test_list_returns_list(self):
        vs = ConceptVariable(["c1", "c2", "c3"], type="binary", size=1)
        result = ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=nn.Linear(4, 1))
        assert isinstance(result, list)
        assert len(result) == 3

    def test_list_each_is_cpd(self):
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        result = ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=nn.Linear(4, 1))
        assert all(isinstance(c, ParametricCPD) for c in result)

    def test_list_modules_deep_copied(self):
        vs = ConceptVariable(["c1", "c2", "c3"], type="binary", size=1)
        module = nn.Linear(4, 1)
        result = ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=module)
        ids = {id(list(c.parametrization.values())[0]) for c in result}
        assert len(ids) == 3  # all distinct copies

    def test_list_per_variable_module_dicts(self):
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        mods = [{"probs": nn.Linear(4, 1)}, {"logits": nn.Linear(4, 1)}]
        result = ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=mods)
        assert "probs" in result[0].parametrization
        assert "logits" in result[1].parametrization

    def test_list_per_variable_families(self):
        a, k = _bernoulli_var("a"), _cat_var("k")
        result = ParametricCPD([a, k], [dist.Bernoulli, dist.OneHotCategorical], nn.Identity())
        assert [c.distribution for c in result] == [dist.Bernoulli, dist.OneHotCategorical]

    def test_list_dist_kwargs_deep_copied(self):
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        result = ParametricCPD(
            vs,
            dist.RelaxedBernoulli,
            nn.Identity(),
            dist_kwargs={"temperature": torch.tensor(0.5)},
        )
        result[0].dist_kwargs["temperature"] += 1
        assert result[1].dist_kwargs["temperature"] == 0.5

    def test_list_module_list_length_mismatch_raises(self):
        vs = ConceptVariable(["c1", "c2", "c3"], type="binary", size=1)
        with pytest.raises(ValueError, match="length"):
            ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=[nn.Linear(4, 1), nn.Linear(4, 1)])

    def test_list_dict_elements_required_when_list(self):
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        with pytest.raises(TypeError, match="every element must be a dict"):
            ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=[nn.Linear(4, 1), nn.Linear(4, 1)])


# ===========================================================================
# 3. forward() — root CPDs
# ===========================================================================

class TestParametricCPDForwardRoot:
    def test_root_bernoulli_logits(self):
        v = _bernoulli_var(size=3)
        prior = LearnablePrior(3)
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"logits": prior})
        out = cpd(parent_values={})
        assert "logits" in out
        # Member layout (n_members, *member_shape): a root has no leading dims.
        assert out["logits"].shape == (1, 3)

    def test_root_fixed_probs(self):
        v = _bernoulli_var(size=2)
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": FixedPrior(torch.tensor([0.3, 0.7]))})
        out = cpd(parent_values={})
        assert "probs" in out
        assert torch.allclose(out["probs"], torch.tensor([0.3, 0.7]))

    def test_root_delta(self):
        v = _delta_var(size=4)
        prior = LearnablePrior(4)
        cpd = ParametricCPD(variable=v, distribution=Delta, parametrization={"value": prior})
        out = cpd(parent_values={})
        assert "value" in out
        assert out["value"].shape == (1, 4)


# ===========================================================================
# 4. forward() — non-root CPDs
# ===========================================================================

class TestParametricCPDForwardNonRoot:
    def test_nonroot_bernoulli(self):
        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)
        cpd = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())}, parents=[x])
        B = 5
        out = cpd(parent_values={"x": torch.randn(B, 4)})
        assert "probs" in out
        assert out["probs"].shape == (B, 1, 1)

    def test_nonroot_normal(self):
        x = _delta_var(size=6)
        n = _normal_var(size=2)
        cpd = ParametricCPD(
            variable=n,
            distribution=dist.Normal,
            parametrization={"loc": nn.Linear(6, 2), "scale": nn.Sequential(nn.Linear(6, 2), nn.Softplus())},
            parents=[x],
        )
        B = 3
        out = cpd(parent_values={"x": torch.randn(B, 6)})
        assert set(out.keys()) == {"loc", "scale"}
        assert out["loc"].shape == (B, 1, 2)
        assert out["scale"].shape == (B, 1, 2)

    def test_nonroot_categorical(self):
        x = _delta_var(size=8)
        k = _cat_var(size=4)
        cpd = ParametricCPD(variable=k, distribution=dist.OneHotCategorical, parametrization={"probs": nn.Sequential(nn.Linear(8, 4), nn.Softmax(dim=-1))}, parents=[x])
        B = 2
        out = cpd(parent_values={"x": torch.randn(B, 8)})
        assert out["probs"].shape == (B, 1, 4)

    def test_nonroot_multi_parents_concatenated(self):
        p1 = ConceptVariable("p1", type="binary", size=2)
        p2 = ConceptVariable("p2", type="binary", size=3)
        c = _bernoulli_var(size=1)
        # parents concatenated: 2 + 3 = 5 input features
        cpd = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Linear(5, 1), parents=[p1, p2])
        B = 4
        out = cpd(parent_values={"p1": torch.randn(B, 2), "p2": torch.randn(B, 3)})
        assert out["probs"].shape == (B, 1, 1)


# ===========================================================================
# 5. root_params()
# ===========================================================================

class TestRootParams:
    def test_root_params_expands_batch(self):
        v = _bernoulli_var(size=3)
        prior = FixedPrior(torch.tensor([0.1, 0.5, 0.9]))
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": prior})
        params = cpd.root_params(7)
        assert "probs" in params
        assert params["probs"].shape == (7, 1, 3)

    def test_root_params_values_correct(self):
        v = _bernoulli_var(size=2)
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": FixedPrior(torch.tensor([0.3, 0.7]))})
        params = cpd.root_params(leading=4)
        expected = torch.tensor([0.3, 0.7]).expand(4, 2)
        assert torch.allclose(params["probs"], expected)

    def test_root_params_accepts_multiple_leading_dims(self):
        v = _bernoulli_var(size=2)
        prior = FixedPrior(torch.tensor([0.2, 0.8]))
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": prior})
        params = cpd.root_params(leading=(2, 3))
        assert params["probs"].shape == (2, 3, 1, 2)
        assert torch.allclose(params["probs"][0, 0, 0], torch.tensor([0.2, 0.8]))

    def test_root_params_expansion_is_a_view_not_a_copy(self):
        v = _bernoulli_var(size=3)
        prior = FixedPrior(torch.tensor([0.1, 0.5, 0.9]))
        cpd = ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization={"probs": prior})
        params = cpd.root_params(leading=7)
        # a broadcast expansion has stride 0 on the expanded dim and shares the
        # prior's storage — no per-leading-element copy is made.
        assert params["probs"].stride(0) == 0
        assert (
            params["probs"].untyped_storage().data_ptr()
            == prior.values.untyped_storage().data_ptr()
        )

    def test_root_params_broadcast_false_is_not_expanded(self):
        # A prior shared across the batch (e.g. a fixed embedding matrix) opts
        # out of expansion via `broadcast=False`: `root_params` must return it
        # unchanged rather than adding leading dimensions.
        source = torch.randn(4, 5)
        v = EmbeddingVariable("embs", shape=(4, 5))
        cpd = ParametricCPD(
            variable=v,
            distribution=Delta,
            parametrization={"value": TiedPrior(lambda: source, broadcast=False)},
        )
        params = cpd.root_params(leading=(2, 3))
        # Only the member axis is added — no leading dims — and it is a view.
        assert params["value"].shape == (1, 4, 5)
        assert params["value"].untyped_storage().data_ptr() == source.untyped_storage().data_ptr()

    def test_root_params_broadcast_is_per_parameter(self):
        # Two parameters of the same CPD may set `broadcast` differently: only
        # the opted-out one skips expansion.
        n = _normal_var(size=2)
        scale_source = torch.tensor([1.0, 2.0])
        cpd = ParametricCPD(
            variable=n,
            distribution=dist.Normal,
            parametrization={
                "loc": FixedPrior(torch.tensor([0.0, 1.0])),        # broadcasts (default)
                "scale": TiedPrior(lambda: scale_source, broadcast=False),  # opts out
            },
        )
        params = cpd.root_params(leading=5)
        assert params["loc"].shape == (5, 1, 2)
        assert params["scale"].shape == (1, 2)
        assert params["scale"].untyped_storage().data_ptr() == scale_source.untyped_storage().data_ptr()


# ===========================================================================
# 6. member_of() — member addressing on the variable
# ===========================================================================

class TestMemberOf:
    """Member addressing lives on ``Variable.member_of``; it reads a member from a
    flat row or a value in member layout alike."""

    @staticmethod
    def _plate(members=("c1", "c2", "c3"), member_size=1):
        return ConceptVariable(
            "concepts", members=list(members),
            type="binary", size=member_size,
        )

    def test_member_returns_slice(self):
        plate = self._plate(["c1", "c2", "c3"])
        B = 4
        probs = torch.arange(B * 3, dtype=torch.float).reshape(B, 3)
        r_c1 = plate.member_of(probs, "c1", "probs")
        assert r_c1.shape == (B, 1)
        assert torch.allclose(r_c1, probs[:, 0:1])

    def test_member_c3(self):
        plate = self._plate(["c1", "c2", "c3"])
        B = 3
        probs = torch.arange(B * 3, dtype=torch.float).reshape(B, 3)
        assert torch.allclose(plate.member_of(probs, "c3", "probs"), probs[:, 2:3])

    def test_multi_size_member(self):
        plate = self._plate(["a", "b"], member_size=3)
        B = 2
        probs = torch.randn(B, 6)
        ra = plate.member_of(probs, "a", "probs")
        rb = plate.member_of(probs, "b", "probs")
        assert ra.shape == (B, 3)
        assert rb.shape == (B, 3)
        assert torch.allclose(torch.cat([ra, rb], dim=-1), probs)

    def test_value_member(self):
        plate = ConceptVariable("g", members=["a", "b", "c"], type="binary")
        B = 4
        value = torch.arange(B * 3, dtype=torch.float).reshape(B, 3)
        va = plate.member_of(value, "a")
        assert va.shape == (B, 1)
        assert torch.allclose(va, value[:, 0:1])

    def test_unknown_member_raises(self):
        plate = self._plate()
        with pytest.raises(KeyError):
            plate.member_of(torch.rand(2, 3), "missing")


class TestFromEvent:
    """``from_event`` reads tensors from outside the engine (evidence, targets,
    parametrization outputs); ``to_member`` reads the engine's own caches. They
    differ only on a single-member value whose leading shape ends in 1."""

    def test_trailing_singleton_is_a_leading_dim(self):
        x = ConceptVariable("x", type="continuous", size=3)
        value = torch.randn(5, 1, 3)
        assert x.from_event(value).shape == (5, 1, 1, 3)
        assert x.leading_of(value) == (5, 1)
        # the same shape is an already-fitted cache to ``to_member``
        assert x.to_member(value).shape == (5, 1, 3)

    def test_one_member_plate(self):
        g = ConceptVariable("g", members=["g1"], type="binary", size=3)
        assert g.leading_of(torch.rand(5, 1, 3)) == (5, 1)

    def test_multidimensional_event(self):
        img = ConceptVariable("img", type="continuous", shape=(3, 4))
        assert img.from_event(torch.randn(5, 1, 3, 4)).shape == (5, 1, 1, 3, 4)
        assert img.from_event(torch.randn(5, 1, 12)).shape == (5, 1, 1, 3, 4)

    def test_a_plate_accepts_both_layouts(self):
        """With several members the member layout cannot be mistaken for a
        leading dim, so a plate is still read either way."""
        plate = ConceptVariable("c", members=["a", "b"], type="binary", size=3)
        member = torch.rand(4, 2, 3)
        assert torch.equal(plate.from_event(member), member)
        assert torch.equal(plate.from_event(member.reshape(4, 6)), member)
        assert plate.leading_of(torch.rand(4, 1, 6)) == (4, 1)


# ===========================================================================
# 8. clamp_members()
# ===========================================================================

class TestCPDClampMembers:
    """``clamp_members`` splices observed members into a value in member layout
    ``(B, n_members, member_size)``."""

    def _make_cpd(self, members=("c1", "c2", "c3")):
        plate = ConceptVariable("g", members=list(members), type="binary")
        x = _delta_var()
        cpd = ParametricCPD(variable=plate, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, len(members)), nn.Sigmoid())}, parents=[x])
        return cpd

    def test_empty_observed_returns_original(self):
        cpd = self._make_cpd()
        B = 3
        value = torch.rand(B, 3, 1)
        result = cpd.clamp_members(value, {})
        assert result is value  # no-op, same object

    def test_clamp_single_member(self):
        cpd = self._make_cpd(["a", "b", "c"])
        B = 4
        value = torch.rand(B, 3, 1)
        obs = torch.ones(B, 1)
        result = cpd.clamp_members(value, {"b": obs})
        # member 1 should be all-ones
        assert torch.allclose(result[:, 1], torch.ones(B, 1))
        # members 0 and 2 unchanged
        assert torch.allclose(result[:, 0], value[:, 0])
        assert torch.allclose(result[:, 2], value[:, 2])

    def test_clamp_does_not_mutate_original(self):
        cpd = self._make_cpd(["a", "b"])
        B = 3
        value = torch.zeros(B, 2, 1)
        cpd.clamp_members(value, {"a": torch.ones(B, 1)})
        assert torch.allclose(value, torch.zeros(B, 2, 1))  # original unchanged

    def test_clamp_multiple_members(self):
        cpd = self._make_cpd(["a", "b", "c"])
        B = 2
        value = torch.zeros(B, 3, 1)
        result = cpd.clamp_members(value, {
            "a": torch.ones(B, 1),
            "c": 2.0 * torch.ones(B, 1),
        })
        assert torch.allclose(result[:, 0], torch.ones(B, 1))
        assert torch.allclose(result[:, 1], torch.zeros(B, 1))
        assert torch.allclose(result[:, 2], 2.0 * torch.ones(B, 1))


# ===========================================================================
# 9. Integration: forward + member_of
# ===========================================================================

class TestCPDIntegration:
    def test_plate_forward_then_member_of(self):
        plate = ConceptVariable("concepts", members=["c1", "c2", "c3"], type="binary")
        x = _delta_var(size=8)
        cpd = ParametricCPD(
            variable=plate,
            distribution=dist.Bernoulli,
            parametrization={"probs": nn.Sequential(nn.Linear(8, 3), nn.Sigmoid())},
            parents=[x],
        )
        B = 5
        params = cpd(parent_values={"x": torch.randn(B, 8)})
        full = plate.to_event(params["probs"], "probs")
        c2 = plate.member_of(params["probs"], "c2", "probs")
        assert full.shape == (B, 3)
        assert c2.shape == (B, 1)
        assert torch.allclose(c2, full[:, 1:2])

    def test_root_params_then_member_of(self):
        plate = ConceptVariable("g", members=["a", "b"], type="binary")
        cpd = ParametricCPD(variable=plate, distribution=dist.Bernoulli, parametrization={"probs": FixedPrior(torch.tensor([0.3, 0.7]))})
        params = cpd.root_params(leading=4)
        a_probs = plate.member_of(params["probs"], "a", "probs")
        assert torch.allclose(a_probs, torch.full((4, 1), 0.3))


# ===========================================================================
# 10. ParametricCPD.__new__ edge cases (factor.py + cpd.py missing lines)
# ===========================================================================

class TestParametricCPDNewEdgeCases:
    """Cover __new__ paths not yet exercised."""

    def test_non_variable_non_list_raises(self):
        # cpd.py line 112: variable is not a Variable and not a list
        with pytest.raises(TypeError, match="must be a Variable or a list"):
            ParametricCPD(
                variable="not_a_variable",
                distribution=dist.Bernoulli,
                parametrization=nn.Linear(4, 1),
            )

    def test_list_with_dict_parametrization_deep_copies(self):
        # cpd.py line 131: list path with dict parametrization
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        param_dict = {"probs": nn.Linear(4, 1)}
        result = ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization=param_dict)
        assert isinstance(result, list)
        assert len(result) == 2
        # Modules should be deep-copied (distinct objects)
        mod0 = list(result[0].parametrization.values())[0]
        mod1 = list(result[1].parametrization.values())[0]
        assert id(mod0) != id(mod1)

    def test_list_with_invalid_parametrization_type_raises(self):
        # cpd.py line 135: list path with parametrization that is not Module/dict/list
        vs = ConceptVariable(["c1", "c2"], type="binary", size=1)
        with pytest.raises(TypeError, match="must be an nn.Module"):
            ParametricCPD(variable=vs, distribution=dist.Bernoulli, parametrization="invalid")

    def test_single_variable_with_invalid_parametrization_type_raises(self):
        # cpd.py line 192: single Variable path with non-None/non-Module/non-dict
        v = _bernoulli_var()
        with pytest.raises(TypeError, match="must be None, an nn.Module"):
            ParametricCPD(variable=v, distribution=dist.Bernoulli, parametrization=42)


# ===========================================================================
# 11. ParametricFactor aggregate dict and edge cases (factor.py missing lines)
# ===========================================================================

class TestParametricFactorAggregate:
    """Cover aggregate=dict and error paths in ParametricFactor.__init__."""

    def test_aggregate_dict_valid(self):
        # factor.py lines 125-132: aggregate as a valid dict mapping param -> callable
        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)
        custom_agg = lambda inputs: torch.cat(list(inputs.values()), dim=-1)
        cpd = ParametricCPD(
            variable=c,
            distribution=dist.Bernoulli,
            parametrization={"probs": nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())},
            parents=[x],
            aggregate={"probs": custom_agg},
        )
        B = 3
        out = cpd(parent_values={"x": torch.randn(B, 4)})
        assert "probs" in out
        assert out["probs"].shape == (B, 1, 1)

    def test_aggregate_dict_non_callable_raises(self):
        # factor.py line 126-131: aggregate dict contains non-callable value
        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)
        with pytest.raises(TypeError, match="non-callable"):
            ParametricCPD(
                variable=c,
                distribution=dist.Bernoulli,
                parametrization={"probs": nn.Linear(4, 1)},
                parents=[x],
                aggregate={"probs": "not_callable"},
            )

    def test_aggregate_invalid_type_raises(self):
        # factor.py lines 133-137: aggregate is not None/callable/dict
        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)
        with pytest.raises(TypeError, match="must be None, a callable, or a dict"):
            ParametricCPD(
                variable=c,
                distribution=dist.Bernoulli,
                parametrization={"probs": nn.Linear(4, 1)},
                parents=[x],
                aggregate=42,
            )

    def test_aggregate_callable_for_standard_module(self):
        # factor.py line 199: _resolve_aggregator returns user_aggregate for standard module
        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)
        # A standard (non-pyc) module with a callable aggregate
        custom_agg = lambda inputs: torch.cat(list(inputs.values()), dim=-1)
        cpd = ParametricCPD(
            variable=c,
            distribution=dist.Bernoulli,
            parametrization={"probs": nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())},
            parents=[x],
            aggregate=custom_agg,
        )
        B = 2
        out = cpd(parent_values={"x": torch.randn(B, 4)})
        assert "probs" in out

    def test_split_by_type_rejects_other_variable_classes(self):
        import torch.distributions as dist
        from torch_concepts.nn.modules.mid.variable import Variable

        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)

        # Neither a ConceptVariable nor an EmbeddingVariable.
        class OtherVariable(Variable):
            pass

        e = OtherVariable("e", type="continuous", size=4)
        cpd = ParametricCPD(
            variable=c,
            distribution=dist.Bernoulli,
            parametrization={"probs": nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())},
            parents=[x],
        )
        cpd.parents = [e]
        with pytest.raises(ValueError, match="invalid type OtherVariable"):
            cpd._split_by_type({e: torch.randn(2, 4)})


# ===========================================================================
# 12. _cat_parents() single-parent short-circuit (factor.py)
# ===========================================================================

class TestCatParentsSingleParent:
    """`_cat_parents` — every CPD's default aggregation for a "standard" (non-PyC)
    module — special-cases a single parent by returning it as-is instead of
    running it through `torch.cat`, which would allocate a copy for nothing.
    With two or more parents it still concatenates as before."""

    def test_single_parent_passed_through_unchanged(self):
        x = _delta_var(size=4)
        c = _delta_var(name="y", size=4)
        cpd = ParametricCPD(variable=c, distribution=Delta, parametrization=nn.Identity(), parents=[x])
        value = torch.randn(5, 4)
        out = cpd(parent_values={"x": value})
        # No torch.cat copy for a single parent: the output is a view of the
        # input, carrying only the member axis.
        assert out["value"].shape == (5, 1, 4)
        assert out["value"].untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
        assert torch.equal(c.to_event(out["value"]), value)

    def test_multi_parent_still_concatenated(self):
        p1 = ConceptVariable("p1", type="binary", size=2)
        p2 = ConceptVariable("p2", type="binary", size=3)
        c = _delta_var(name="y", size=5)
        cpd = ParametricCPD(variable=c, distribution=Delta, parametrization=nn.Identity(), parents=[p1, p2])
        v1, v2 = torch.randn(4, 2), torch.randn(4, 3)
        out = cpd(parent_values={"p1": v1, "p2": v2})
        assert out["value"] is not v1 and out["value"] is not v2
        assert torch.equal(c.to_event(out["value"]), torch.cat([v1, v2], dim=-1))

    def test_broadcast_false_root_view_survives_into_child(self):
        """End-to-end: a `broadcast=False` root prior's un-expanded value reaches
        a child CPD's forward as the exact same tensor object — the combination
        of `root_params` (TestRootParams) and this single-parent short-circuit
        keeps a shared prior (e.g. a concept-embedding matrix) from ever being
        copied on the way to its child."""
        source = torch.randn(7, 32)
        embs = EmbeddingVariable("embs", shape=(7, 32))
        root_cpd = ParametricCPD(
            variable=embs,
            distribution=Delta,
            parametrization={"value": TiedPrior(lambda: source, broadcast=False)},
        )
        root_out = root_cpd.root_params(leading=(2, 3))
        same_storage = lambda t: t.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
        assert same_storage(root_out["value"])  # opted out of expansion, no copy

        mixed = EmbeddingVariable("mixed", shape=(7, 32))
        child_cpd = ParametricCPD(variable=mixed, distribution=Delta, parametrization=nn.Identity(), parents=[embs])
        child_out = child_cpd(parent_values={"embs": root_out["value"]})
        # Still the same memory: layout changes along the way are views only.
        assert same_storage(child_out["value"])
        assert torch.equal(child_out["value"].reshape(7, 32), source)


# ===========================================================================
# 13. LazyConstructor already-built path (factor.py line 162)
# ===========================================================================

class TestLazyConstructorAlreadyBuilt:
    def test_already_built_lazy_is_unwrapped(self):
        # factor.py line 162: LazyConstructor with module already set is unwrapped
        from torch_concepts.nn.modules.low.lazy import LazyConstructor
        from torch_concepts.nn.modules.low.predictors.linear import LinearConceptToConcept

        x = _delta_var(size=4)
        c = _bernoulli_var(size=1)

        lazy = LazyConstructor(LinearConceptToConcept)
        # Pre-build the lazy constructor so module is not None
        lazy.build(out_concepts=1, in_concepts=4)
        assert lazy.module is not None  # pre-condition

        # Now pass the already-built lazy to CPD — it should unwrap to the inner module
        cpd = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization={"probs": lazy}, parents=[x])
        # The parametrization should contain the concrete module, not the LazyConstructor
        mod = cpd.parametrization["probs"]
        assert not isinstance(mod, LazyConstructor)

    def test_lazy_head_inside_sequential_is_sized(self):
        # A continuous variable's scale head is Sequential(LazyConstructor, softplus):
        # the CPD must size the *inner* lazy layer from the parents and this
        # parameter's width, keeping the activation.
        from torch_concepts.nn.modules.low.lazy import LazyConstructor
        from torch_concepts.nn.modules.low.predictors.linear import LinearConceptToConcept

        x = _delta_var(size=4)               # parent -> in_concepts = 4
        n = _normal_var(size=2)              # child  -> loc/scale width = 2
        cpd = ParametricCPD(
            variable=n,
            distribution=dist.Normal,
            parametrization={
                "loc": LazyConstructor(LinearConceptToConcept),
                "scale": nn.Sequential(LazyConstructor(LinearConceptToConcept), nn.Softplus()),
            },
            parents=[x],
        )
        scale = cpd.parametrization["scale"]
        assert not isinstance(scale[0], LazyConstructor)   # inner head built
        assert isinstance(scale[1], nn.Softplus)           # activation preserved
        out = scale(torch.randn(5, 4))
        assert out.shape == (5, 2) and bool((out > 0).all())
