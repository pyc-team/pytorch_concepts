"""Tests for plate variables.

Plate variables are created via `ConceptVariable('name', members=['m1', 'm2', ...], ...)`.
These tests cover the full plate lifecycle: construction, forward pass,
member slicing, and plate-aware inference.
"""
import pytest
import torch
import torch.nn as nn
import torch.distributions as dist

from torch_concepts.nn.modules.mid.variable import ConceptVariable
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.mid.graph.bayesian_network import BayesianNetwork
from torch_concepts.nn.modules.mid.inference.torch.deterministic import DeterministicInference
from torch_concepts.nn.modules.mid.inference.torch.ancestral import AncestralSamplingInference
from torch_concepts.nn.modules.low.priors import LearnablePrior, FixedPrior
from torch_concepts.distributions import Delta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plate2(name="g"):
    return ConceptVariable(name, members=["m1", "m2"], type="binary")


def _plate3(name="g"):
    return ConceptVariable(name, members=["c1", "c2", "c3"], type="binary")


def _root_model_with_plate(plate):
    cpd = ParametricCPD(variable=plate, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(plate.size)})
    return BayesianNetwork(variables=[plate], factors=[cpd])


# ===========================================================================
# 1. Plate variable construction
# ===========================================================================

class TestPlateVariableConstruction:
    def test_is_plate_flag(self):
        g = _plate2()
        assert g.is_plate is True

    def test_members_list(self):
        g = _plate2()
        assert g.members == ["m1", "m2"]

    def test_name(self):
        g = _plate2("concepts")
        assert g.name == "concepts"

    def test_member_size_default_one(self):
        g = _plate2()
        assert g.member_size == 1

    def test_total_size_equals_n_times_member_size(self):
        g = _plate3()
        assert g.size == 3 * g.member_size

    def test_plate_size_three_members_size_three_total(self):
        g = _plate3()
        assert g.size == 3

    def test_not_plate_for_normal_variable(self):
        v = ConceptVariable("v", type="binary", size=1)
        assert v.is_plate is False

    def test_type_binary(self):
        g = _plate2()
        assert g.type == "binary"

    def test_mvn_plate_not_allowed(self):
        g = ConceptVariable("g", members=["a", "b"], type="continuous")
        with pytest.raises(ValueError, match="non-per-element parameter"):
            ParametricCPD(g, dist.MultivariateNormal, nn.Identity())


# ===========================================================================
# 2. Plate member addressing
# ===========================================================================

class TestPlateAddressing:
    def test_flat_columns_returns_indices(self):
        g = _plate2()
        assert g.flat_columns("m1") == [0]

    def test_flat_columns_m2_starts_at_1(self):
        g = _plate2()
        assert g.flat_columns("m2") == [1]

    def test_flat_columns_unknown_raises(self):
        g = _plate2()
        with pytest.raises(KeyError):
            g.flat_columns("unknown")

    def test_member_returns_handle(self):
        g = _plate2()
        h = g.member("m1")
        assert h.name == "m1"

    def test_member_handle_plate_backref(self):
        g = _plate2()
        h = g.member("m1")
        assert h._plate is g

    def test_member_size_from_handle(self):
        g = ConceptVariable("g", members=["c1", "c2"], type="binary", size=2)
        assert len(g.flat_columns("c1")) == 2
        assert g.member("c1").size == 2

    def test_actual_tensor_slicing(self):
        g = _plate3()
        B = 4
        full = torch.rand(B, 3)
        sliced = full[:, g.flat_columns("c2")]
        assert sliced.shape == (B, 1)
        assert (sliced == full[:, 1:2]).all()
        # member_of reads the same member, as a view
        assert torch.equal(g.member_of(full, "c2"), sliced)


# ===========================================================================
# 3. CPD with plate variable
# ===========================================================================

class TestPlateCPD:
    def test_root_plate_cpd_construction(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        assert cpd.variable is g

    def test_root_plate_cpd_is_root(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        assert cpd.is_root is True

    def test_root_plate_cpd_forward(self):
        """A CPD reports its parameters in member layout (*leading, n_members, member_size)."""
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 5
        out = cpd.root_params(B)
        assert out["probs"].shape == (B, 2, 1)
        assert g.to_event(out["probs"], "probs").shape == (B, 2)

    def test_nonroot_plate_cpd_forward(self):
        x = ConceptVariable("x", type="continuous", size=4)
        g = _plate3()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 3), nn.Sigmoid())}, parents=[x])
        B = 3
        out = cpd(parent_values={"x": torch.randn(B, 4)})
        assert out["probs"].shape == (B, 3, 1)

    def test_whole_plate_in_event_layout(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 4
        params = cpd.root_params(B)
        assert g.to_event(params["probs"], "probs").shape == (B, 2)

    def test_member_of_member_name(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 4
        params = cpd.root_params(B)
        assert g.member_of(params["probs"], "m1", "probs").shape == (B, 1)

    def test_members_reconstruct_the_plate(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 2
        params = cpd.root_params(B)
        m1 = g.member_of(params["probs"], "m1", "probs")
        m2 = g.member_of(params["probs"], "m2", "probs")
        assert m1.shape == (B, 1)
        assert m2.shape == (B, 1)
        # Together they reconstruct the full tensor
        assert torch.allclose(torch.cat([m1, m2], dim=1), g.to_event(params["probs"], "probs"))


# ===========================================================================
# 4. clamp_members
# ===========================================================================

class TestClampMembers:
    """``clamp_members`` works on values in member layout (B, n_members, member_size)."""

    def test_empty_observed_no_op(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 3
        value = torch.rand(B, 2, 1)
        clamped = cpd.clamp_members(value, {})
        assert torch.equal(clamped, value)

    def test_clamp_m1_replaces_member(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 3
        value = torch.zeros(B, 2, 1)
        clamped = cpd.clamp_members(value, {"m1": torch.ones(B, 1)})
        assert (clamped[:, 0] == 1.0).all()
        assert (clamped[:, 1] == 0.0).all()

    def test_clamp_m2_replaces_member(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 3
        value = torch.zeros(B, 2, 1)
        clamped = cpd.clamp_members(value, {"m2": torch.ones(B, 1)})
        assert (clamped[:, 1] == 1.0).all()
        assert (clamped[:, 0] == 0.0).all()

    def test_clamp_both_members(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 2
        value = torch.zeros(B, 2, 1)
        clamped = cpd.clamp_members(value, {
            "m1": torch.ones(B, 1),
            "m2": torch.full((B, 1), 0.5),
        })
        assert (clamped[:, 0] == 1.0).all()
        assert (clamped[:, 1] == 0.5).all()

    def test_clamp_does_not_mutate_original(self):
        g = _plate2()
        cpd = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": LearnablePrior(g.size)})
        B = 2
        value = torch.zeros(B, 2, 1)
        value_copy = value.clone()
        cpd.clamp_members(value, {"m1": torch.ones(B, 1)})
        assert torch.equal(value, value_copy)


# ===========================================================================
# 5. BayesianNetwork with plate
# ===========================================================================

class TestBayesianNetworkPlate:
    def test_plate_variable_in_variables_dict(self):
        g = _plate2()
        m = _root_model_with_plate(g)
        assert "g" in m.variables

    def test_plate_factor_in_factors_dict(self):
        g = _plate2()
        m = _root_model_with_plate(g)
        assert "g" in m.factors

    def test_queryable_names_includes_members(self):
        g = _plate2()
        m = _root_model_with_plate(g)
        assert "m1" in m.queryable_names
        assert "m2" in m.queryable_names

    def test_resolve_member_returns_plate_variable(self):
        g = _plate2()
        m = _root_model_with_plate(g)
        assert m.resolve("m1") is g
        assert m.resolve("m2") is g

    def test_plate_as_parent(self):
        x = ConceptVariable("x", type="continuous", size=4)
        g = _plate2()
        c = ConceptVariable("c", type="binary", size=1)
        cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
        cpd_g = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 2), nn.Sigmoid())}, parents=[x])
        cpd_c = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(2, 1), nn.Sigmoid()), parents=[g])
        m = BayesianNetwork(variables=[x, g, c], factors=[cpd_x, cpd_g, cpd_c])
        assert m is not None

    def test_member_as_parent(self):
        x = ConceptVariable("x", type="continuous", size=4)
        g = _plate2()
        c = ConceptVariable("c", type="binary", size=1)
        cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
        cpd_g = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 2), nn.Sigmoid())}, parents=[x])
        m1_handle = g.member("m1")
        cpd_c = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(1, 1), nn.Sigmoid()), parents=[m1_handle])
        m = BayesianNetwork(variables=[x, g, c], factors=[cpd_x, cpd_g, cpd_c])
        assert m is not None


# ===========================================================================
# 6. Inference with plate variables
# ===========================================================================

class TestInferenceWithPlate:
    def _make_model(self):
        x = ConceptVariable("x", type="continuous", size=4)
        g = _plate3()
        cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
        cpd_g = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 3), nn.Sigmoid())}, parents=[x])
        return BayesianNetwork(variables=[x, g], factors=[cpd_x, cpd_g])

    def test_deterministic_query_plate_name(self):
        m = self._make_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["g"], evidence={"x": torch.randn(B, 4)})
        assert out.probs["g"].shape == (B, 3)

    def test_deterministic_query_member_c1(self):
        m = self._make_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["c1"], evidence={"x": torch.randn(B, 4)})
        assert out.probs["c1"].shape == (B, 1)

    def test_deterministic_query_all_members(self):
        m = self._make_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["c1", "c2", "c3"], evidence={"x": torch.randn(B, 4)})
        for name in ["c1", "c2", "c3"]:
            assert name in out.variables
            assert out.probs[name].shape == (B, 1)

    def test_ancestral_samples_plate(self):
        m = self._make_model()
        eng = AncestralSamplingInference(m)
        B = 2
        out = eng.query(query=["g"], evidence={"x": torch.randn(B, 4)})
        assert "g" in out.samples
        assert out.samples["g"].shape == (B, 3)

    def test_ancestral_samples_member(self):
        m = self._make_model()
        eng = AncestralSamplingInference(m)
        B = 2
        out = eng.query(query=["c1"], evidence={"x": torch.randn(B, 4)})
        assert "c1" in out.samples

    def test_member_evidence_partial_plate(self):
        m = self._make_model()
        eng = DeterministicInference(m)
        B = 2
        c1_obs = torch.ones(B, 1)
        out = eng.query(query=["c2", "c3"], evidence={"x": torch.randn(B, 4), "c1": c1_obs})
        assert "c2" in out.variables
        assert "c3" in out.variables

    def test_whole_plate_evidence_skips_cpd(self):
        m = self._make_model()
        eng = DeterministicInference(m)
        B = 2
        g_obs = torch.rand(B, 3)
        out = eng.query(query=[], evidence={"x": torch.randn(B, 4), "g": g_obs})
        # g is evidence; no params for it
        assert "g" not in out.variables


# ===========================================================================
# intervention context manager on a PGM
# ===========================================================================
import torch
import torch.nn as nn
import torch.distributions as dist

from torch_concepts.nn.modules.low.base.intervention import intervention
from torch_concepts.nn.modules.mid.variable import ConceptVariable
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.mid.graph.probabilistic_model import ProbabilisticModel
from torch_concepts.nn.modules.mid.graph.bayesian_network import BayesianNetwork
from torch_concepts.nn.modules.low.priors import FixedPrior
from torch_concepts.distributions import Delta
from torch_concepts.nn.modules.low.intervention.strategy.ground_truth import GroundTruthIntervention
from torch_concepts.nn.modules.low.intervention.strategy.do import DoIntervention


def _make_test_pgm():
    x = ConceptVariable("x", type="continuous", size=4)
    c = ConceptVariable("c", type="binary", size=2)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_c = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(4, 2), nn.Sigmoid()), parents=[x])
    return BayesianNetwork(variables=[x, c], factors=[cpd_x, cpd_c])


def _make_plate_pgm():
    """x -> g (plate, members m0/m1, one probs head) and x -> h (Normal, loc/scale heads)."""
    x = ConceptVariable("x", type="continuous", size=4)
    g = ConceptVariable("g", members=["m0", "m1"], type="binary")
    h = ConceptVariable("h", type="continuous", size=2)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_g = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 2), nn.Sigmoid())}, parents=[x])
    cpd_h = ParametricCPD(variable=h, distribution=dist.Normal, parametrization={
        "loc": nn.Linear(4, 2), "scale": nn.Sequential(nn.Linear(4, 2), nn.Softplus())}, parents=[x])
    return BayesianNetwork(variables=[x, g, h], factors=[cpd_x, cpd_g, cpd_h])


class TestMidIntervention:
    def test_layer_intervened_in_place_and_restored(self):
        """The layer stays in place and returns intervened outputs only inside the block."""
        pgm = _make_test_pgm()
        layer = pgm.factors["c"].parametrization["probs"]
        x_in = torch.randn(2, 4)
        with intervention(pgm, GroundTruthIntervention(torch.ones(2, 2)), ["c"]):
            assert pgm.factors["c"].parametrization["probs"] is layer
            assert torch.equal(layer(x_in), torch.ones(2, 2))
        assert (layer(x_in) < 1).all()

    def test_member_name_selects_its_column(self):
        pgm = _make_plate_pgm()
        x_in = torch.randn(3, 4)
        engine = DeterministicInference(pgm)
        base = engine.query(["g"], evidence={"x": x_in}).probs["g"]
        with intervention(pgm, DoIntervention(0.5), ["m1"]):
            out = engine.query(["g"], evidence={"x": x_in}).probs["g"]
        assert torch.allclose(out[:, 1], torch.full((3,), 0.5))
        assert torch.allclose(out[:, 0], base[:, 0])

    @pytest.mark.parametrize("lead", [(4,), (3, 2), (2, 2, 2)])
    def test_leading_dims(self, lead):
        pgm = _make_plate_pgm()
        x_in = torch.randn(*lead, 4)
        engine = DeterministicInference(pgm)
        base = engine.query(["g"], evidence={"x": x_in}).probs["g"]
        with intervention(pgm, DoIntervention(0.5), ["m1"]):
            out = engine.query(["g"], evidence={"x": x_in}).probs["g"]
        assert out.shape == base.shape == (*lead, 2)
        assert torch.allclose(out[..., 1], torch.full(lead, 0.5))
        assert torch.allclose(out[..., 0], base[..., 0])

    def test_variable_name_selects_all_its_members(self):
        pgm = _make_plate_pgm()
        layer = pgm.factors["g"].parametrization["probs"]
        with intervention(pgm, DoIntervention(0.5), ["g"]):
            out = layer(torch.randn(3, 4))
        assert torch.allclose(out, torch.full((3, 2), 0.5))

    @pytest.mark.parametrize("names", [["m0", "m1", "m2"], ["g"]])  # the plate's name stands for its members
    def test_quantile_counts_categorical_members_whole(self, names):
        """A categorical member spans one column per state; the policy picks members, not columns."""
        x = ConceptVariable("x", type="continuous", size=4)
        g = ConceptVariable("g", members=["m0", "m1", "m2"], type="categorical", size=3)
        layer = nn.Linear(4, 9)
        pgm = BayesianNetwork(variables=[x, g], factors=[
            ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))}),
            ParametricCPD(variable=g, distribution=dist.OneHotCategorical, parametrization={"logits": layer}, parents=[x]),
        ])
        x_in = torch.randn(3, 4)
        with intervention(pgm, DoIntervention(7.0), names, quantile=0.5):
            out = layer(x_in)
        assert torch.equal(out[:, :6], torch.full((3, 6), 7.0))  # 1 + floor(0.5 * 2) = 2 members, every state
        assert torch.equal(out[:, 6:], layer(x_in)[:, 6:])

    def test_parameter_selects_the_head(self):
        pgm = _make_plate_pgm()
        with pytest.raises(ValueError, match="parameter_to_intervene_on"):
            with intervention(pgm, DoIntervention(0.0), ["h"]):
                pass
        loc = pgm.factors["h"].parametrization["loc"]
        with intervention(pgm, DoIntervention(0.0), ["h"], parameter_to_intervene_on="loc"):
            out = loc(torch.randn(3, 4))
        assert torch.equal(out, torch.zeros(3, 2))

    def test_names_of_different_layers_raise(self):
        with pytest.raises(ValueError, match="different layers"):
            with intervention(_make_plate_pgm(), DoIntervention(0.0), ["m0", "h"]):
                pass

    def test_positions_raise(self):
        with pytest.raises(TypeError, match="pass the layer itself"):
            with intervention(_make_plate_pgm(), DoIntervention(0.0), [0]):
                pass

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="nope"):
            with intervention(_make_plate_pgm(), DoIntervention(0.0), ["nope"]):
                pass

    def test_concept_parents(self):
        """A layer with concept parents is called as ``layer(concepts=...)``; the
        policy and the strategy must not choke on that keyword."""
        from torch_concepts.nn import LinearConceptToConcept
        x = ConceptVariable("x", type="continuous", size=4)
        c = ConceptVariable("c", type="binary", size=2)
        y = ConceptVariable("y", type="binary")
        pgm = BayesianNetwork(variables=[x, c, y], factors=[
            ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))}),
            ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(4, 2)}, parents=[x]),
            ParametricCPD(variable=y, distribution=dist.Bernoulli, parametrization={"logits": LinearConceptToConcept(2, 1)}, parents=[c]),
        ])
        engine = DeterministicInference(pgm)
        with intervention(pgm, DoIntervention(0.0), ["y"]):
            out = engine.query(["y"], evidence={"x": torch.randn(3, 4)}).logits["y"]
        assert torch.equal(out, torch.zeros(3, 1))
